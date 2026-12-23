"""ScreenSpot click accuracy for a WeMM-Video checkpoint: hit = predicted point inside the target box.

usage: screenspot.py MODEL_DIR OUT.json [--limit N]
"""
import argparse
import glob
import io
import json
import re
import time
from collections import defaultdict

import pyarrow.parquet as pq
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # the repository root, so this file also runs as a script
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

SYSTEM = ("You control a computer. You see the screen and hear or read the user. Reply with exactly one action: "
          "click(x, y) on a 0-1000 grid over the screen, type(\"text\"), key(\"name\"), "
          "scroll(x, y, \"down\"|\"up\", n), or answer(\"text\").")
POINT = re.compile(r"(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)")
PLATFORM = {"ios": "mobile", "android": "mobile", "windows": "desktop", "macos": "desktop",
            "shop": "web", "forum": "web", "gitlab": "web", "tool": "web"}


def rows(limit):
    files = sorted(glob.glob(os.path.join(os.environ.get("SCREENSPOT_DIR", "data/screenspot/data"), "*.parquet")))
    out = []
    for f in files:
        out += pq.read_table(f).to_pylist()
    return out[:limit] if limit else out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model"); ap.add_argument("out"); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    proc = AutoProcessor.from_pretrained(a.model, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(a.model, trust_remote_code=True, dtype=torch.bfloat16,
                                                        device_map="cuda").eval()
    stats = defaultdict(lambda: [0, 0]); results = []; t0 = time.time()
    for i, r in enumerate(rows(a.limit)):
        img = Image.open(io.BytesIO(r["image"]["bytes"])).convert("RGB")
        msgs = [{"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
                {"role": "user", "content": [{"type": "image", "image": img},
                                             {"type": "text", "text": f"Click {r['instruction']}."}]}]
        inp = proc.apply_chat_template(msgs, tokenize=True, return_dict=True, return_tensors="pt",
                                       add_generation_prompt=True, enable_thinking=False).to("cuda", dtype=torch.bfloat16)
        with torch.inference_mode():
            out = model.generate(**inp, max_new_tokens=24, do_sample=False)
        text = proc.tokenizer.decode(out[0, inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        m = POINT.search(text)
        x1, y1, x2, y2 = r["bbox"]
        hit = False
        if m:
            px, py = float(m.group(1)) / 1000, float(m.group(2)) / 1000
            hit = x1 <= px <= x2 and y1 <= py <= y2
        key = f"{PLATFORM.get(r['data_source'], r['data_source'])}/{r['data_type']}"
        for k in (key, "all"):
            stats[k][0] += hit; stats[k][1] += 1
        results.append({"i": i, "src": r["data_source"], "type": r["data_type"], "ins": r["instruction"],
                        "out": text, "hit": hit})
        if i % 200 == 0:
            print(f"{i} {stats['all'][0]}/{stats['all'][1]} {time.time()-t0:.0f}s  e.g. {r['instruction']!r} -> {text!r}",
                  flush=True)
    summary = {k: f"{h}/{n} = {100*h/n:.1f}%" for k, (h, n) in sorted(stats.items())}
    print(json.dumps(summary, indent=1))
    json.dump({"summary": summary, "results": results, "s": time.time() - t0}, open(a.out, "w"))


if __name__ == "__main__":
    main()
