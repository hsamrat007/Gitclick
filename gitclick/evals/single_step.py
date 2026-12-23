"""Score a checkpoint on GitHub examples: a click is right when it lands inside the target element's box;
an answer is right when it contains the target's number.

usage: single_step.py MODEL EXAMPLES.jsonl OUT.json [--limit N]
"""
import argparse
import json
import re
import os
import sys
import time
from collections import defaultdict

import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # the repository root, so this file also runs as a script
from gitclick.train import SYSTEM, build  # noqa: E402

PT = re.compile(r"click\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model"); ap.add_argument("data"); ap.add_argument("out"); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.data)]
    if a.limit:
        rows = rows[:a.limit]
    proc = AutoProcessor.from_pretrained(a.model, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(a.model, trust_remote_code=True, dtype=torch.bfloat16,
                                                        device_map="cuda").eval()
    stats = defaultdict(lambda: [0, 0]); res = []; t0 = time.time(); lat = []
    for r in rows:
        f, pl = build(proc, r)
        inp = {k: (v[:, :pl] if k in ("input_ids", "attention_mask") else v) for k, v in f.items()}
        inp = {k: (v.to("cuda", dtype=torch.bfloat16) if v.is_floating_point() else v.to("cuda")) for k, v in inp.items()}
        t = time.time()
        with torch.inference_mode():
            out = model.generate(**inp, max_new_tokens=40, do_sample=False)
        lat.append(time.time() - t)
        text = proc.tokenizer.decode(out[0, pl:], skip_special_tokens=True).strip()
        if "box" in r:
            m = PT.search(text); x1, y1, x2, y2 = r["box"]
            ok = bool(m) and x1 <= float(m.group(1)) <= x2 and y1 <= float(m.group(2)) <= y2
        else:
            want = re.findall(r"[\d.]+", r["target"]); ok = bool(want) and want[0] in text
        key = r["src"] + ("/" + r["kind"] if r.get("kind") else "")
        for k in dict.fromkeys((key, r["src"], "all")):
            stats[k][0] += ok; stats[k][1] += 1
        res.append({"prompt": r["prompt"], "target": r["target"], "out": text, "ok": ok, "src": key})
    summ = {k: f"{h}/{n} = {100*h/n:.1f}%" for k, (h, n) in sorted(stats.items())}
    summ["median_latency_s"] = round(sorted(lat)[len(lat) // 2], 3)
    print(json.dumps(summ, indent=1))
    json.dump({"summary": summ, "results": res}, open(a.out, "w"))


if __name__ == "__main__":
    main()
