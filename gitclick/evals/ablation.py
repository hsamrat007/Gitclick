"""Four-way modality eval: does the model actually use the video and the speech?

Variants per example:
  full       everything
  no_video   clips removed (speech that rode in a clip's soundtrack is kept, as plain audio)
  no_audio   speech removed (a video_audio clip becomes a silent video)
  shuffled   the clip swapped for one from another example of the same kind (soundtrack kept)
Groups: need=video (answer only in the clip), spoken (request only in the audio), point (needs both), other.
A modality is "used" when removing it drops accuracy sharply on the group that needs it.

usage: ablation.py MODEL EVAL.jsonl OUT.json [--limit N] [--variants full,no_video,no_audio,shuffled]
"""
import argparse
import copy
import json
import random
import re
import os
import sys
import time
from collections import defaultdict

import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # the repository root, so this file also runs as a script
from gitclick.train import build  # noqa: E402

CLICK = re.compile(r"click\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)")


def norm(s):
    return re.sub(r"[^a-z0-9 ]", " ", s.lower()).split()


def correct(row, out):
    t = row["target"]
    if "box" in row:
        m = CLICK.search(out); x1, y1, x2, y2 = row["box"]
        return bool(m) and x1 <= float(m.group(1)) <= x2 and y1 <= float(m.group(2)) <= y2
    name = t.split("(")[0]
    if not out.strip().startswith(name + "("):
        return False
    if name == "answer":
        keys = re.findall(r"[A-Z0-9][A-Z0-9#.,:]*\d[A-Z0-9#.,:]*|\b[A-Z0-9]{5,}\b", t.split("(", 1)[1])
        if keys:
            return all(k.strip(".,") in out for k in keys)
        want, got = set(norm(t[7:])), set(norm(out[7:]))
        return len(want & got) >= max(1, 0.6 * len(want))
    if name == "scroll":
        return re.search(r'"(up|down|left|right)"', t).group(1) in out
    return out.strip().rstrip(".") == t


def group(row):
    if row.get("kind") == "point":
        return "point"
    if row.get("need") == "video":
        return "video"
    if row.get("audio_kind"):
        return "spoken"
    return "other"


def variant(row, v, pool, rng):
    r = copy.deepcopy(row)
    if v == "no_video":
        media = []
        for m in r.get("media", []):
            if m["type"] == "video_audio":
                r["audio"] = m["audio"]  # keep the words, lose the pictures
            elif m["type"] != "video":
                media.append(m)
        r["media"] = media
    elif v == "no_audio":
        r.pop("audio", None)
        for m in r.get("media", []):
            if m["type"] == "video_audio":
                m["type"] = "video"; m.pop("audio", None)
    elif v == "shuffled":
        others = [p for p in pool.get(r.get("kind"), []) if p != next((m["path"] for m in r["media"] if m["type"] in ("video", "video_audio")), None)]
        for m in r.get("media", []):
            if m["type"] in ("video", "video_audio") and others:
                m["path"] = rng.choice(others)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model"); ap.add_argument("data"); ap.add_argument("out"); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--variants", default="full,no_video,no_audio,shuffled")
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.data)]
    rows = [r for r in rows if group(r) != "other"] + [r for r in rows if group(r) == "other"][:100]
    if a.limit:
        rows = rows[:a.limit]
    pool = defaultdict(list)
    for r in rows:
        for m in r.get("media", []):
            if m["type"] in ("video", "video_audio"):
                pool[r.get("kind")].append(m["path"])
    proc = AutoProcessor.from_pretrained(a.model, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(a.model, trust_remote_code=True, dtype=torch.bfloat16,
                                                        device_map="cuda").eval()
    stats = defaultdict(lambda: [0, 0]); results = []; rng = random.Random(0); t0 = time.time()
    for v in a.variants.split(","):
        for r in rows:
            g = group(r)
            if v == "shuffled" and g not in ("video", "point"):
                continue
            rv = variant(r, v, pool, rng)
            if not rv.get("prompt") and not rv.get("audio") and not any(m["type"] == "video_audio" for m in rv["media"]):
                rv["prompt"] = ""  # nothing says what to do: the honest result of removing the only instruction
            try:
                f, pl = build(proc, rv)
            except Exception as e:
                out = f"<error {e}>"
            else:
                inp = {k: (x[:, :pl] if k in ("input_ids", "attention_mask") else x) for k, x in f.items()}
                inp = {k: (x.to("cuda", dtype=torch.bfloat16) if x.is_floating_point() else x.to("cuda")) for k, x in inp.items()}
                with torch.inference_mode():
                    o = model.generate(**inp, max_new_tokens=48, do_sample=False)
                out = proc.tokenizer.decode(o[0, pl:], skip_special_tokens=True).strip()
            ok = correct(r, out)
            stats[(g, v)][0] += ok; stats[(g, v)][1] += 1
            results.append({"variant": v, "group": g, "kind": r.get("kind"), "target": r["target"], "out": out, "ok": ok})
        print(f"{v} done {time.time()-t0:.0f}s", flush=True)
    table = {}
    for (g, v), (h, n) in sorted(stats.items()):
        table.setdefault(g, {})[v] = f"{h}/{n} = {100*h/max(n,1):.0f}%"
    print(json.dumps(table, indent=1))
    json.dump({"table": table, "results": results}, open(a.out, "w"))


if __name__ == "__main__":
    main()
