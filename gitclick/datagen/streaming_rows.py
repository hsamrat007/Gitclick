"""Stage G data: streaming ticks cut from stage F's recorded GitHub tasks (no new browsing).

In streaming mode the client asks the model ~4 times a second; the model answers an action or wait(). From each
recorded step (video clip of the previous action at 8 fps whose last frame is the settled page, then the action):
  - wait ticks: the clip cut at a frame where the page is still changing (loading) -> "wait()"
  - early action tick: the clip cut at the first frame after which the page no longer changes -> the step's action
  - the original row (whole clip) stays -> the step's action
From each spoken step 0 (no clip yet, the user is talking):
  - wait ticks: the audio cut mid-sentence -> "wait()"
  - action tick: the audio cut 0.15-0.5 s after the speech ends -> the action
Retention: part of stage F's other rows (single-step grounding, pages, general) unchanged.

usage: streaming_rows.py [--procs 16]
"""
import argparse
import io
import json
import os
import random
import zipfile
from multiprocessing import Pool

import numpy as np
import soundfile as sf
from PIL import Image

ROOT = os.environ.get("WEMM_ROOT", os.getcwd())  # the folder that holds data/ and ckpt/
OUT = "data/stageG-media"
VID = {"fps": 8.0, "max_frames": 24, "total_pixels": 24 * 100352}


def thumb(b):
    return np.asarray(Image.open(io.BytesIO(b)).convert("L").resize((64, 40), Image.BILINEAR), np.int16)


def settle_index(th):
    """First frame index from which every later frame matches the last (the page stopped changing)."""
    last, s = th[-1], len(th) - 1
    for i in range(len(th) - 1, -1, -1):
        if np.abs(th[i] - last).mean() >= 1.0:
            break
        s = i
    return s


def speech_end(wav, sr):
    hop = int(0.02 * sr)
    n = len(wav) // hop
    if n < 10:
        return None
    r = np.sqrt((wav[:n * hop].reshape(n, hop) ** 2).mean(1))
    thr = max(np.percentile(r, 10) * 4, r.max() * 0.06)
    loud = np.where(r > thr)[0]
    return (loud[-1] + 1) * hop / sr if len(loud) else None


def write_clip(z, names, upto, path):
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as o:
        for i, nm in enumerate(names[:upto + 1]):
            o.writestr(f"{i:05d}.jpg", z.read(nm))


def work(args):
    idx, rows, seed = args
    rng = random.Random(seed)
    d = os.path.join(OUT, f"{idx:03d}"); os.makedirs(d, exist_ok=True)
    out, k = [], 0

    def p(ext):
        nonlocal k
        k += 1
        return os.path.join(d, f"{k:06d}.{ext}")

    for r in rows:
        out.append(r)  # the original (settled) row
        med = r["media"]
        if med[0]["type"] == "video":
            z = zipfile.ZipFile(med[0]["path"]); names = sorted(z.namelist())
            if len(names) < 4:
                continue
            th = [thumb(z.read(nm)) for nm in names]
            s = max(1, settle_index(th))
            waits = [i for i in range(1, s) if np.abs(th[i] - th[-1]).mean() >= 1.0]
            for i in rng.sample(waits, min(len(waits), rng.choice([0, 1, 1, 2]))):
                cp, ip = p("zip"), p("jpg")
                write_clip(z, names, i, cp); open(ip, "wb").write(z.read(names[i]))
                out.append({**r, "media": [{"type": "video", "path": cp, **VID}, {"type": "image", "path": ip}],
                            "target": "wait()", "tick": "loading", "orig_target": r["target"]})
            if s <= len(names) - 3 and rng.random() < 0.7:
                cp, ip = p("zip"), p("jpg")
                write_clip(z, names, s, cp); open(ip, "wb").write(z.read(names[s]))
                out.append({**r, "media": [{"type": "video", "path": cp, **VID}, {"type": "image", "path": ip}],
                            "tick": "settled"})
        elif r.get("audio") and r.get("step") == 0:
            wav, sr = sf.read(r["audio"], dtype="float32")
            wav = wav.mean(1) if wav.ndim > 1 else wav
            e = speech_end(wav, sr)
            if not e or e < 1.0:
                continue
            for _ in range(rng.choice([1, 1, 2])):
                t = rng.uniform(0.5, e - 0.25)
                ap = p("wav"); sf.write(ap, wav[:int(t * sr)], sr)
                out.append({**r, "audio": ap, "target": "wait()", "tick": "talking", "orig_target": r["target"]})
            t = min(len(wav) / sr, e + rng.uniform(0.15, 0.5))
            ap = p("wav"); sf.write(ap, wav[:int(t * sr)], sr)
            out.append({**r, "audio": ap, "tick": "spoken_end"})
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--procs", type=int, default=16)
    ap.add_argument("--retain", type=int, default=4000)
    a = ap.parse_args()
    os.chdir(ROOT)
    rows = [json.loads(l) for l in open("data/stageF.jsonl")]
    traj = [r for r in rows if r.get("src") == "gh-traj"]
    other = [r for r in rows if r.get("src") != "gh-traj"]
    rng = random.Random(7); rng.shuffle(other)
    print(f"stage F: {len(traj)} trajectory rows, {len(other)} other rows (keeping {a.retain})", flush=True)
    chunks = [(i, traj[i::a.procs], 100 + i) for i in range(a.procs)]
    with Pool(a.procs) as pool:
        res = pool.map(work, chunks)
    allr = [r for c in res for r in c] + other[:a.retain]
    rng.shuffle(allr)
    with open("data/stageG.jsonl", "w") as f:
        for r in allr:
            f.write(json.dumps(r) + "\n")
    from collections import Counter
    print("rows", len(allr), Counter(r.get("tick", "orig") for r in allr), flush=True)
