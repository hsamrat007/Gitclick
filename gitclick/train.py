"""Fine-tune WeMM-Video for computer use.

Data: JSONL, one example per line:
  {"media": [{"type": "image", "path": "..."} | {"type": "video", "path": "clip.zip"}], "audio": "x.wav" (optional),
   "prompt": "Open the issues of psf/requests.", "target": "click(250, 180)"}
Loss: cross-entropy on the target tokens only (logits computed only there). Vision and audio encoders frozen by
default. Weights are saved every --save-min minutes (keeps the last two) so a spot shutdown loses little.

usage: train.py --data a.jsonl[,b.jsonl] --out DIR [--steps N] [--lr 1e-5] [--init MODEL]
"""
import argparse
import json
import math
import os
import random
import shutil
import time

import librosa
import torch
import torch.nn.functional as F
from transformers import AutoModelForImageTextToText, AutoProcessor

SYSTEM = ("You control a computer. You see the screen and hear or read the user. Reply with exactly one action: "
          "click(x, y) on a 0-1000 grid over the screen, type(\"text\"), key(\"name\"), "
          "scroll(x, y, \"down\"|\"up\", n), or answer(\"text\").")


def load(paths):
    rows = []
    for p in paths.split(","):
        with open(p) as f:
            rows += [json.loads(l) for l in f if l.strip()]
    return rows


def build(proc, ex):
    content = []
    for m in ex.get("media", []):
        if m["type"] in ("video", "video_audio"):
            item = {"type": m["type"], "video": m["path"], "fps": m.get("fps", 8.0), "min_frames": 2,
                    "max_frames": m.get("max_frames", 32), "total_pixels": m.get("total_pixels", 32 * 200704)}
            if m["type"] == "video_audio":  # the clip's own soundtrack, interleaved with its frames by time
                wav, _ = librosa.load(m["audio"], sr=16000, mono=True)
                item["audio"] = {"array": wav, "sampling_rate": 16000}
            content.append(item)
        else:
            content.append({"type": "image", "image": m["path"]})
    if ex.get("audio"):
        wav, _ = librosa.load(ex["audio"], sr=16000, mono=True)
        content.append({"type": "audio", "audio": {"array": wav, "sampling_rate": 16000}})
    if ex.get("prompt"):
        content.append({"type": "text", "text": ex["prompt"]})
    msgs = [{"role": "system", "content": [{"type": "text", "text": SYSTEM}]}, {"role": "user", "content": content}]
    p = proc.apply_chat_template(msgs, tokenize=True, return_dict=True, return_tensors="pt", add_generation_prompt=True,
                                 enable_thinking=False)
    f = proc.apply_chat_template(msgs + [{"role": "assistant", "content": [{"type": "text", "text": ex["target"]}]}],
                                 tokenize=True, return_dict=True, return_tensors="pt", enable_thinking=False,
                                 add_generation_prompt=False)
    pl = p["input_ids"].shape[1]
    if not torch.equal(f["input_ids"][0, :pl], p["input_ids"][0]):
        raise ValueError("prompt is not a prefix")
    return f, pl


def save(model, proc, out, step, keep=2, opt=None):
    d = os.path.join(out, f"step-{step:07d}")
    model.save_pretrained(d, safe_serialization=True)
    if opt is not None:
        torch.save(opt.state_dict(), os.path.join(d, "optimizer.pt"))
        for x in os.listdir(out):
            if x.startswith("step-") and x != os.path.basename(d):
                try:
                    os.remove(os.path.join(out, x, "optimizer.pt"))  # only the newest keeps one (disk)
                except OSError:
                    pass
    proc.save_pretrained(d)
    src = getattr(model.config, "_name_or_path", "")
    for fn in os.listdir(src) if os.path.isdir(src) else []:
        if fn.endswith(".py") and not os.path.exists(os.path.join(d, fn)):
            shutil.copy(os.path.join(src, fn), d)  # remote code travels with the checkpoint
    old = sorted(x for x in os.listdir(out) if x.startswith("step-"))
    for x in old[:-keep]:
        shutil.rmtree(os.path.join(out, x), ignore_errors=True)
    print(f"saved {d}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--init", default="tencent/WeMM-Video-2B", help="model folder or Hub id to start from")
    ap.add_argument("--steps", type=int, default=0, help="0 = one pass over the data")
    ap.add_argument("--lr", type=float, default=1e-5); ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--accum", type=int, default=8); ap.add_argument("--save-min", type=float, default=30)
    ap.add_argument("--train-encoders", action="store_true"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--resume", action="store_true", help="carry on from the newest step-* in --out")
    ap.add_argument("--save-opt", action="store_true", help="also keep the newest optimizer state (~20 GB)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); random.seed(a.seed); torch.manual_seed(a.seed)
    rows = load(a.data); random.shuffle(rows)
    total = a.steps or len(rows)
    print(f"{len(rows)} examples, {total} micro-steps, accum {a.accum}", flush=True)

    start, init = 0, a.init
    if a.resume:
        done = sorted(x for x in os.listdir(a.out) if x.startswith("step-"))
        if done:
            start, init = int(done[-1].split("-")[1]), os.path.join(a.out, done[-1])
            print(f"resuming from {init} at micro-step {start}", flush=True)
    proc = AutoProcessor.from_pretrained(init, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(init, trust_remote_code=True, dtype=torch.bfloat16,
                                                        device_map="cuda")
    model.gradient_checkpointing_enable(); model.config.use_cache = False; model.train()
    if not a.train_encoders:
        for mod in (model.model.visual, model.model.audio):
            for p in mod.parameters():
                p.requires_grad_(False)
    params = [p for p in model.parameters() if p.requires_grad]
    print(f"trainable {sum(p.numel() for p in params)/1e9:.2f}B", flush=True)
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0, betas=(0.9, 0.95), fused=True)
    updates = math.ceil(total / a.accum)
    first = start // a.accum  # after a resume: same cosine position, short re-warmup (Adam state starts empty)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda u: min(1.0, (u + 1) / (a.warmup if first == 0 else 20)) *
                                              0.5 * (1 + math.cos(math.pi * min(u + first, updates) / updates)))
    opt_path = os.path.join(init, "optimizer.pt")
    if start and os.path.exists(opt_path):
        opt.load_state_dict(torch.load(opt_path, map_location="cuda")); print("optimizer state restored", flush=True)
    class DS(torch.utils.data.Dataset):
        def __len__(self):
            return total - start

        def __getitem__(self, i):
            try:
                return build(proc, rows[(i + start) % len(rows)])
            except Exception as e:
                return str(e)

    loader = torch.utils.data.DataLoader(DS(), batch_size=None, shuffle=False, num_workers=a.workers,
                                         prefetch_factor=8 if a.workers else None, persistent_workers=bool(a.workers))
    t0 = last_save = time.time(); run_loss = run_n = skipped = 0
    for i, item in enumerate(loader, start):
        if isinstance(item, str):
            skipped += 1
            if skipped < 20:
                print(f"skip: {item}", flush=True)
            continue
        f, pl = item
        batch = {k: (v.to("cuda", dtype=torch.bfloat16) if v.is_floating_point() else v.to("cuda")) for k, v in f.items()}
        ids = batch["input_ids"]
        keep = torch.arange(pl - 1, ids.shape[1] - 1, device=ids.device)
        logits = model(**batch, logits_to_keep=keep).logits[0].float()
        loss = F.cross_entropy(logits, ids[0, pl:])
        (loss / a.accum).backward()
        run_loss += loss.item(); run_n += 1
        if (i + 1) % a.accum == 0:
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        if (i + 1) % 200 == 0:
            el = time.time() - t0
            print(f"step {i+1}/{total} loss {run_loss/max(run_n,1):.4f} lr {sched.get_last_lr()[0]:.2e} "
                  f"{(i+1-start)/el:.1f} ex/s eta {(total-i-1)/((i+1-start)/el)/60:.0f} min skipped {skipped}", flush=True)
            run_loss = run_n = 0
        if time.time() - last_save > a.save_min * 60:
            save(model, proc, a.out, i + 1, opt=opt if a.save_opt else None); last_save = time.time()
    save(model, proc, a.out, total)


if __name__ == "__main__":
    main()
