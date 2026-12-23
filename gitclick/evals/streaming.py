"""Streaming test of the GitHub agent on live GitHub: the same Session engine as the Mac server (stream_server.py),
fed in real time. Frames come from Chrome's screencast as they happen; a spoken goal's audio arrives at real speed
(the model sees a growing recording, like a live mic); the model is asked every 1/hz seconds and its actions are
performed at once, with no fixed wait after them.

Per episode: ok (same checker as github_agent.py; navigation goals need done() on the right page), actions, waits,
seconds from the start (typed) or from the end of the speech (spoken) to the first action and to the end, and
"early": an action issued before the speech had ended.

usage: streaming.py MODEL OUT owner/repo ... [--tasks ...] [--spoken] [--voice-set eval] [--mic] [--hz 4]
"""
import argparse
import base64
import json
import os
import random
import sys
import time

import numpy as np
import soundfile as sf
from playwright.sync_api import sync_playwright

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # the repository root, so this file also runs as a script
from gitclick import page_capture  # noqa: E402
from gitclick.agent_io import key_name  # noqa: E402
from gitclick.github_agent import ANSWER_KINDS, NTHK, OPENK, UNSEEN, UNSEEN2, Model, check, make_tasks, say  # noqa: E402
from gitclick.page_capture import H, W, Rec, nap  # noqa: E402
from gitclick.server.stream_server import SR, Session, speech_end  # noqa: E402


def perform(r, name, arg):
    """The action only: no waiting afterwards (the model decides when the page is ready)."""
    if name == "click":
        r.page.mouse.click(arg[0] * W / 1000, arg[1] * H / 1000)
    elif name == "type":
        r.page.keyboard.type(arg, delay=30)
    elif name == "key":
        r.page.keyboard.press(key_name(arg))
    elif name == "scroll":
        r.page.mouse.move(arg[0] * W / 1000, arg[1] * H / 1000)
        d = {"down": (0, 240), "up": (0, -240), "right": (240, 0), "left": (-240, 0)}[arg[2]]
        r.page.mouse.wheel(d[0] * arg[3], d[1] * arg[3])
    elif name == "back":
        try:
            r.page.go_back(wait_until="commit", timeout=8000)
        except Exception:
            pass


def run_episode(sess, r, task, hz, log, scheme=None, max_s=90.0):
    r.fresh(task["start"], scheme=scheme)
    r.frames = []
    r.cdp.send("Page.startScreencast", {"format": "jpeg", "quality": 70, "maxWidth": W, "maxHeight": H})
    last = r.page.screenshot(type="jpeg", quality=70, timeout=15000)
    pcm, t_speech = None, 0.0
    if task.get("audio"):
        wav, sr = sf.read(task["audio"], dtype="float32")
        wav = wav.mean(1) if wav.ndim > 1 else wav
        assert sr == SR
        t_speech = float(speech_end(wav) or len(wav) / SR)
        wav = wav[:int(min(len(wav) / SR, t_speech + 0.8) * SR)]  # the client stops sending after 0.6-0.8 s of silence
        pcm = (np.clip(wav, -1, 1) * 32767).astype(np.int16).tobytes()
    sess.reset()
    with sess.lock:
        sess.frames.clear(); sess.hi = None
    t0 = time.time()
    sess.start(None if pcm else task["goal"])
    fed, idx, last_fed, last_tick = 0, 0, 0.0, 0.0
    t_first, early, res, why, answer, forced = None, False, None, "timeout", None, 0
    try:
        while time.time() - t0 < max_s:
            nap(0.04)  # pumps playwright events: screencast frames arrive
            now = time.time()
            while idx < len(r.frames):
                ts, data = r.frames[idx]; idx += 1
                last = base64.b64decode(data); sess.add_frame(ts, last, True); last_fed = max(last_fed, ts)
            if now - last_fed >= 0.125:  # a still page sends no frames: repeat the last one at 8 fps
                sess.add_frame(now, last, True); last_fed = now
            if pcm:
                upto = min(len(pcm), int((now - t0) * SR) * 2)
                if upto > fed:
                    q = round(max(0.0, upto / 2 / SR - t_speech), 2)  # trailing silence, as the client's mic reports it
                    sess.add_audio(pcm[fed:upto], q); fed = upto
                    if q >= 0.6 and not sess.audio_end:
                        sess.end_audio()
            if now - last_tick < 1.0 / hz:
                continue
            last_tick = now
            res = sess.tick()
            if not res:
                continue
            t = time.time() - t0
            log.write(json.dumps({"t": round(t, 2), "out": res["out"], "ms": res["ms"], "prep": res.get("prep"), "forced": res.get("forced"),
                                  "url": r.page.url}) + "\n")
            forced += bool(res.get("forced"))
            if os.environ.get("DBG_FRAMES") and (res.get("forced") or res["name"] not in (None, "wait")):
                os.makedirs(os.environ["DBG_FRAMES"], exist_ok=True)  # what the model saw when it decided
                sess.hi[1].save(os.path.join(os.environ["DBG_FRAMES"], f"{task['kind']}-{t:05.2f}-{res['name']}{'-forced' if res.get('forced') else ''}.jpg"), quality=80)
            if res["name"] in (None, "wait"):
                if res["end"]:
                    why = res["end"]; break
                continue
            if t_first is None:
                t_first = t
                early = bool(pcm and t < t_speech - 0.15)
            if res["name"] == "answer":
                answer = res["arg"]; why = f"answered {answer[:60]!r}"; break
            if res["name"] == "done":
                why = "done"; break
            if res["end"]:
                why = res["end"]; break
            ta = time.time()
            perform(r, res["name"], res["arg"])
            sess.executed(ta)
    finally:
        try:
            r.cdp.send("Page.stopScreencast")
        except Exception:
            pass
    total = time.time() - t0
    nap(0.3)
    if why == "done":
        ok = task["kind"] not in ANSWER_KINDS and check(task, r.page, None)
        why = "done on the right page" if ok else f"done too early at {r.page.url[19:80]}"
    elif answer is not None:
        ok = check(task, r.page, answer)
    else:
        ok = False
    base = t_speech if pcm else 0.0
    return dict(ok=ok, why=why, actions=list(sess.history), n_actions=len(sess.history), waits=sess.waits, ticks=sess.ticks,
                first_s=None if t_first is None else round(t_first - base, 2), total_s=round(total - base, 2),
                early=early, speech_s=round(t_speech, 2), forced=forced)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model"); ap.add_argument("out"); ap.add_argument("repos", nargs="+")
    ap.add_argument("--tasks", default="release,prcount,file,closed,findrepo,search")
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--hz", type=float, default=4.0)
    ap.add_argument("--spoken", action="store_true"); ap.add_argument("--voice-set", default="eval")
    ap.add_argument("--mic", action="store_true"); ap.add_argument("--dark", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    sess = Session(Model(a.model), f"/dev/shm/wemm_stream_eval/{os.getpid()}")
    res = open(os.path.join(a.out, "episodes.jsonl"), "a"); log = open(os.path.join(a.out, "ticks.jsonl"), "a")
    kinds = {"unseen": UNSEEN, "unseen2": UNSEEN2, "open": ",".join(OPENK), "nth": ",".join(NTHK)}.get(a.tasks, a.tasks).split(",")
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path="/usr/bin/google-chrome", headless=True, args=["--no-first-run", "--disable-gpu"])
        ctx = browser.new_context(viewport={"width": W, "height": H}, device_scale_factor=1, locale="en-US")
        page = ctx.new_page(); page.set_default_timeout(20000); page_capture.PAGE = page
        scout = ctx.new_page(); scout.set_default_timeout(20000)
        r = Rec(page, a.out, 0)
        for repo in a.repos:
            rng = random.Random(f"{a.seed}-{repo}")
            tasks = make_tasks(scout, repo, rng, kinds)
            if a.spoken:
                say(tasks, os.path.join(a.out, "wav"), a.seed, a.voice_set, a.mic)
            for task in tasks:
                log.write(json.dumps({"episode": task, "repo": repo}) + "\n")
                try:
                    m = run_episode(sess, r, task, a.hz, log, "dark" if a.dark else None)
                except Exception as e:
                    m = dict(ok=False, why=f"error {str(e)[:80]}", actions=[], n_actions=0, waits=0, ticks=0, first_s=None,
                             total_s=None, early=False, speech_s=0)
                res.write(json.dumps(dict(repo=repo, **task, **m, final_url=r.page.url)) + "\n"); res.flush(); log.flush()
                print(f"{'OK ' if m['ok'] else 'BAD'} {repo:28s} {task['kind']:10s} {m['n_actions']:2d} act {m['waits']:3d} wait "
                      f"first {m['first_s']} s total {m['total_s']} s{' EARLY' if m['early'] else ''}"
                      f"{' forced ' + str(m.get('forced')) if m.get('forced') else ''}  {m['why'][:60]}", flush=True)
        browser.close()


if __name__ == "__main__":
    main()
