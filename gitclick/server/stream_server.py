"""Streaming engine for the WeMM GitHub agent (stage G): the client pushes frames and mic audio all the time, the
server asks the model ~4 times a second and sends back only real actions (the model answers wait() while the user is
still talking or the page is still loading).

Session = the rolling state of one client: video frames (8 fps), the newest full-size frame, the audio of the current
command so far, the action history, and when the last action was performed. Session.tick() builds exactly the input
the model was trained on (clip since the last action + newest frame + audio so far + history) and returns its answer.

Wire protocol (TCP, 127.0.0.1 only, through the client's ssh -L tunnel). Every message: 4-byte big-endian length of
a JSON header, the header, then header["n"] raw bytes (0 if absent).
 client -> server
  {"t":"f","ts":s,"hi":0|1,"v":0|1,"n":N}+jpeg  a frame (client clock); hi=1: full size (1280x800), used as the
                                        screenshot; v=0: not part of the video (default 1)
  {"t":"cmd","goal":str|null}           a new command starts now (speech onset, or a typed goal); resets the history
  {"t":"a","n":N}+pcm16                 more 16 kHz mono audio of the current command
  {"t":"x","ts":s}                      the last action was performed at ts
  {"t":"stop"}                          drop the current command
 server -> client
  {"t":"act","out":"click(1, 2)","ms":model ms,"tick":k,"waits":w}   perform it, then send "x"
  {"t":"end","out":"done()"|"answer(..)"|null,"why":str}             the command is over
  {"t":"wait","ms":..}                                               (every tick that waited; for the client's log)

usage: stream_server.py CKPT [--port 8132] [--hz 4]
"""
import argparse
import collections
import io
import json
import os
import socket
import struct
import sys
import threading
import time
import wave
import zipfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # the repository root, so this file also runs as a script
from gitclick.agent_io import parse, prompt  # noqa: E402

SR = 16000
VID = dict(fps=8.0, max_frames=24, total_pixels=24 * 100352)


def speech_end(wav, sr=SR):
    """Seconds where the speech in a float waveform ends (None if there is none)."""
    import numpy as np
    hop = int(0.02 * sr)
    n = len(wav) // hop
    if n < 10:
        return None
    r = np.sqrt((wav[:n * hop].reshape(n, hop) ** 2).mean(1))
    thr = max(np.percentile(r, 10) * 4, r.max() * 0.06)
    loud = np.where(r > thr)[0]
    return (loud[-1] + 1) * hop / sr if len(loud) else None


MODEL_LOCK = threading.Lock()


def to_bmp(jpg):
    """Decode a frame once, when it arrives; the per-tick video is then built from uncompressed frames."""
    from PIL import Image
    im = Image.open(io.BytesIO(jpg)).convert("RGB")
    b = io.BytesIO(); im.save(b, "BMP")
    return b.getvalue()


def fast_inputs(proc, clip_bmps, hi_img, audio_pcm, text):
    """The model input for one tick, built once (train.build builds it twice: with and without the target) and from
    memory: clip = list of BMP frames, hi_img = PIL image, audio_pcm = int16 mono 16 kHz bytes or None."""
    import numpy as np
    from gitclick.train import SYSTEM
    content = []
    if clip_bmps:
        zb = io.BytesIO()
        with zipfile.ZipFile(zb, "w", zipfile.ZIP_STORED) as z:
            for i, b in enumerate(clip_bmps):
                z.writestr(f"{i:05d}.bmp", b)
        content.append({"type": "video", "video": zb.getvalue(), "min_frames": 2, **VID})
    content.append({"type": "image", "image": hi_img})
    if audio_pcm is not None:
        wav = np.frombuffer(audio_pcm, np.int16).astype(np.float32) / 32768.0
        content.append({"type": "audio", "audio": {"array": wav, "sampling_rate": SR}})
    content.append({"type": "text", "text": text})
    msgs = [{"role": "system", "content": [{"type": "text", "text": SYSTEM}]}, {"role": "user", "content": content}]
    return proc.apply_chat_template(msgs, tokenize=True, return_dict=True, return_tensors="pt", add_generation_prompt=True,
                                    enable_thinking=False)


class Session:
    def __init__(self, model, tmp, max_actions=15, idle_s=40.0, still_s=float(os.environ.get("WEMM_STILL_S", 2.5)), quiet_s=1.2,
                 hold_s=0.3, undo=True, drop_p=None, max_scrolls=5):
        self.model, self.tmp, self.max_actions, self.idle_s = model, tmp, max_actions, idle_s
        self.still_s, self.quiet_s, self.hold_s = still_s, quiet_s, hold_s  # see "patience" in tick()
        # undo=False: back() is only obeyed as the first action of a command (the model's own "this looks wrong, go
        #   back" is not performed; the command just ends on the page it reached)
        # drop_p: after the speech ended, a wait() this sure (probability) is believed: the sound was not a command.
        #   The command is dropped instead of forcing an action (calibrated on 53 real Mac recordings, 2026-12-23).
        self.undo, self.drop_p, self.max_scrolls, self.gen = undo, drop_p, max_scrolls, 0
        os.makedirs(tmp, exist_ok=True)
        self.lock = threading.Lock()
        self.frames = collections.deque(maxlen=96)  # (ts, jpeg) at ~8 fps: 12 s
        self.hi = None                              # (ts, jpeg) newest full-size frame
        self.k, self.cid, self.thumb, self.change_ts = 0, 0, None, 0.0
        self.reset()

    def reset(self):
        with self.lock:
            self.active, self.busy, self.goal, self.spoken = False, False, None, False
            self.audio, self.history, self.act_ts, self.audio_t = bytearray(), [], None, time.time()
            self.q, self.audio_end = None, False  # the client's own view of the mic: trailing silence (s), "speech is over"
            self.audio_end_t = None
            self.gen += 1  # a model call that started before this reset must not act on what comes after it
            self.ticks = self.waits = 0
            self.t_cmd = self.t_last = time.time()

    # ---- inputs
    def start(self, goal=None, cid=0, fresh=False):
        self.reset()
        with self.lock:
            self.active, self.goal, self.spoken, self.cid = True, goal, goal is None, cid
            if fresh:  # a live client: only frames captured from now on count (the old ones may be seconds old)
                self.frames.clear(); self.hi = None

    def add_audio(self, pcm, q=None):
        with self.lock:
            self.audio += pcm; self.audio_t = time.time(); self.q = q

    def end_audio(self, cid=None):
        with self.lock:
            if cid is None or cid == self.cid:
                self.audio_end, self.audio_end_t = True, time.time()

    def add_frame(self, ts, jpg, hi=False, video=True):
        with self.lock:
            newer = hi and (self.hi is None or ts >= self.hi[0])
        import numpy as np
        from PIL import Image
        img = Image.open(io.BytesIO(jpg)).convert("RGB"); img.load()  # decode once, outside the lock
        bmp = th = None
        if video:
            b = io.BytesIO(); img.save(b, "BMP"); bmp = b.getvalue()
            th = np.asarray(img.convert("L").resize((64, 40), Image.BILINEAR), dtype=np.int16)
        with self.lock:
            if video:
                if self.thumb is None or np.abs(th - self.thumb).mean() >= 1.0:
                    self.change_ts = ts  # the screen last changed here (client clock)
                self.thumb = th
                self.frames.append((ts, bmp))
            if newer and (self.hi is None or ts >= self.hi[0]):
                self.hi = (ts, img)

    def executed(self, ts, cid=None):
        with self.lock:
            if cid is None or cid == self.cid:  # not a late report for a command that was replaced
                self.act_ts, self.busy = ts, False

    # ---- one decision
    def tick(self):
        """-> None (nothing to decide yet) or dict(out, name, arg, ms, end=why|None)."""
        with self.lock:
            if not self.active or self.busy or self.hi is None:
                return None
            if self.spoken and len(self.audio) < int(0.3 * SR) * 2:
                return None
            if self.spoken and self.act_ts is None and not self.history and not self.audio_end \
                    and self.q is not None and self.q < self.hold_s:
                return None  # the user is mid-word: nothing may start yet
            clip = None
            if self.act_ts is not None:
                if self.hi[0] <= self.act_ts:
                    return None  # no frame since the action yet
                clip = sorted(f for f in self.frames if f[0] >= self.act_ts - 0.2)
                if len(clip) < 2:
                    return None
            hi, audio, history, goal = self.hi[1], bytes(self.audio), list(self.history), self.goal
            # patience: a wait() is overruled when there is nothing left to wait for
            if self.act_ts is None:  # before the first action: only "the user is still talking" justifies waiting
                patient = self.spoken and not self.audio_end and time.time() - self.audio_t < self.quiet_s
            else:                    # after an action: the page must have been still for a while
                last = self.frames[-1][0] if self.frames else self.act_ts
                patient = last - max(self.change_ts, self.act_ts) < self.still_s
            self.k += 1
            k = self.k % 4
            gen = self.gen
            step0 = self.spoken and self.act_ts is None and not history
        text = prompt(goal or "", history)
        if self.spoken:
            text = text.split("\n", 1)[1]  # spoken goal: the text keeps only the action history
        t0 = time.time()
        inp = fast_inputs(self.model.proc, [b for _, b in clip] if clip else None, hi, audio if self.spoken else None, text)
        prep = round((time.time() - t0) * 1000)
        import torch
        with MODEL_LOCK, torch.inference_mode():
            n_in = inp["input_ids"].shape[1]
            inp = {k: (x.to("cuda", dtype=torch.bfloat16) if x.is_floating_point() else x.to("cuda")) for k, x in inp.items()}
            tok = self.model.proc.tokenizer
            W, forced, p_wait, drop = getattr(self.model, "wait_tok", None), False, None, False
            if not patient and W is not None:
                # one call: the best action other than wait(); the raw scores tell whether the model wanted to wait
                g = self.model.m.generate(**inp, max_new_tokens=48, do_sample=False, begin_suppress_tokens=[W],
                                          output_logits=True, return_dict_in_generate=True)
                out = tok.decode(g.sequences[0, n_in:], skip_special_tokens=True).strip()
                lg = g.logits[0][0].float()
                forced = lg.argmax().item() == W
                if parse(out)[0] == "wait":  # W was not the token wait() starts with: learn it for the next call
                    self.model.wait_tok = g.sequences[0, n_in].item()
                p_wait = round(torch.softmax(lg, -1)[W].item(), 3)
                # never repeat the last action this way (a click that has not shown its effect yet must not be doubled)
                if forced and (parse(out)[0] in (None, "wait") or (history and out == history[-1])):
                    out, forced = "wait()", False
                # After the speech ended the model still wants to wait. If it is nearly sure, or the best it can offer
                # is an untargeted back()/scroll, that sound was not a command: drop it instead of forcing an action.
                if forced and step0 and self.drop_p is not None and (p_wait >= self.drop_p or parse(out)[0] in ("back", "scroll")):
                    out, forced, drop = "wait()", False, True
            else:
                o = self.model.m.generate(**inp, max_new_tokens=48, do_sample=False)
                out = tok.decode(o[0, n_in:], skip_special_tokens=True).strip()
                if parse(out)[0] == "wait":
                    self.model.wait_tok = o[0, n_in].item()  # the token wait() starts with
                    if not patient:
                        o = self.model.m.generate(**inp, max_new_tokens=48, do_sample=False,
                                                  begin_suppress_tokens=[self.model.wait_tok])
                        alt = tok.decode(o[0, n_in:], skip_special_tokens=True).strip()
                        if parse(alt)[0] not in (None, "wait") and not (history and alt == history[-1]):
                            out, forced = alt, True
        ms = round((time.time() - t0) * 1000)
        name, arg = parse(out)
        end = None
        with self.lock:
            if self.gen != gen:
                return None  # the command was replaced or stopped while the model was thinking: its answer is stale
            self.ticks += 1
            now = time.time()
            if name == "back" and self.history and not self.undo:
                name, end, self.active = None, "kept the page", False
            elif name == "wait" or name is None:
                self.waits += 1
                if now - self.t_last > self.idle_s:
                    end, self.active = f"no action for {self.idle_s:.0f} s", False
                elif drop:
                    end, self.active = "no command heard", False
            else:
                self.t_last = now
                self.history.append(out)
                if name in ("done", "answer"):
                    end, self.active = name, False
                elif len(self.history) >= 3 and self.history[-1] == self.history[-2] == self.history[-3]:
                    end, self.active = "same action 3 times", False
                elif len(self.history) >= self.max_actions:
                    end, self.active = "out of steps", False
                elif name == "scroll" and len(self.history) >= self.max_scrolls \
                        and all(h.startswith("scroll") for h in self.history[-self.max_scrolls:]):
                    end, self.active = f"stopped after {self.max_scrolls} scrolls", False
                else:
                    self.busy = True  # until the client says it performed the action
        return dict(out=out, name=name, arg=arg, ms=ms, prep=prep, forced=forced, p_wait=p_wait, end=end, tick=self.ticks, waits=self.waits, cid=self.cid)


# ---------------------------------------------------------------- TCP server
def recv_exact(c, n):
    b = bytearray()
    while len(b) < n:
        d = c.recv(n - len(b))
        if not d:
            raise ConnectionError("closed")
        b += d
    return bytes(b)


def recv_msg(c):
    h = json.loads(recv_exact(c, struct.unpack(">I", recv_exact(c, 4))[0]))
    return h, (recv_exact(c, h["n"]) if h.get("n") else b"")


def send_msg(c, h, body=b""):
    if body:
        h = dict(h, n=len(body))
    j = json.dumps(h).encode()
    c.sendall(struct.pack(">I", len(j)) + j + body)


def serve_client(c, model, hz, tmp, opts):
    c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    sess, alive, wlock, wake = Session(model, tmp, **opts), [True], threading.Lock(), threading.Event()

    def out(h):
        with wlock:
            send_msg(c, h)

    def ticker():
        while alive[0]:
            t0 = time.time()
            try:
                res = sess.tick()
                if res:
                    if res["name"] in (None, "wait"):
                        out({"t": "wait", "id": res["cid"], "ms": res["ms"], "out": res["out"][:40]})
                    elif res["name"] not in ("done", "answer"):
                        out({"t": "act", "id": res["cid"], "out": res["out"], "ms": res["ms"], "tick": res["tick"],
                             "waits": res["waits"], "forced": res["forced"]})
                    if res["end"]:
                        o = res["out"] if res["name"] in ("done", "answer") else None
                        out({"t": "end", "id": res["cid"], "out": o, "why": res["end"], "ms": res["ms"], "tick": res["tick"], "waits": res["waits"]})
                    print(f"{time.strftime('%H:%M:%S')} {res['ms']}ms {res['out'][:60]} {'(forced) ' if res['forced'] else ''}"
                          f"{'p_wait ' + str(res['p_wait']) + ' ' if res['p_wait'] is not None else ''}"
                          f"{res['end'] or ''}", flush=True)
            except (ConnectionError, OSError):
                break
            except Exception as e:  # keep ticking
                print("tick error:", repr(e), flush=True)
            wake.wait(max(0.0, 1.0 / hz - (time.time() - t0))); wake.clear()  # decide at once when something happened

    threading.Thread(target=ticker, daemon=True).start()
    try:
        while True:
            h, body = recv_msg(c)
            t = h["t"]
            if t == "f":
                sess.add_frame(h["ts"], body, bool(h.get("hi")), bool(h.get("v", 1)))
            elif t == "a":
                sess.add_audio(body, h.get("q"))
                if (h.get("q") or 0) >= sess.hold_s:
                    wake.set()
            elif t == "ae":
                sess.end_audio(h.get("id")); wake.set()
            elif t == "cmd":
                sess.start(h.get("goal"), h.get("id", 0), fresh=True)
                print(f"{time.strftime('%H:%M:%S')} command: {h.get('goal') or '(spoken)'}", flush=True)
            elif t == "x":
                sess.executed(h["ts"], h.get("id")); wake.set()
            elif t == "stop":
                sess.reset()
            elif t == "ping":
                out({"t": "pong", "ts": h.get("ts")})
    except (ConnectionError, OSError, ValueError):
        pass
    finally:
        alive[0] = False
        c.close()
        print("client gone", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt"); ap.add_argument("--port", type=int, default=8132); ap.add_argument("--hz", type=float, default=4.0)
    ap.add_argument("--undo", action="store_true", help="let the model go back by itself after a click")
    ap.add_argument("--drop-p", type=float, default=0.97, help="believe a wait() this sure after the speech ended (-1: never)")
    a = ap.parse_args()
    opts = dict(undo=a.undo, drop_p=a.drop_p if a.drop_p >= 0 else None)
    from gitclick.github_agent import Model
    model = Model(a.ckpt)
    tmp = "/dev/shm/gitclick_stream" if os.path.isdir("/dev/shm") else os.path.join(os.environ.get("TMPDIR", "/tmp"), "gitclick_stream")
    model.wait_tok = model.proc.tokenizer.encode("wait()", add_special_tokens=False)[0]
    try:  # warm up: the very first model call is ~1.5 s slower than the rest
        from PIL import Image
        w, b = Session(model, os.path.join(tmp, "warm")), io.BytesIO()
        Image.new("RGB", (1280, 800), (13, 17, 23)).save(b, "JPEG")
        w.start("Open the issues tab."); w.add_frame(time.time(), b.getvalue(), hi=True, video=False)
        print("warm-up:", (w.tick() or {}).get("ms"), "ms", flush=True)
    except Exception as e:
        print("warm-up failed:", repr(e), flush=True)
    s = socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind(("127.0.0.1", a.port)); s.listen(2)
    print(f"ready {a.ckpt} streaming on 127.0.0.1:{a.port} at {a.hz} Hz", flush=True)
    glock = threading.Lock()
    n = 0
    while True:
        c, _ = s.accept(); n += 1
        print("client connected", flush=True)
        threading.Thread(target=serve_client, args=(c, model, a.hz, os.path.join(tmp, str(n)), opts), daemon=True).start()
