#!/usr/bin/env python3
"""Streaming voice agent for your browser (stage G model): no turns. The mic and the screen go to the model on the
GPU server all the time; about 4 times a second the model either acts or waits (while you are still talking or a page
is still loading), so it starts the moment you finish and takes the next step the moment the page is ready.
Speaking again while it works replaces the command.

Uses the window, input and safety code of voice_client.py (same folder). Run:  python stream_client.py
Logs: runs/<time>-s/ (goal.wav, events.jsonl, a screenshot per action).
"""
import argparse
import io
import json
import os
import queue
import socket
import struct
import subprocess
import sys
import threading
import time
import wave

import numpy as np
from PIL import Image

import voice_client as V

PORT = 8132
TUNNEL = [a.replace(f"{V.SERVE_PORT}:127.0.0.1:{V.SERVE_PORT}", f"{PORT}:127.0.0.1:{PORT}") for a in V.TUNNEL]
SR, BLK = 16000, 1600  # 100 ms mic blocks


class Link:
    """The TCP connection: length-prefixed JSON header + raw bytes (see stream_server.py)."""

    def __init__(self):
        self.lock, self.s = threading.Lock(), None
        self.connect()

    def connect(self):
        """(Re)connect. The ssh tunnel accepts a connection even when the server is down, so wait for its answer."""
        s = socket.create_connection(("127.0.0.1", PORT), timeout=10)
        try:
            s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            s.settimeout(6)
            j = json.dumps({"t": "ping"}).encode()
            s.sendall(struct.pack(">I", len(j)) + j)
            if self._read(s).get("t") != "pong":
                raise ConnectionError("unexpected answer")
            s.settimeout(None)
        except (OSError, ValueError, struct.error) as e:
            s.close()
            raise ConnectionError(str(e) or "no answer from the server")
        with self.lock:
            old, self.s = self.s, s
        if old:
            old.close()

    def send(self, h, body=b""):
        if body:
            h = dict(h, n=len(body))
        j = json.dumps(h).encode()
        with self.lock:
            try:
                self.s.sendall(struct.pack(">I", len(j)) + j + body)
            except OSError:
                pass  # the reader (main loop) notices a lost connection and reconnects

    @staticmethod
    def _read(s):
        def exact(n):
            b = bytearray()
            while len(b) < n:
                d = s.recv(n - len(b))
                if not d:
                    raise ConnectionError("server closed the connection")
                b += d
            return bytes(b)
        return json.loads(exact(struct.unpack(">I", exact(4))[0]))

    def recv(self):
        return self._read(self.s)


class Pump(threading.Thread):
    """Screen -> server while a command is active: a small frame every 125 ms (the video) and a full-size frame
    whenever the page changed, right after an action, and at the start (the screenshot the model clicks on)."""

    def __init__(self, ch, link):
        super().__init__(daemon=True)
        self.ch, self.link, self.on, self.force = ch, link, False, False
        self.last_hi, self.hi_thumb, self.hi_t = None, None, 0.0

    def run(self):
        nxt = time.time()
        while True:
            if not self.on:
                time.sleep(0.02); nxt = time.time(); continue
            try:
                ts = time.time()
                im = self.ch.grab(small=True)
                th = np.asarray(im.convert("L").resize((64, 40), Image.BILINEAR), dtype=np.int16)
                b = io.BytesIO(); im.save(b, "JPEG", quality=70)
                self.link.send({"t": "f", "ts": ts, "hi": 0}, b.getvalue())
                if self.force or self.hi_thumb is None or np.abs(th - self.hi_thumb).mean() >= 0.5 or ts - self.hi_t > 1.0:
                    self.force = False
                    ts = time.time()
                    hi = self.ch.grab()
                    b = io.BytesIO(); hi.save(b, "JPEG", quality=82)
                    self.link.send({"t": "f", "ts": ts, "hi": 1, "v": 0}, b.getvalue())
                    self.last_hi, self.hi_thumb, self.hi_t = hi, th, ts
            except (ConnectionError, OSError):
                return
            except Exception as e:
                print("  capture error:", repr(e)[:100])
            nxt += 0.125
            time.sleep(max(0.0, nxt - time.time()))

    def start_cmd(self):
        self.hi_thumb, self.force, self.on = None, True, True


class Mic:
    """Always-on mic. A command starts once 0.4 s of speech has been heard (so a cough never starts one); its audio
    is streamed as it arrives, each piece with how long you have been silent, and ends after END_S of silence
    (on_end tells the server you have finished). Speech after that = a new command."""
    END = 6  # 100 ms blocks of silence that end a command

    def __init__(self, on_start, on_audio, on_end):
        import sounddevice as sd
        self.on_start, self.on_audio, self.on_end, self.mute_until = on_start, on_audio, on_end, 0.0
        self.q = queue.Queue()
        self.stream = sd.InputStream(samplerate=SR, channels=1, dtype="int16", blocksize=BLK,
                                     callback=lambda d, f, t, st: self.q.put(d[:, 0].copy()))
        self.stream.start()
        cal = []
        for _ in range(6):
            try:
                cal.append(self.q.get(timeout=3))
            except queue.Empty:
                sys.exit("no audio from the mic: allow Microphone for this terminal app (System Settings > Privacy & "
                         "Security), then restart it")
        self.thr = max(450.0, 3.0 * float(np.percentile([V.rms(c) for c in cal], 30)))
        threading.Thread(target=self._run, daemon=True).start()

    def mute(self, sec):
        self.mute_until = max(self.mute_until, time.time() + sec)

    def _run(self):
        pre, buf, loud_n, quiet, live = [], None, 0, 0, False
        while True:
            a = self.q.get()
            if time.time() < self.mute_until:
                pre, buf, loud_n, quiet, live = [], None, 0, 0, False
                continue
            loud = V.rms(a) > self.thr
            if buf is None and not live:  # idle: wait for speech
                pre = (pre + [a])[-3:]
                if loud:
                    buf, loud_n, quiet = list(pre), 1, 0
                continue
            quiet = 0 if loud else quiet + 1
            if not live:  # a candidate: needs 0.5 s of speech before it becomes a command
                buf.append(a); loud_n += loud
                if loud_n >= 4:
                    live = True
                    self.on_start(); self.on_audio(np.concatenate(buf).tobytes(), quiet); buf = None
                elif quiet >= 4:
                    buf, pre = None, []
                continue
            self.on_audio(a.tobytes(), quiet)  # streaming the command
            if quiet >= self.END:
                self.on_end(); live, pre = False, []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--browser", choices=sorted(V.BROWSERS), help="default: Brave if running, else Chrome")
    ap.add_argument("--say-done", action="store_true", help='say "done" aloud after each command (mutes the mic meanwhile)')
    ap.add_argument("--silent", action="store_true", help="never talk: answers are only printed, the mic is never muted")
    a = ap.parse_args()
    V.CHROME_ID = V.pick_browser(a.browser)
    tunnel = None
    if not V.port_open(PORT) and V.SERVER:
        tunnel = subprocess.Popen(TUNNEL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(60):
            if V.port_open(PORT):
                break
            time.sleep(0.25)
    try:
        link = Link()
    except OSError as e:
        sys.exit(f"streaming server not reachable through the tunnel (port {PORT}): {e}")
    if not V.AX.AXIsProcessTrusted():
        sys.exit("this terminal app is not allowed to control the computer: run it from Cursor's terminal, or allow it "
                 "in System Settings > Privacy & Security > Accessibility (and Screen Recording)")
    ch = V.Chrome()
    if not V.activate():
        sys.exit("could not bring the browser to the front")
    V.key("cmd+0"); time.sleep(0.3)
    for _ in range(4):  # 100% -> 90 -> 80 -> 75 -> 67
        V.key("cmd+-"); time.sleep(0.3)
    V.release_modifiers(); time.sleep(0.4)
    vp = ch.fit()
    print(f"{V.CHROME_ID} page area {vp[2]:.0f}x{vp[3]:.0f} pt at ({vp[0]:.0f},{vp[1]:.0f}). Streaming to the model server (stream_server.py).")

    st = {"out": None, "wav": None, "t_cmd": 0.0, "t_voice": 0.0, "n": 0, "waits": 0, "live": False, "first": None, "id": 0}
    lock = threading.Lock()
    pump = Pump(ch, link); pump.start()

    def on_start():  # speech became a command (called from the mic thread)
        with lock:
            if st["wav"]:
                st["wav"].close()
            st["out"] = os.path.join(V.HERE, "runs", time.strftime("%Y%m%d-%H%M%S") + "-s"); os.makedirs(st["out"], exist_ok=True)
            w = wave.open(os.path.join(st["out"], "goal.wav"), "wb"); w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
            st.update(wav=w, t_cmd=time.time(), n=0, waits=0, live=True, first=None, id=st["id"] + 1)
        link.send({"t": "cmd", "goal": None, "id": st["id"]})
        pump.start_cmd()
        print("\n● listening / working ...", flush=True)

    def on_audio(pcm, quiet):  # quiet = 100 ms blocks of silence so far
        with lock:
            if not st["live"]:
                return
            st["wav"].writeframes(pcm)
            if quiet == 0:
                st["t_voice"] = time.time()  # the last moment you were heard talking
        link.send({"t": "a", "q": quiet / 10}, pcm)

    def on_end():
        link.send({"t": "ae", "id": st["id"]})

    def log(ev):
        with lock:
            out = st["out"]
        if out:
            with open(os.path.join(out, "events.jsonl"), "a") as f:
                f.write(json.dumps(dict(ev, t=round(time.time() - st["t_cmd"], 2))) + "\n")

    def finish(msg, say=None):
        with lock:
            st["live"] = False
        pump.on = False
        tv = st["t_voice"]
        if msg == "stopped: no command heard":  # background speech or noise: nothing was done
            print("  (ignored: not a command)", flush=True)
            return
        first = f", first action {st['first'] - tv:+.1f} s after you stopped" if st["first"] else ""
        print(f"=> {msg}  ({st['n']} actions, {st['waits']} waits{first}, {time.time() - tv:.1f} s after you stopped)\n"
              f"   log: {st['out']}", flush=True)
        if say:
            V.speak(say, mic)

    mic = Mic(on_start, on_audio, on_end)
    import sounddevice as sd
    print(f"mic: {sd.query_devices(kind='input')['name']}")
    print("\nJust talk. The mic stays on: say the next thing whenever you like, also while it is still working "
          "(that replaces the command). Ctrl+C quits.")
    try:
        while True:
            try:
                m = link.recv()
            except (OSError, ValueError, struct.error) as e:  # the server restarted (new model) or the tunnel dropped
                with lock:
                    st["live"] = False
                pump.on = False
                print(f"\nlost the server ({e}); reconnecting ...", flush=True)
                t_lost = time.time()
                while True:
                    time.sleep(2)
                    try:
                        if not V.port_open(PORT) and V.SERVER:
                            if tunnel:
                                tunnel.terminate()
                            tunnel = subprocess.Popen(TUNNEL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                            time.sleep(3)
                        link.connect()
                        break
                    except OSError:
                        if time.time() - t_lost > 1200:
                            raise ConnectionError("the server did not come back in 20 minutes")
                print("reconnected. Just talk.", flush=True)
                continue
            if not st["live"] or m.get("id") != st["id"]:
                continue  # a late message for a command that was stopped or replaced
            if m["t"] == "wait":
                st["waits"] += 1
                continue
            if m["t"] == "end":
                log(m)
                o = m.get("out")
                if o and o.startswith("answer"):
                    _, arg = V.parse(o)
                    finish("ANSWER: " + str(arg), None if a.silent else str(arg))
                elif o:
                    finish("DONE", "done" if a.say_done and not a.silent else None)  # silent: the mic never closes
                else:
                    finish("stopped: " + m.get("why", "?"))
                continue
            if m["t"] != "act":
                continue
            o = m["out"]; name, arg = V.parse(o)
            st["n"] += 1
            if st["first"] is None:
                st["first"] = time.time()
            print(f"  {st['n']:2d}. {o:<46} model {m['ms']} ms, {time.time() - st['t_voice']:+.1f} s", flush=True)
            if pump.last_hi is not None:
                pump.last_hi.save(os.path.join(st["out"], f"{st['n'] - 1:02d}.jpg"), quality=85)
            log(m)
            refuse = None
            if V.front_id() != V.CHROME_ID and not V.activate(ch.app):
                refuse = "the browser is not in front"
            elif name == "click":
                sx, sy = ch.screen_pt(*arg)
                what = ch.what_at(sx, sy)
                if V.BLOCK.search(what):
                    refuse = f"REFUSED click on '{what[:60]}' (would change your account)"
            elif name in ("type", "key") and ch.focused_role() == "AXTextArea":
                refuse = "REFUSED typing into a multi-line text box"
            elif name == "key" and "enter" in arg.lower() and any(k in arg.lower() for k in ("cmd", "ctrl", "meta")):
                refuse = "REFUSED " + arg
            if refuse:
                link.send({"t": "stop"}); finish(refuse)
                continue
            ts = time.time()
            if name == "click":
                V.click(sx, sy)
            elif name == "type":
                V.type_text(arg)
            elif name == "key":
                V.key(arg)
            elif name == "scroll":
                V.scroll(*ch.screen_pt(arg[0], arg[1]), arg[2], arg[3])
            elif name == "back":
                V.key("cmd+[")
            pump.force = True
            link.send({"t": "x", "ts": ts, "id": m.get("id")})
    except KeyboardInterrupt:
        print("\nbye")
    except ConnectionError as e:
        print(f"\nlost the server: {e}")
    finally:
        if tunnel:
            tunnel.terminate()
        os._exit(0)  # skip interpreter teardown (PyObjC objects crash there on this macOS)


if __name__ == "__main__":
    main()
