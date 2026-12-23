#!/usr/bin/env python3
"""Run the fine-tuned WeMM GitHub agent (stage E) live on this Mac.

A separate Chrome (own profile, logged out, page fixed at 1280x800 like training) is driven over the DevTools
protocol, exactly as the closed-loop eval drives it: each step the model gets [clip of its previous action at 8 fps,
current screenshot] + goal (text, or your recorded voice) + its earlier actions, and returns one action:
click(x, y) / type("..") / key("enter") / scroll(x, y, "down", n) / back() / answer("..") on a 0-1000 grid.
The model runs on a GPU server (turn_server.py); this script reaches it through an ssh tunnel.

usage:
  live_client.py                              interactive: type a goal, or press Enter to speak one
  live_client.py --goal "Go to the pallets/flask repository."
  live_client.py --speak 6                    record 6 s from the mic as the goal
  live_client.py --start https://github.com/psf --goal "How many open pull requests does psf/requests have?"
"""
import argparse
import asyncio
import base64
import io
import json
import os
import re
import socket
import subprocess
import sys
import time
import wave
import zipfile

import aiohttp
from PIL import Image

W, H = 1280, 800
HERE = os.path.dirname(os.path.abspath(__file__))
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
CDP_PORT, SERVE_PORT = 9334, 8131
# The model server listens on 127.0.0.1 of the GPU machine. Set WEMM_SERVER to an ssh destination (for example
# user@gpu-host) and this script opens the tunnel itself; WEMM_SSH_KEY names a key file if you need one. Leave
# WEMM_SERVER unset when the server runs on this machine or you opened the tunnel yourself.
SERVER = os.environ.get("WEMM_SERVER", "")
TUNNEL = (["ssh"] + (["-i", os.path.expanduser(os.environ["WEMM_SSH_KEY"])] if os.environ.get("WEMM_SSH_KEY") else [])
          + ["-o", "BatchMode=yes", "-o", "ExitOnForwardFailure=yes", "-o", "ServerAliveInterval=30", "-N", "-L",
             f"{SERVE_PORT}:127.0.0.1:{SERVE_PORT}", SERVER])

# --- same prompt / action grammar as training (agent_io.py) ---
ACT = re.compile(r'^\s*(click|type|key|scroll|answer|back)\((.*)\)\s*$', re.S)
MAX_HIST = 8
KEYS = {"enter": "Enter", "escape": "Escape", "esc": "Escape", "tab": "Tab", "backspace": "Backspace",
        "ctrl": "Control", "control": "Control", "cmd": "Meta", "meta": "Meta", "alt": "Alt", "shift": "Shift",
        "up": "ArrowUp", "down": "ArrowDown", "left": "ArrowLeft", "right": "ArrowRight"}
VK = {"Enter": 13, "Escape": 27, "Tab": 9, "Backspace": 8, "ArrowLeft": 37, "ArrowUp": 38, "ArrowRight": 39,
      "ArrowDown": 40, "Control": 17, "Meta": 91, "Alt": 18, "Shift": 16}
MOD = {"Alt": 1, "Control": 2, "Meta": 4, "Shift": 8}
CURSOR_JS = """(() => {
  if (document.getElementById('wemm-cursor')) return;
  const c = document.createElement('div'); c.id = 'wemm-cursor';
  c.innerHTML = '<svg width="44" height="60" viewBox="0 0 22 30" style="filter: drop-shadow(1px 2px 2px rgba(0,0,0,.45))"><path d="M1 1 L1 25 L7 19 L11 29 L15 27 L11 18 L19 18 Z" fill="white" stroke="black" stroke-width="1.6"/></svg>';
  Object.assign(c.style, {position: 'fixed', left: '0px', top: '0px', zIndex: 2147483647, pointerEvents: 'none',
                          transition: 'left 0.45s ease, top 0.45s ease'});
  document.body.appendChild(c);
})()"""


def prompt(goal, history):
    if not history:
        return f"{goal}\nPrevious actions: none"
    h = history[-MAX_HIST:]
    off = len(history) - len(h)
    return goal + "\nPrevious actions:\n" + "\n".join(f"{off + i + 1}. {a}" for i, a in enumerate(h))


def parse(out):
    m = ACT.match(out.strip().split("\n")[0])
    if not m:
        return None, None
    name, args = m.group(1), m.group(2)
    if name == "back":
        return name, None
    if name == "click":
        n = re.findall(r"-?\d+(?:\.\d+)?", args)
        return (name, (float(n[0]), float(n[1]))) if len(n) >= 2 else (None, None)
    if name == "scroll":
        n = re.findall(r"-?\d+(?:\.\d+)?", args); d = re.search(r'"(up|down|left|right)"', args)
        if len(n) < 2:
            return None, None
        return name, (float(n[0]), float(n[1]), d.group(1) if d else "down", int(float(n[2])) if len(n) > 2 else 5)
    s = re.match(r'\s*"(.*)"\s*$', args, re.S)
    return name, (s.group(1) if s else args.strip().strip('"'))


def port_open(p):
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", p)) == 0


class Page:
    """One Chrome tab over CDP, with the eval's recorder: screenshot, 8 fps screencast clip, actions."""

    def __init__(self, http, target, out):
        self.http, self.target, self.out, self.n = http, target, out, 0
        self.i, self.pending, self.frames = 0, {}, []

    async def open(self):
        self.ws = await self.http.ws_connect(self.target["webSocketDebuggerUrl"], max_msg_size=0)
        self.reader = asyncio.create_task(self._read())
        await self.send("Page.enable"); await self.send("Runtime.enable")
        await self.send("Emulation.setDeviceMetricsOverride", {"width": W, "height": H, "deviceScaleFactor": 1, "mobile": False})

    async def _read(self):
        async for msg in self.ws:
            d = json.loads(msg.data)
            if "id" in d:
                f = self.pending.pop(d["id"], None)
                if f and not f.done():
                    f.set_result(d)
            elif d.get("method") == "Page.screencastFrame":
                p = d["params"]
                self.frames.append((p.get("metadata", {}).get("timestamp") or time.time(), p["data"]))
                asyncio.create_task(self.send("Page.screencastFrameAck", {"sessionId": p["sessionId"]}, wait=False))

    async def send(self, method, params=None, wait=True, timeout=20):
        self.i += 1; i = self.i
        fut = asyncio.get_running_loop().create_future(); self.pending[i] = fut
        await self.ws.send_str(json.dumps({"id": i, "method": method, "params": params or {}}))
        if not wait:
            self.pending.pop(i, None); return None
        d = await asyncio.wait_for(fut, timeout)
        if "error" in d:
            raise RuntimeError(f"{method}: {d['error']}")
        return d.get("result", {})

    async def js(self, expr):
        r = await self.send("Runtime.evaluate", {"expression": expr, "returnByValue": True})
        return r.get("result", {}).get("value")

    def path(self, ext):
        self.n += 1
        return os.path.join(self.out, f"{self.n:04d}.{ext}")

    async def url(self):
        return await self.js("location.href")

    async def wait_load(self, t=8.0):
        end = time.time() + t
        while time.time() < end:
            try:
                if await self.js("document.readyState") in ("interactive", "complete"):
                    return
            except Exception:
                pass
            await asyncio.sleep(0.2)

    async def goto(self, url):
        await self.send("Page.navigate", {"url": url})
        await asyncio.sleep(0.5); await self.wait_load(30)
        await asyncio.sleep(2.0)
        await self.js("window.scrollTo(0, 0)"); await asyncio.sleep(0.3)
        await self.js(CURSOR_JS)

    async def jpeg(self, q):
        r = await self.send("Page.captureScreenshot", {"format": "jpeg", "quality": q})
        return base64.b64decode(r["data"])

    async def shot(self):
        p = self.path("jpg")
        Image.open(io.BytesIO(await self.jpeg(85))).convert("RGB").save(p, quality=85)
        return p

    async def record(self, fn, fps=8.0):
        first = base64.b64encode(await self.jpeg(70)).decode()
        t0 = time.time()
        self.frames = [(t0 - 0.01, first)]
        await self.send("Page.startScreencast", {"format": "jpeg", "quality": 70, "maxWidth": W, "maxHeight": H})
        try:
            await fn()
        finally:
            await asyncio.sleep(0.3)
            await self.send("Page.stopScreencast")
        dur = time.time() - t0
        clip, last, k = [], None, 0
        fr = sorted(self.frames)
        for i in range(int(dur * fps)):
            t = t0 + i / fps
            while k < len(fr) and fr[k][0] <= t:
                last = fr[k][1]; k += 1
            if last is not None:
                clip.append(last)
        p = self.path("zip")
        with zipfile.ZipFile(p, "w", zipfile.ZIP_STORED) as z:
            for i, b in enumerate(clip):
                z.writestr(f"{i:05d}.jpg", base64.b64decode(b))
        return p

    async def mouse(self, typ, x, y, **kw):
        await self.send("Input.dispatchMouseEvent", {"type": typ, "x": x, "y": y, **kw})

    async def key(self, combo):
        parts = [KEYS.get(p.strip().lower(), p.strip()) for p in combo.split("+")]
        mods = sum(MOD.get(p, 0) for p in parts[:-1])
        k = parts[-1]
        vk = VK.get(k, ord(k.upper()) if len(k) == 1 else 0)
        ev = {"key": k, "code": k if len(k) > 1 else f"Key{k.upper()}", "windowsVirtualKeyCode": vk, "modifiers": mods}
        if k == "Enter":
            ev["text"] = "\r"
        elif len(k) == 1 and not mods & 7:
            ev["text"] = k
        await self.send("Input.dispatchKeyEvent", {"type": "keyDown", **ev})
        await self.send("Input.dispatchKeyEvent", {"type": "keyUp", **{a: b for a, b in ev.items() if a != "text"}})

    async def type(self, s):
        for ch in s:
            await self.send("Input.dispatchKeyEvent", {"type": "keyDown", "key": ch, "text": ch, "unmodifiedText": ch})
            await self.send("Input.dispatchKeyEvent", {"type": "keyUp", "key": ch})
            await asyncio.sleep(0.03)

    async def execute(self, name, arg):
        async def do():
            if name == "click":
                x, y = arg[0] * W / 1000, arg[1] * H / 1000
                await self.mouse("mouseMoved", x, y)
                await self.mouse("mousePressed", x, y, button="left", clickCount=1)
                await self.mouse("mouseReleased", x, y, button="left", clickCount=1)
            elif name == "type":
                await self.type(arg)
            elif name == "key":
                await self.key(arg)
            elif name == "scroll":
                x, y = arg[0] * W / 1000, arg[1] * H / 1000
                await self.mouse("mouseMoved", x, y)
                dx, dy = {"down": (0, 240), "up": (0, -240), "right": (240, 0), "left": (-240, 0)}[arg[2]]
                await self.mouse("mouseWheel", x, y, deltaX=dx * arg[3], deltaY=dy * arg[3])
            elif name == "back":
                await self.js("history.back()")
            await asyncio.sleep(1.6)
            await self.wait_load(8)
            await asyncio.sleep(0.4)
        return await self.record(do)


def b64(p):
    with open(p, "rb") as f:
        return base64.b64encode(f.read()).decode()


def record_voice(sec, path):
    import numpy as np
    import sounddevice as sd
    print(f"  speak now ({sec:.0f} s) ...", flush=True)
    a = sd.rec(int(sec * 16000), samplerate=16000, channels=1, dtype="int16"); sd.wait()
    peak = int(np.abs(a).max())
    with wave.open(path, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000); w.writeframes(a.tobytes())
    print(f"  recorded (peak level {peak}/32767{'  -- silent: check mic permission' if peak < 300 else ''})")
    return path


async def episode(http, start, goal, wav, out, max_steps):
    os.makedirs(out, exist_ok=True)
    async with http.put(f"http://127.0.0.1:{CDP_PORT}/json/new?about:blank") as r:  # fresh tab: no history
        target = await r.json()
    pg = Page(http, target, out)
    await pg.open()
    await pg.goto(start)
    log = open(os.path.join(out, "steps.jsonl"), "w")
    clip, history = None, []
    print(f"goal: {goal if not wav else '(spoken) ' + wav}\nstart: {start}")
    result = "out of steps"
    for step in range(max_steps):
        shot = await pg.shot()
        text = prompt(goal or "", history)
        if wav:
            text = text.split("\n", 1)[1]
        req = {"shot": b64(shot), "clip": b64(clip) if clip else None, "audio": b64(wav) if wav else None, "text": text}
        t0 = time.time()
        async with http.post(f"http://127.0.0.1:{SERVE_PORT}/act", json=req, timeout=aiohttp.ClientTimeout(total=120)) as r:
            res = await r.json()
        if "error" in res:
            result = "server error: " + res["error"]; break
        out_s = res["out"]
        print(f"  {step + 1:2d}. {out_s:<45} model {res['s']:.1f}s, round trip {time.time() - t0:.1f}s")
        log.write(json.dumps({"step": step, "out": out_s, "url": await pg.url(), "shot": shot, "s": res["s"]}) + "\n"); log.flush()
        name, arg = parse(out_s)
        history.append(out_s)
        if name is None:
            result = "unparsable: " + out_s[:60]; break
        if name == "answer":
            result = f"ANSWER: {arg}"; break
        if len(history) >= 3 and history[-1] == history[-2] == history[-3]:
            result = "stopped: same action 3 times"; break
        clip = await pg.execute(name, arg)
    print(f"=> {result}\n   final page: {await pg.url()}\n   log: {out}")
    pg.reader.cancel()
    await pg.ws.close()  # the tab stays open so you can look at it


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--goal"); ap.add_argument("--speak", type=float); ap.add_argument("--wav")
    ap.add_argument("--start", default="https://github.com"); ap.add_argument("--max-steps", type=int, default=15)
    a = ap.parse_args()
    procs = []
    if not port_open(CDP_PORT):
        prof = os.path.join(HERE, "chrome-profile")
        procs.append(subprocess.Popen([CHROME, f"--remote-debugging-port={CDP_PORT}", f"--user-data-dir={prof}",
                                       "--no-first-run", "--no-default-browser-check", "--window-size=1300,960",
                                       "about:blank"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
        for _ in range(50):
            if port_open(CDP_PORT):
                break
            time.sleep(0.2)
    tunnel = None
    if not port_open(SERVE_PORT) and SERVER:
        tunnel = subprocess.Popen(TUNNEL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(50):
            if port_open(SERVE_PORT):
                break
            time.sleep(0.2)
    try:
        async with aiohttp.ClientSession() as http:
            async with http.get(f"http://127.0.0.1:{SERVE_PORT}/", timeout=aiohttp.ClientTimeout(total=10)) as r:
                assert (await r.json())["ok"]
            once = bool(a.goal or a.speak or a.wav)
            while True:
                goal, wav = a.goal, a.wav
                out = os.path.join(HERE, "runs", time.strftime("%Y%m%d-%H%M%S"))
                os.makedirs(out, exist_ok=True)
                if not once:
                    goal = input("\ngoal (type it, or press Enter to speak; q to quit): ").strip()
                    if goal == "q":
                        break
                    if not goal:
                        wav = record_voice(6, os.path.join(out, "goal.wav"))
                elif a.speak:
                    wav = record_voice(a.speak, os.path.join(out, "goal.wav"))
                if wav:
                    goal = None
                await episode(http, a.start, goal, wav, out, a.max_steps)
                if once:
                    break
    finally:
        if tunnel:
            tunnel.terminate()


if __name__ == "__main__":
    asyncio.run(main())
