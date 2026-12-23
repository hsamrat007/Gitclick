#!/usr/bin/env python3
"""Voice-driven GitHub agent in YOUR Chromium browser (Brave or Chrome) (logged in): you speak the goal, the fine-tuned WeMM model
(running on a GPU server) hears the audio natively, watches the page as video, and drives Chrome with the
real mouse and keyboard until it answers (spoken back with `say`) or reaches the page.

Run it in Terminal (needs Terminal's Screen Recording, Accessibility and Microphone permissions):
    python voice_client.py
Before: open github.com in Chrome (front window). The script sets github.com zoom to 67% and resizes that window so
the page area is 853x533 points: the page then lays out as a 1280x800 page, the size the model was trained on.
Undo the zoom later with cmd+0 on a GitHub tab.

Safety: clicks are checked with Accessibility first; anything that would change your account (star, fork, watch,
follow, sponsor, merge, close, delete, comment, submit, sign out ...) is refused and the run stops. Typing into a
multi-line text box (comment fields) is refused too.

It listens all the time: just say the goal and pause. It stops listening while it works and while it speaks.
Ctrl+C quits.
"""
import argparse
import io
import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import wave
import zipfile

import AppKit
import ApplicationServices as AX
import numpy as np
import Quartz
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
BROWSERS = {"brave": "com.brave.Browser", "chrome": "com.google.Chrome", "edge": "com.microsoft.edgemac",
            "arc": "company.thebrowser.Browser"}
CHROME_ID = None  # set in main(): Brave if it is running, else Chrome (--browser to choose)
VP_W, VP_H, ZOOM = 853, 533, 0.666         # page area in points; at 67% zoom that is a 1280x800 CSS viewport
W, H = 1280, 800                           # what the model sees
SERVE_PORT = 8131
# The model server listens on 127.0.0.1 of the GPU machine. Set WEMM_SERVER to an ssh destination (for example
# user@gpu-host) and this script opens the tunnel itself; WEMM_SSH_KEY names a key file if you need one. Leave
# WEMM_SERVER unset when the server runs on this machine or you opened the tunnel yourself.
SERVER = os.environ.get("WEMM_SERVER", "")
TUNNEL = (["ssh"] + (["-i", os.path.expanduser(os.environ["WEMM_SSH_KEY"])] if os.environ.get("WEMM_SSH_KEY") else [])
          + ["-o", "BatchMode=yes", "-o", "ExitOnForwardFailure=yes", "-o", "ServerAliveInterval=30", "-N", "-L",
             f"{SERVE_PORT}:127.0.0.1:{SERVE_PORT}", SERVER])
BLOCK = re.compile(r"\b(star|starred|unstar|fork|watch|unwatch|sponsor|follow|unfollow|delete|remove|merge|"
                   r"close (issue|pull request|with comment)|reopen|comment|submit|sign out|leave|transfer|archive|"
                   r"block|report|approve|request changes|subscribe|unsubscribe|pin|lock|"
                   # money and sending, for sites other than GitHub
                   r"pay|pay now|send|withdraw|settle|settlement|finali[sz]e|confirm|checkout|place order|buy|"
                   r"purchase|cancel|refund|sign|publish|post)\b", re.I)

# ---------------------------------------------------------------- prompt / action grammar (same as training)
ACT = re.compile(r'^\s*(click|type|key|scroll|answer|back|done)\((.*)\)\s*$', re.S)
MAX_HIST = 8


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


# ---------------------------------------------------------------- macOS: Chrome window, Accessibility, capture, input
def ax(el, name):
    err, v = AX.AXUIElementCopyAttributeValue(el, name, None)
    return v if err == 0 else None


def ax_point(v):
    ok, p = AX.AXValueGetValue(v, 1, None)
    return (p.x, p.y) if ok else None


def ax_size(v):
    ok, s = AX.AXValueGetValue(v, 2, None)
    return (s.width, s.height) if ok else None


def frame(el):
    p, s = ax(el, "AXPosition"), ax(el, "AXSize")
    if p is None or s is None:
        return None
    (x, y), (w, h) = ax_point(p), ax_size(s)
    return x, y, w, h


def chrome():
    for app in AppKit.NSWorkspace.sharedWorkspace().runningApplications():
        if app.bundleIdentifier() == CHROME_ID:
            return app
    return None


def pick_browser(name):
    if name:
        return BROWSERS[name]
    running = {a.bundleIdentifier() for a in AppKit.NSWorkspace.sharedWorkspace().runningApplications()}
    for b in ("brave", "chrome", "edge", "arc"):
        if BROWSERS[b] in running:
            return BROWSERS[b]
    sys.exit("no Chromium browser running: open github.com in Brave or Chrome first")


def front_id():
    """Bundle id of the app in front, read fresh each time (NSWorkspace.frontmostApplication never updates in a
    script without a run loop): Accessibility's focused app, else the owner of the frontmost normal window."""
    err, app = AX.AXUIElementCopyAttributeValue(AX.AXUIElementCreateSystemWide(), "AXFocusedApplication", None)
    if err == 0 and app is not None:
        err, pid = AX.AXUIElementGetPid(app, None)
        a = AppKit.NSRunningApplication.runningApplicationWithProcessIdentifier_(pid) if err == 0 else None
        if a:
            return a.bundleIdentifier()
    opts = Quartz.kCGWindowListOptionOnScreenOnly | Quartz.kCGWindowListExcludeDesktopElements
    for w in Quartz.CGWindowListCopyWindowInfo(opts, Quartz.kCGNullWindowID) or []:
        if w.get("kCGWindowLayer", 1) == 0:
            a = AppKit.NSRunningApplication.runningApplicationWithProcessIdentifier_(w["kCGWindowOwnerPID"])
            return a.bundleIdentifier() if a else None
    return None


def activate(app=None):
    """Bring the browser to the front. `open -b` goes through LaunchServices, which recent macOS allows from a
    Terminal script (NSRunningApplication.activate from a background process is refused)."""
    for _ in range(4):
        if front_id() == CHROME_ID:
            return True
        subprocess.run(["open", "-b", CHROME_ID]); time.sleep(0.7)
    return front_id() == CHROME_ID


class Chrome:
    def __init__(self):
        self.app = chrome()
        if not self.app:
            sys.exit(f"{CHROME_ID} is not running: open github.com in it first")
        self.pid = self.app.processIdentifier()
        self.el = AX.AXUIElementCreateApplication(self.pid)
        self.expose()
        time.sleep(0.5)

    def window(self):
        return ax(self.el, "AXFocusedWindow") or (ax(self.el, "AXWindows") or [None])[0]

    def expose(self):
        """Ask the browser to expose web content to Accessibility (Chromium honours either attribute)."""
        for attr in ("AXManualAccessibility", "AXEnhancedUserInterface"):
            AX.AXUIElementSetAttributeValue(self.el, attr, True)

    def web_area(self):
        """The page rect: the AXWebArea if the browser exposes it, else worked out from the window layout (the
        biggest full-width group below the toolbar), which needs no web-content accessibility at all."""
        win = self.window()
        if win is None:
            return None, None
        best, todo, seen, groups, tool_bottom = None, [(win, 0)], 0, [], 0
        wf = frame(win)
        while todo and seen < 4000:
            el, d = todo.pop(0); seen += 1
            role = ax(el, "AXRole")
            if role == "AXWebArea":
                f = frame(el)
                if f and (best is None or f[2] * f[3] > best[2] * best[3]):
                    best = f
                continue
            if role in ("AXToolbar", "AXTabGroup", "AXTextField", "AXRadioButton", "AXPopUpButton", "AXButton") and d <= 10:
                f = frame(el)
                if f and f[1] + f[3] < wf[1] + wf[3] * 0.4:  # chrome at the top of the window, not page widgets
                    tool_bottom = max(tool_bottom, f[1] + f[3])
            if role == "AXGroup":
                f = frame(el)
                if f and f[2] >= wf[2] - 4 and f[3] > 200:
                    groups.append(f)
            if d < 14:
                todo += [(c, d + 1) for c in (ax(el, "AXChildren") or [])]
        if best or not wf:
            return win, best
        if tool_bottom:  # the page group starts at (or just under) the bottom of the toolbar/bookmarks bar
            cands = [g for g in groups if g[1] >= tool_bottom - 2 and abs(g[1] + g[3] - (wf[1] + wf[3])) < 4]
            if cands:
                return win, min(cands, key=lambda g: g[1])
            return win, (wf[0], tool_bottom, wf[2], wf[1] + wf[3] - tool_bottom)
        return win, None

    def fit(self):
        """Resize the front window so the page area is VP_W x VP_H points; returns the page rect."""
        for i in range(8):  # the window can take a moment to come back from another Space or the Dock
            win, vp = self.web_area()
            if vp:
                break
            self.expose()
            if i == 1:  # un-minimize every browser window
                for w in ax(self.el, "AXWindows") or []:
                    if ax(w, "AXMinimized"):
                        AX.AXUIElementSetAttributeValue(w, "AXMinimized", False)
            if i == 3:  # still nothing usable: open github.com, which brings up a normal window
                print("  no usable browser window found, opening github.com in it")
                subprocess.run(["open", "-b", CHROME_ID, "https://github.com"]); time.sleep(2)
            activate(); time.sleep(0.6)
        if not vp:
            lines = [f"focused window: {ax(win, 'AXTitle') if win is not None else None}"]
            for w in ax(self.el, "AXWindows") or []:
                lines.append(f"window {ax(w, 'AXTitle')!r} role={ax(w, 'AXRole')} sub={ax(w, 'AXSubrole')} "
                             f"min={ax(w, 'AXMinimized')} full={ax(w, 'AXFullScreen')} frame={frame(w)}")
                todo, roles, n = [(w, 0)], {}, 0
                while todo and n < 3000:
                    el, d = todo.pop(0); n += 1
                    r = ax(el, "AXRole"); roles[r] = max(roles.get(r, 0), d)
                    if d < 20:
                        todo += [(c, d + 1) for c in (ax(el, "AXChildren") or [])]
                lines.append(f"   roles(max depth): {roles}")
            os.makedirs(os.path.join(HERE, "runs"), exist_ok=True)
            open(os.path.join(HERE, "runs", "no_page_area.txt"), "w").write("\n".join(lines) + "\n")
            print("\n".join(lines))
            sys.exit(f"could not find the page area of {CHROME_ID}: make sure a normal (not minimized, not "
                     "full-screen) browser window with github.com is open on this desktop, then rerun")
        wx, wy, ww, wh = frame(win)
        tw, th = VP_W + (ww - vp[2]), VP_H + (wh - vp[3])
        scr = AppKit.NSScreen.mainScreen().visibleFrame()
        top = AppKit.NSScreen.mainScreen().frame().size.height - (scr.origin.y + scr.size.height)  # menu bar height
        nx, ny = min(max(wx, 0), max(0, scr.size.width - tw)), max(top, min(wy, top + scr.size.height - th))
        AX.AXUIElementSetAttributeValue(win, "AXPosition", AX.AXValueCreate(1, Quartz.CGPoint(nx, ny)))
        AX.AXUIElementSetAttributeValue(win, "AXSize", AX.AXValueCreate(2, Quartz.CGSize(tw, th)))
        time.sleep(0.8)
        win, vp = self.web_area()
        if abs(vp[2] - VP_W) > 2 or abs(vp[3] - VP_H) > 2:
            print(f"  note: page area is {vp[2]:.0f}x{vp[3]:.0f} pt, wanted {VP_W}x{VP_H} (screen too small?)")
        self.vp = vp
        self.wid = self.window_id(frame(win))
        return vp

    def window_id(self, f):
        info = Quartz.CGWindowListCopyWindowInfo(Quartz.kCGWindowListOptionOnScreenOnly, Quartz.kCGNullWindowID)
        best = None
        for w in info:
            if w.get("kCGWindowOwnerPID") != self.pid or w.get("kCGWindowLayer", 0) != 0:
                continue
            b = w["kCGWindowBounds"]
            d = abs(b["X"] - f[0]) + abs(b["Y"] - f[1]) + abs(b["Width"] - f[2]) + abs(b["Height"] - f[3])
            if best is None or d < best[0]:
                best = (d, w["kCGWindowNumber"])
        return best[1] if best else None

    def grab(self, small=False):
        """The page area only, from Chrome's own window (even if another window covers it), as 1280x800 RGB.
        small=True: a fast 1x capture at 640x400 for the video (the server shrinks video frames to ~100k pixels)."""
        x, y, w, h = self.vp
        rect = Quartz.CGRectMake(x, y, w, h)
        if self.wid:
            img = Quartz.CGWindowListCreateImage(rect, Quartz.kCGWindowListOptionIncludingWindow, self.wid,
                                                 Quartz.kCGWindowImageBoundsIgnoreFraming | (
                                                     Quartz.kCGWindowImageNominalResolution if small
                                                     else Quartz.kCGWindowImageBestResolution))
        else:
            img = Quartz.CGWindowListCreateImage(rect, Quartz.kCGWindowListOptionOnScreenOnly, Quartz.kCGNullWindowID,
                                                 Quartz.kCGWindowImageBestResolution)
        if img is None:
            raise RuntimeError("screen capture failed: allow Screen Recording for Terminal")
        iw, ih = Quartz.CGImageGetWidth(img), Quartz.CGImageGetHeight(img)
        data = Quartz.CGDataProviderCopyData(Quartz.CGImageGetDataProvider(img))
        im = Image.frombuffer("RGBA", (iw, ih), bytes(data), "raw", "BGRA", Quartz.CGImageGetBytesPerRow(img), 1)
        if small:
            return im.convert("RGB").resize((W // 2, H // 2), Image.BILINEAR)
        return im.convert("RGB").resize((W, H), Image.LANCZOS)

    def screen_pt(self, x, y):
        vx, vy, vw, vh = self.vp
        return vx + x / 1000 * vw, vy + y / 1000 * vh

    def what_at(self, sx, sy):
        sysw = AX.AXUIElementCreateSystemWide()
        err, el = AX.AXUIElementCopyElementAtPosition(sysw, float(sx), float(sy), None)
        if err != 0 or el is None:
            return ""
        words = []
        for _ in range(3):  # the element and two parents (a button's label is often on the parent)
            if ax(el, "AXRole") == "AXLink":  # links only open pages; account-changing actions are buttons
                return ""
            for a in ("AXTitle", "AXDescription", "AXValue", "AXHelp"):
                v = ax(el, a)
                if isinstance(v, str) and v.strip():
                    words.append(v.strip()[:80])
            el = ax(el, "AXParent")
            if el is None:
                break
        return " | ".join(dict.fromkeys(words))

    def focused_role(self):
        el = ax(self.el, "AXFocusedUIElement")
        return ax(el, "AXRole") if el is not None else None


KEYCODE = {"enter": 36, "return": 36, "escape": 53, "esc": 53, "tab": 48, "backspace": 51, "delete": 51,
           "left": 123, "right": 124, "down": 125, "up": 126, "space": 49, "a": 0, "s": 1, "d": 2, "f": 3, "h": 4,
           "g": 5, "z": 6, "x": 7, "c": 8, "v": 9, "b": 11, "q": 12, "w": 13, "e": 14, "r": 15, "y": 16, "t": 17,
           "o": 31, "u": 32, "i": 34, "p": 35, "l": 37, "j": 38, "k": 40, "n": 45, "m": 46, "/": 44, "-": 27,
           "=": 24, "0": 29, "[": 33, "]": 30}
FLAG = {"cmd": Quartz.kCGEventFlagMaskCommand, "meta": Quartz.kCGEventFlagMaskCommand,
        "ctrl": Quartz.kCGEventFlagMaskCommand, "control": Quartz.kCGEventFlagMaskCommand,  # ctrl+x on Linux = cmd+x here
        "alt": Quartz.kCGEventFlagMaskAlternate, "shift": Quartz.kCGEventFlagMaskShift}


def post(ev):
    Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev)


def mouse(kind, x, y):
    ev = Quartz.CGEventCreateMouseEvent(None, kind, Quartz.CGPoint(x, y), Quartz.kCGMouseButtonLeft)
    Quartz.CGEventSetFlags(ev, 0)  # never a cmd-click (that opens links in a new tab)
    post(ev)


def release_modifiers():
    """Key-up for cmd/ctrl/alt/shift so no synthetic modifier stays down after a shortcut."""
    for code in (55, 54, 59, 62, 58, 61, 56, 60):
        ev = Quartz.CGEventCreateKeyboardEvent(None, code, False)
        Quartz.CGEventSetFlags(ev, 0)
        post(ev)


def click(x, y):
    mouse(Quartz.kCGEventMouseMoved, x, y); time.sleep(0.08)
    mouse(Quartz.kCGEventLeftMouseDown, x, y); time.sleep(0.05)
    mouse(Quartz.kCGEventLeftMouseUp, x, y)


def key(combo):
    parts = [p.strip().lower() for p in combo.split("+")]
    flags = 0
    for p in parts[:-1]:
        flags |= FLAG.get(p, 0)
    code = KEYCODE.get(parts[-1])
    if code is None:
        raise ValueError(f"unknown key {combo!r}")
    for down in (True, False):
        ev = Quartz.CGEventCreateKeyboardEvent(None, code, down)
        Quartz.CGEventSetFlags(ev, flags)
        post(ev); time.sleep(0.03)
    if flags:
        release_modifiers()


def type_text(s):
    for ch in s:
        for down in (True, False):
            ev = Quartz.CGEventCreateKeyboardEvent(None, 0, down)
            Quartz.CGEventKeyboardSetUnicodeString(ev, len(ch.encode("utf-16-le")) // 2, ch)
            Quartz.CGEventSetFlags(ev, 0)
            post(ev)
        time.sleep(0.03)


def scroll(x, y, direction, n):
    mouse(Quartz.kCGEventMouseMoved, x, y); time.sleep(0.05)
    px = int(240 * ZOOM)  # training scrolled 240 CSS px per unit; at 80% zoom that is 192 points
    dy, dx = {"down": (-px, 0), "up": (px, 0), "right": (0, -px), "left": (0, px)}[direction]
    for _ in range(n):
        post(Quartz.CGEventCreateScrollWheelEvent(None, Quartz.kCGScrollEventUnitPixel, 2, dy, dx)); time.sleep(0.03)


# ---------------------------------------------------------------- recording
class Clip:
    """Frames of the page at 8 fps while an action runs (the model's 'previous action' video)."""

    def __init__(self, ch, fps=8.0):
        self.ch, self.dt, self.frames, self.on = ch, 1.0 / fps, [], False
        self.thumbs, self.lock = [], threading.Lock()

    def __enter__(self):
        self.on = True
        self.t = threading.Thread(target=self._run, daemon=True); self.t.start()
        return self

    def _run(self):
        nxt = time.time()
        while self.on:
            try:
                im = self.ch.grab(small=True)
                b = io.BytesIO(); im.save(b, "JPEG", quality=70)
                th = np.asarray(im.convert("L").resize((64, 40), Image.BILINEAR), dtype=np.int16)
                with self.lock:
                    self.frames.append(b.getvalue()); self.thumbs.append(th)
            except Exception:
                pass
            nxt += self.dt
            time.sleep(max(0.0, nxt - time.time()))

    def __exit__(self, *a):
        self.on = False; self.t.join()

    def settle(self, min_s, max_s, still_s=0.4, idle_s=1.6):
        """Wait until the page has changed and then been still for still_s (at least min_s in all); if nothing
        changes at all (a click that only moves focus), stop after idle_s. Never longer than max_s."""
        t0, need = time.time(), max(2, int(still_s / self.dt))
        while time.time() - t0 < max_s:
            time.sleep(self.dt)
            el = time.time() - t0
            if el < min_s:
                continue
            with self.lock:
                if not self.thumbs:
                    continue
                first, th = self.thumbs[0], self.thumbs[-need - 1:]
            changed = any(np.abs(a - first).mean() >= 1.0 for a in self.thumbs[1:])
            still = len(th) > need and all(np.abs(a - th[0]).mean() < 1.0 for a in th[1:])
            if still and (changed or el >= idle_s):
                return el
        return time.time() - t0

    def save(self, path):
        with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as z:
            for i, b in enumerate(self.frames):
                z.writestr(f"{i:05d}.jpg", b)
        return path


def cue(name):
    subprocess.Popen(["afplay", f"/System/Library/Sounds/{name}.aiff"])


def rms(a):
    return float(np.sqrt(np.mean(a.astype(np.float32) ** 2)))


class Listener:
    """Always-on mic for the whole session (opened and calibrated once): a thread cuts speech into utterances at
    each pause and queues them, so you can talk while the agent is working and a new command takes over at once."""

    def __init__(self, pause_s=0.6, max_s=15.0):
        import queue
        import sounddevice as sd
        self.sr, self.blk, self.pause_s, self.max_s = 16000, 1600, pause_s, max_s
        self.raw, self.utts, self.mute_until = queue.Queue(), queue.Queue(), 0.0
        self.stream = sd.InputStream(samplerate=self.sr, channels=1, dtype="int16", blocksize=self.blk,
                                     callback=lambda d, f, t, st: self.raw.put(d[:, 0].copy()))
        self.stream.start()
        cal = []
        for _ in range(6):
            try:
                cal.append(self.raw.get(timeout=3))
            except queue.Empty:
                sys.exit("no audio from the mic: System Settings > Privacy & Security > Microphone > allow this "
                         "terminal app, then restart it")
        if max(int(np.abs(c).max()) for c in cal) == 0:
            print("  the mic sends pure silence: allow Microphone for this terminal app, then restart it")
        self.thr = max(450.0, 3.0 * float(np.percentile([rms(c) for c in cal], 30)))
        threading.Thread(target=self._run, daemon=True).start()

    def mute(self, sec):  # ignore our own speaker (say / cues) for a moment
        self.mute_until = max(self.mute_until, time.time() + sec)

    def _run(self):
        sr, blk = self.sr, self.blk
        pre, chunks, quiet, run = [], None, 0, 0
        while True:
            a = self.raw.get()
            if time.time() < self.mute_until:
                pre, chunks, quiet = [], None, 0
                continue
            loud = rms(a) > self.thr
            if chunks is None:
                pre = (pre + [a])[-4:]
                run = run + 1 if loud else 0
                if run >= 2:  # 0.2 s of sound, not a single tap or click; no cue here (it ticked on every noise)
                    chunks, run = list(pre), 0
                continue
            chunks.append(a)
            quiet = 0 if loud else quiet + 1
            if quiet * blk / sr >= self.pause_s or len(chunks) * blk / sr >= self.max_s:
                u = np.concatenate(chunks); chunks, pre, quiet = None, [], 0
                if len(u) / sr >= 0.4 + self.pause_s + 0.4:  # a cough or a click is shorter
                    cue("Pop"); self.utts.put(u)

    def pending(self):
        return not self.utts.empty()

    def get(self, path):
        u = self.utts.get()
        with wave.open(path, "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(self.sr); w.writeframes(u.tobytes())
        print(f"\n  heard {len(u) / self.sr - self.pause_s:.1f} s of speech")
        return path


def speak(text, lis=None):
    """Say it without blocking the agent, with the mic muted for exactly as long as the Mac is talking (plus the
    room's echo), so the agent never hears its own "done" or answer as a new command."""
    def run():
        if lis:
            lis.mute(60)
        subprocess.run(["say", text])
        if lis:
            lis.mute_until = time.time() + 0.7
    threading.Thread(target=run, daemon=True).start()


# ---------------------------------------------------------------- the loop
_CONN = None


def ask(text, shot, clip, wav):
    """POST /act on one kept-alive connection (no new TCP + tunnel handshake per step)."""
    global _CONN
    import base64
    import http.client
    def b64(p):
        return base64.b64encode(open(p, "rb").read()).decode() if p else None
    req = json.dumps({"shot": b64(shot), "clip": b64(clip), "audio": b64(wav), "text": text}).encode()
    for attempt in range(2):
        try:
            if _CONN is None:
                _CONN = http.client.HTTPConnection("127.0.0.1", SERVE_PORT, timeout=120)
            _CONN.request("POST", "/act", req, {"Content-Type": "application/json"})
            return json.loads(_CONN.getresponse().read()), len(req)
        except (http.client.HTTPException, OSError):
            _CONN = None
            if attempt:
                raise


def episode(ch, goal, wav, out, max_steps, lis=None, wait=None):
    if not activate(ch.app):
        print("  could not bring Chrome to the front"); return
    clip, history, result, tw = None, [], "out of steps", None
    for step in range(max_steps):
        shot = os.path.join(out, f"{step:02d}.jpg"); ch.grab().save(shot, quality=85)
        if step == 0 and np.asarray(Image.open(shot).convert("L")).mean() < 90:
            print("  warning: the page looks dark. The model only saw GitHub's light theme "
                  "(github.com/settings/appearance -> Light)")
        text = prompt(goal or "", history)
        if wav:
            text = text.split("\n", 1)[1]  # spoken goal: the text keeps only the action history
        if lis is not None and lis.pending():
            result = "stopped: you gave a new command"; break
        t0 = time.time(); res, nbytes = ask(text, shot, clip, wav)
        if "error" in res:
            result = "server error " + res["error"]; break
        o = res["out"]
        print(f"  {step + 1:2d}. {o:<48} {time.time() - t0:.1f}s")
        name, arg = parse(o)
        history.append(o)
        with open(os.path.join(out, "steps.jsonl"), "a") as f:
            f.write(json.dumps({"step": step, "out": o, "s": res["s"], "rt": round(time.time() - t0, 2),
                                "kb": nbytes // 1024, "wait": tw}) + "\n")
        if name is None:
            result = "could not parse: " + o; break
        if name == "answer":
            result = "ANSWER: " + arg
            speak(arg, lis); break
        if name == "done":  # stage F models say done() when the goal page is on screen
            result = "DONE"
            speak("done", lis); break
        if len(history) >= 3 and history[-1] == history[-2] == history[-3]:
            result = "stopped: same action 3 times"; break
        # X, back(), X: the page X opened was the goal. Never repeat X (on other sites a click can create
        # something, e.g. a second draft invoice): go forward in history to that page and stop.
        if len(history) >= 3 and history[-2] == "back()" and history[-1] == history[-3] and name != "back":
            key("cmd+]"); release_modifiers()
            result = "DONE: it came back to the page it had opened (went forward to it, did not click again)"
            speak("done", lis); break
        looping = len(history) >= 4 and history[-1] == history[-3] and history[-2] == history[-4]
        if front_id() != CHROME_ID and not activate(ch.app):
            result = "stopped: Chrome is not in front"; break
        if name == "click":
            sx, sy = ch.screen_pt(*arg)
            what = ch.what_at(sx, sy)
            if BLOCK.search(what):
                result = f"REFUSED click on '{what[:60]}' (would change your account)"; break
        if name in ("type", "key") and ch.focused_role() == "AXTextArea":
            result = "REFUSED typing into a multi-line text box"; break
        if name == "key" and "enter" in arg.lower() and any(m in arg.lower() for m in ("cmd", "ctrl", "meta")):
            result = "REFUSED " + arg; break
        c = Clip(ch)
        with c:
            if name == "click":
                click(sx, sy)
            elif name == "type":
                type_text(arg)
            elif name == "key":
                key(arg)
            elif name == "scroll":
                scroll(*ch.screen_pt(arg[0], arg[1]), arg[2], arg[3])
            elif name == "back":
                key("cmd+[")
            if wait:
                time.sleep(wait); tw = wait
            else:  # stop as soon as the page has settled (training clips: 1.6 s + page load + 0.4 s)
                tw = round(c.settle(min_s=1.0, max_s=2.4), 2)
        clip = c.save(os.path.join(out, f"{step:02d}.zip"))
        if looping:
            result = "stopped: going back and forth"; break
    print(f"=> {result}\n   log: {out}")


def port_open(p):
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", p)) == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-steps", type=int, default=15)
    ap.add_argument("--browser", choices=sorted(BROWSERS), help="default: Brave if running, else Chrome")
    ap.add_argument("--wait", type=float, help="fixed wait after each action (default: until the page settles)")
    a = ap.parse_args()
    global CHROME_ID
    CHROME_ID = pick_browser(a.browser)
    tunnel = None
    if not port_open(SERVE_PORT) and SERVER:
        tunnel = subprocess.Popen(TUNNEL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(60):
            if port_open(SERVE_PORT):
                break
            time.sleep(0.25)
    try:
        urllib.request.urlopen(f"http://127.0.0.1:{SERVE_PORT}/", timeout=10)
    except Exception as e:
        sys.exit(f"model server not reachable through the tunnel: {e}")
    if not AX.AXIsProcessTrusted():
        host = os.environ.get("TERM_PROGRAM", "this terminal app")
        sys.exit(f"{host} is not allowed to control the computer. Run this from Cursor's terminal (already allowed), "
                 f"or add {host} in System Settings > Privacy & Security > Accessibility (and Screen Recording), "
                 "quit it fully and reopen it.")
    ch = Chrome()
    if not activate():
        sys.exit("could not bring the browser to the front")
    key("cmd+0"); time.sleep(0.3)
    for _ in range(4):  # 100% -> 90 -> 80 -> 75 -> 67
        key("cmd+-"); time.sleep(0.3)
    release_modifiers(); time.sleep(0.4)
    vp = ch.fit()
    print(f"{CHROME_ID} page area {vp[2]:.0f}x{vp[3]:.0f} pt at ({vp[0]:.0f},{vp[1]:.0f}), zoom 67%. Model: the step server (turn_server.py).")
    import sounddevice as sd
    print(f"mic: {sd.query_devices(kind='input')['name']}")
    lis = Listener()
    print("\nListening. Just say what you want on GitHub (pause to finish). Ctrl+C quits.")
    try:
        while True:
            out = os.path.join(HERE, "runs", time.strftime("%Y%m%d-%H%M%S")); os.makedirs(out, exist_ok=True)
            wav = lis.get(os.path.join(out, "goal.wav"))
            episode(ch, None, wav, out, a.max_steps, lis=lis, wait=a.wait)
            print("\nListening ...")
    except KeyboardInterrupt:
        print("\nbye")
    finally:
        if tunnel:
            tunnel.terminate()


if __name__ == "__main__":
    main()
