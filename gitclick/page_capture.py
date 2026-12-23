"""Rich GitHub examples on real github.com (logged out, read-only): all action types, plus examples that can only
be answered from the video, and the raw material for examples that can only be answered from speech.

Each task appends rows to OUT/rows.jsonl:
  {"media": [...], "prompt": str, "target": str, "box"?: [x1,y1,x2,y2] (0-1000), "kind": str, "need": "video"|"none",
   "repo": str, "speech"?: str (to be spoken), "speech_at"?: seconds into the clip, "clip_s"?: float}

Kinds
  type_goto      click "Go to file", type a filename, press Enter              (click, type, key)
  key_escape     a menu is open; close it                                       (key)
  scroll_readme  scroll down to the README                                      (scroll)
  answer_*       stars / forks / license / latest release, read off the page   (answer)
  toast          a notification shows for ~1 s and is gone in the last frame   (video)
  count_change   a counter on the page changes during the clip                 (video)
  menu_count     the Code menu opens and closes N times                         (video)
  memory         three pages visited; "go back to the first issue I opened"    (video, click)
  point          a pointer hovers an item while the user says "click that one" (video + speech timing)

usage: page_capture.py OUT_DIR REPO [REPO ...] [--pause 1.5] [--seed 0]
"""
import argparse
import base64
import io
import json
import os
import random
import re
import string
import time
import zipfile

from PIL import Image
from playwright.sync_api import sync_playwright

W, H = 1280, 800
import os as _os
import sys as _sys

_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # the repository root, so this file also runs as a script
from gitclick.elements_js import ELEMENTS_JS  # noqa: E402

CURSOR_JS = r"""
() => {
  if (document.getElementById('wemm-cursor')) return;
  const c = document.createElement('div'); c.id = 'wemm-cursor';
  c.innerHTML = '<svg width="44" height="60" viewBox="0 0 22 30" style="filter: drop-shadow(1px 2px 2px rgba(0,0,0,.45))"><path d="M1 1 L1 25 L7 19 L11 29 L15 27 L11 18 L19 18 Z" fill="white" stroke="black" stroke-width="1.6"/></svg>';
  Object.assign(c.style, {position: 'fixed', left: '0px', top: '0px', zIndex: 2147483647, pointerEvents: 'none',
                          transition: 'left 0.45s ease, top 0.45s ease'});
  document.body.appendChild(c);
}
"""
TOAST_JS = r"""
([text, x, y, kind]) => {
  const t = document.createElement('div'); t.className = 'wemm-toast'; t.textContent = text;
  const colors = {ok: ['#1f883d', 'white'], warn: ['#fff8c5', '#4d2d00'], err: ['#cf222e', 'white'], info: ['#0969da', 'white']};
  const [bg, fg] = colors[kind] || colors.info;
  Object.assign(t.style, {position: 'fixed', left: x + 'px', top: y + 'px', zIndex: 2147483646, background: bg,
    color: fg, padding: '12px 18px', borderRadius: '8px', font: '600 15px -apple-system, Segoe UI, sans-serif',
    boxShadow: '0 8px 24px rgba(0,0,0,.25)', maxWidth: '420px'});
  document.body.appendChild(t);
}
"""


PAGE = None


def nap(sec):
    """Wait while keeping playwright's event loop running: Chrome sends the next screencast frame only after the last
    one is acked, and acks go out only while playwright is pumping events (a bare time.sleep freezes the clip)."""
    if PAGE is not None:
        PAGE.wait_for_timeout(max(1, int(sec * 1000)))
    else:
        time.sleep(sec)


def grid_pt(x, y):
    return round(min(max(x, 0), W - 1) * 1000 / W), round(min(max(y, 0), H - 1) * 1000 / H)


def box1000(b):
    return [round(max(b[0], 0) * 1000 / W), round(max(b[1], 0) * 1000 / H), round(min(b[2], W) * 1000 / W),
            round(min(b[3], H) * 1000 / H)]


def name(e):
    return (e["text"] or e["label"]).strip()


def code(rng, n=6):
    return "".join(rng.choice(string.ascii_uppercase + string.digits) for _ in range(n))


TOASTS = [
    ("Order #{n} confirmed - arriving {day}", "ok"), ("Build #{n} failed on main", "err"),
    ("Coupon {c}: {p}% off your next order", "warn"), ("Deploy {h} succeeded in {s}s", "ok"),
    ("New comment from {who}: \"{word}\"", "info"), ("Payment declined: error code {e}", "err"),
    ("Your verification code is {d}", "info"), ("Meeting moved to {hh}:{mm}", "warn"),
    ("{k} files uploaded", "ok"), ("Session expires in {s} seconds", "warn"),
]
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"]
WHO = ["Priya", "Arjun", "Sam", "Mei", "Lucas", "Fatima", "Kenji", "Olu"]
WORDS = ["looks good", "can you rebase?", "ship it", "needs tests", "nice catch", "LGTM"]


def toast_text(rng):
    t, kind = rng.choice(TOASTS)
    return t.format(n=rng.randint(1000, 99999), day=rng.choice(DAYS), c=code(rng), p=rng.choice([10, 15, 20, 25, 30, 40]),
                    h=code(rng, 7).lower(), s=rng.randint(5, 90), who=rng.choice(WHO), word=rng.choice(WORDS),
                    e=rng.randint(10, 99), d=rng.randint(100000, 999999), hh=rng.randint(9, 18),
                    mm=rng.choice(["00", "15", "30", "45"]), k=rng.randint(2, 40)), kind


class Rec:
    def __init__(self, page, out, pause):
        self.page, self.out, self.pause = page, out, pause
        self.cdp = page.context.new_cdp_session(page)
        self.cdp.on("Page.screencastFrame", self._frame)
        self.frames = []; self.rows = open(os.path.join(out, "rows.jsonl"), "a")
        md = os.path.join(out, "media")  # continue after the highest number (files can be deleted: never reuse one)
        self.n = max([int(f.split(".")[0]) for f in os.listdir(md) if f.split(".")[0].isdigit()] or [0]) if os.path.isdir(md) else 0
        os.makedirs(os.path.join(out, "media"), exist_ok=True)

    def _frame(self, ev):
        # Chrome's own capture time: playwright only delivers events when the script calls into it, so the arrival
        # time can be seconds late during a nap()
        self.frames.append((ev.get("metadata", {}).get("timestamp") or time.time(), ev["data"]))
        try:
            self.cdp.send("Page.screencastFrameAck", {"sessionId": ev["sessionId"]})
        except Exception:
            pass

    def path(self, ext):
        self.n += 1
        return os.path.join(self.out, "media", f"{self.n:07d}.{ext}")

    def shot(self):
        p = self.path("jpg")
        Image.open(io.BytesIO(self.page.screenshot(type="jpeg", quality=85, timeout=15000))).convert("RGB").save(p, quality=85)
        return p

    def elements(self):
        return self.page.evaluate(ELEMENTS_JS)

    def record(self, fn, fps=8.0):
        """Run fn() while recording; returns (clip.zip path, seconds)."""
        first = base64.b64encode(self.page.screenshot(type="jpeg", quality=70, timeout=15000)).decode()
        t0 = time.time()
        self.frames = [(t0 - 0.01, first)]  # screencast only sends frames on repaint
        self.cdp.send("Page.startScreencast", {"format": "jpeg", "quality": 70, "maxWidth": W, "maxHeight": H})
        try:
            fn()
        finally:
            nap(0.3)
            self.cdp.send("Page.stopScreencast")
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
        return p, dur, len(clip)

    def emit(self, **row):
        self.rows.write(json.dumps(row) + "\n"); self.rows.flush()

    def fresh(self, url, scheme=None):
        """Open url in a new tab with no history (back() on an episode's first page must not reach the pages of the
        previous episode), closing the old tab. scheme: "dark"/"light" sets prefers-color-scheme (GitHub follows it
        logged out on repo pages; the github.com landing page stays light)."""
        global PAGE
        old = self.page
        self.page = old.context.new_page(); self.page.set_default_timeout(20000)
        try:
            self.cdp.detach()
        except Exception:
            pass
        self.cdp = self.page.context.new_cdp_session(self.page)
        self.cdp.on("Page.screencastFrame", self._frame)
        if PAGE is old:
            PAGE = self.page
        old.close()
        if scheme:
            self.page.emulate_media(color_scheme=scheme)
        self.goto(url)

    def goto(self, url):
        self.page.goto(url, wait_until="domcontentloaded", timeout=30000)
        nap(2.0)
        self.page.evaluate("() => window.scrollTo(0, 0)"); nap(0.3)
        self.page.evaluate(CURSOR_JS)

    def cursor(self, x, y, wait=0.5):
        self.page.evaluate("([x,y]) => {const c=document.getElementById('wemm-cursor'); if(c){c.style.left=x+'px'; c.style.top=y+'px';}}", [x, y])
        nap(wait)


def video(path, fps=8.0, frames=32, pixels=32 * 200704):
    return {"type": "video", "path": path, "fps": fps, "max_frames": frames, "total_pixels": pixels}


def img(path):
    return {"type": "image", "path": path}


def code_button(r):
    loc = r.page.locator('button[aria-haspopup="true"]', has_text=re.compile(r"^\s*Code\s*$")).first
    try:
        loc.wait_for(state="visible", timeout=8000)
        b = loc.bounding_box()
    except Exception:
        return None
    return {"box": [b["x"], b["y"], b["x"] + b["width"], b["y"] + b["height"]]} if b else None


COUNTER_JS = r"""
([href, value]) => {
  const a = document.querySelector('a[href="' + href + '"][data-tab-item]') || document.querySelector('a[href="' + href + '"]');
  if (!a) return null;
  const leaf = [...a.querySelectorAll('span')].reverse().find(s => s.children.length === 0 && /^[\d][\d,.]*k?$/i.test(s.textContent.trim()));
  if (!leaf) return null;
  const old = leaf.textContent.trim();
  if (value !== null) leaf.textContent = value;
  return old;
}
"""


# ---------------------------------------------------------------- tasks

def t_answers(r, repo, rng):
    owner, proj = repo.split("/")
    r.goto(f"https://github.com/{repo}")
    els = r.elements(); shot = r.shot(); n = 0
    for e in els:
        h, nm = e["href"] or "", name(e)
        m = re.search(r"([\d.,]+\s*[kKmM]?)", nm)
        if (re.search(rf"/{owner}/{proj}/stargazers$", h) or (nm.startswith("Star") and "login" in h)) and m:
            q, a = rng.choice([f"How many stars does {repo} have?", "How many stars does this repo have?"]), f"{m.group(1)} stars"
        elif re.search(rf"/{owner}/{proj}/forks$", h) and m:
            q, a = rng.choice([f"How many forks does {repo} have?", "How many forks?"]), f"{m.group(1)} forks"
        elif re.search(rf"/{owner}/{proj}/releases/tag/", h) and nm:
            q, a = "What is the latest release?", f"The latest release is {nm.split(' Latest')[0].strip()}."
        elif re.search(r"license", h, re.I) and nm and "license" in nm.lower():
            q, a = "What license does this project use?", f"{nm}."
        else:
            continue
        r.emit(media=[img(shot)], prompt=q, target=f'answer("{a}")', kind="answer", need="none", repo=repo)
        n += 1
    return n


def t_type_goto(r, repo, rng):
    owner, proj = repo.split("/")
    r.goto(f"https://github.com/{repo}")
    els = r.elements()
    files = [name(e) for e in els if re.search(rf"/{owner}/{proj}/blob/", e["href"] or "") and len(name(e)) > 2]
    box = next((e for e in els if "go to file" in (name(e) + e["label"]).lower()), None)
    if not files or not box:
        return 0
    target = rng.choice(files); task = f"Find the file {target} in this repo."
    s0 = r.shot()
    r.emit(media=[img(s0)], prompt=task, target="click(%d, %d)" % grid_pt((box["box"][0] + box["box"][2]) / 2, (box["box"][1] + box["box"][3]) / 2),
           box=box1000(box["box"]), kind="type_goto", step=0, need="none", repo=repo)
    clip, dur, nf = r.record(lambda: (r.page.mouse.click((box["box"][0] + box["box"][2]) / 2, (box["box"][1] + box["box"][3]) / 2), nap(1.2)))
    s1 = r.shot()
    r.emit(media=[video(clip, frames=16, pixels=16 * 100352), img(s1)], prompt=task, target=f'type("{target}")',
           kind="type_goto", step=1, need="none", repo=repo)
    r.page.keyboard.type(target, delay=40); nap(1.5)
    s2 = r.shot()
    r.emit(media=[img(s2)], prompt=task, target='key("Enter")', kind="type_goto", step=2, need="none", repo=repo)
    r.page.keyboard.press("Enter"); nap(1.5)
    return 3


def t_scroll(r, repo, rng):
    r.goto(f"https://github.com/{repo}")
    s0 = r.shot()
    x, y = rng.randint(200, 900), rng.randint(300, 700)
    q = rng.choice(["Scroll down to the README.", "Scroll down a bit.", "Show me the README below.", "Scroll down."])
    r.emit(media=[img(s0)], prompt=q, target='scroll(%d, %d, "down", 5)' % grid_pt(x, y), kind="scroll", need="none", repo=repo)
    r.page.mouse.wheel(0, 1200); nap(1.0)
    s1 = r.shot()
    r.emit(media=[img(s1)], prompt=rng.choice(["Scroll back up to the top.", "Go back up.", "Scroll up."]),
           target='scroll(%d, %d, "up", 5)' % grid_pt(x, y), kind="scroll", need="none", repo=repo)
    return 2


def t_key_escape(r, repo, rng):
    r.goto(f"https://github.com/{repo}")
    btn = code_button(r)
    if not btn:
        return 0
    r.page.mouse.click((btn["box"][0] + btn["box"][2]) / 2, (btn["box"][1] + btn["box"][3]) / 2); nap(1.0)
    s = r.shot()
    r.emit(media=[img(s)], prompt=rng.choice(["Close this menu.", "Close the popup.", "Get rid of this dropdown."]),
           target='key("Escape")', kind="key", need="none", repo=repo)
    r.page.keyboard.press("Escape"); nap(0.5)
    return 1


def t_toast(r, repo, rng):
    r.goto(f"https://github.com/{repo}")
    text, kind = toast_text(rng)
    x, y = rng.choice([(W - 460, 80), (W - 460, H - 120), (40, H - 120), (W // 2 - 200, 70)])
    show = rng.uniform(0.8, 1.6)

    def act():
        nap(rng.uniform(0.4, 1.0))
        r.page.evaluate(TOAST_JS, [text, x, y, kind]); nap(show)
        r.page.evaluate("() => document.querySelectorAll('.wemm-toast').forEach(t => t.remove())")
        nap(rng.uniform(0.6, 1.2))
    clip, dur, nf = r.record(act)
    last = r.shot()
    q = rng.choice(["What did that notification say?", "What did the popup that just showed say?",
                    "Read me the message that just flashed.", "What was that alert?"])
    r.emit(media=[video(clip), img(last)], prompt=q, target=f'answer("{text}")', kind="toast", need="video",
           repo=repo, clip_s=round(dur, 2))
    return 1


def t_count_change(r, repo, rng):
    owner, proj = repo.split("/")
    r.goto(f"https://github.com/{repo}")
    href, which = rng.choice([(f"/{owner}/{proj}/issues", "issues"), (f"/{owner}/{proj}/pulls", "pull requests")])
    old = r.page.evaluate(COUNTER_JS, [href, None])
    if not old:
        return 0
    new = str(rng.randint(2, 9999))

    def act():
        nap(rng.uniform(0.6, 1.2))
        r.page.evaluate(COUNTER_JS, [href, new]); nap(rng.uniform(0.8, 1.4))
        r.page.evaluate(COUNTER_JS, [href, old])  # back, so the last frame can't tell
        nap(0.5)
    clip, dur, nf = r.record(act)
    last = r.shot()
    r.emit(media=[video(clip), img(last)], prompt=f"The {which} count just flickered. What number did it show?",
           target=f'answer("It showed {new}, then went back to {old}.")', kind="count_change", need="video", repo=repo)
    return 1


def t_menu_count(r, repo, rng):
    r.goto(f"https://github.com/{repo}")
    btn = code_button(r)
    if not btn:
        return 0
    n = rng.randint(1, 3); cx, cy = (btn["box"][0] + btn["box"][2]) / 2, (btn["box"][1] + btn["box"][3]) / 2

    def act():
        nap(0.4)
        for _ in range(n):
            r.page.mouse.click(cx, cy); nap(0.55)
            r.page.keyboard.press("Escape"); nap(0.45)
    clip, dur, nf = r.record(act)
    last = r.shot()
    words = {1: "once", 2: "twice", 3: "three times"}
    r.emit(media=[video(clip, frames=40, pixels=40 * 150528), img(last)], prompt="How many times did the Code menu open just now?",
           target=f'answer("{words[n]}")', kind="menu_count", need="video", repo=repo)
    return 1


def t_memory(r, repo, rng):
    owner, proj = repo.split("/")
    r.goto(f"https://github.com/{repo}/issues")
    items = [e for e in r.elements() if re.search(rf"/{owner}/{proj}/issues/\d+$", e["href"] or "") and len(name(e)) > 8]
    if len(items) < 3:
        return 0
    a, b = rng.sample(items[:8], 2)

    def act():
        for it in (a, b):
            r.page.mouse.click((it["box"][0] + it["box"][2]) / 2, (it["box"][1] + it["box"][3]) / 2)
            r.page.wait_for_load_state("domcontentloaded", timeout=20000); nap(1.6)
            r.page.go_back(wait_until="domcontentloaded", timeout=20000); nap(1.6)
            r.page.evaluate(CURSOR_JS)
    clip, dur, nf = r.record(act, fps=3.0)
    els = r.elements(); last = r.shot()
    tgt = next((e for e in els if e["href"] == a["href"]), None)
    if not tgt:
        return 0
    cx, cy = (tgt["box"][0] + tgt["box"][2]) / 2, (tgt["box"][1] + tgt["box"][3]) / 2
    q = rng.choice(["Open the first issue I looked at again.", "Go back to the issue I opened before the last one."])
    r.emit(media=[video(clip, fps=3.0, frames=40, pixels=40 * 100352), img(last)], prompt=q,
           target="click(%d, %d)" % grid_pt(cx, cy), box=box1000(tgt["box"]), kind="memory", need="video", repo=repo,
           clip_s=round(dur, 2))
    return 1


def t_point(r, repo, rng):
    """The pointer hovers an item while the user says "click that one"; by the last frame it has moved away."""
    owner, proj = repo.split("/")
    r.goto(f"https://github.com/{repo}")
    cands = [e for e in r.elements() if len(name(e)) > 2 and e["box"][2] - e["box"][0] > 30 and 90 < e["box"][1] < H - 60]
    if len(cands) < 4:
        return 0
    first, other = rng.sample(cands, 2)
    fx, fy = (first["box"][0] + first["box"][2]) / 2, (first["box"][1] + first["box"][3]) / 2
    ox, oy = (other["box"][0] + other["box"][2]) / 2, (other["box"][1] + other["box"][3]) / 2
    two = rng.random() < 0.35
    marks = {}

    def act():
        r.cursor(rng.randint(500, 800), rng.randint(300, 500), 0.4)
        t0 = time.time()
        r.cursor(fx, fy, 0.5); marks["at"] = time.time() - t0 + 0.25; nap(0.9)
        if two:
            r.cursor(ox, oy, 0.5); nap(0.8)
        r.cursor(rng.randint(40, W - 40), rng.randint(H - 120, H - 40), 0.6)
    clip, dur, nf = r.record(act)
    last = r.shot()
    if two:
        speech, target_el, at = "click the first one I pointed at", first, dur - 0.8
    else:
        speech, target_el, at = rng.choice(["click that one", "open this", "click this", "that one, click it"]), first, marks.get("at", 1.0)
    cx, cy = (target_el["box"][0] + target_el["box"][2]) / 2, (target_el["box"][1] + target_el["box"][3]) / 2
    r.emit(media=[video(clip), img(last)], prompt="", speech=speech, speech_at=round(max(0.2, at), 2),
           target="click(%d, %d)" % grid_pt(cx, cy), box=box1000(target_el["box"]), kind="point", need="video+audio",
           repo=repo, clip_s=round(dur, 2))
    return 1


POINT_NOW = ["click that one", "open this one", "that one", "click this", "this one, click it", "open that",
             "yeah click that", "go to this one", "that one please", "click here"]
ORD = {0: "first", 1: "second", 2: "third"}


def t_point2(r, repo, rng, per_page=8):
    """Pointer pauses on 2-3 items. Either "click that one" is spoken DURING one pause (answer: the item under the
    pointer at that moment - only the audio timing says which), or "the second one I pointed at" is said at the end.
    By the last frame the pointer has left, so the screenshot alone can't tell."""
    owner, proj = repo.split("/")
    n = 0
    for url in rng.sample([f"https://github.com/{repo}", f"https://github.com/{repo}/issues",
                           f"https://github.com/{repo}/pulls"], 3):
        r.goto(url)
        cands = [e for e in r.elements() if len(name(e)) > 1 and e["box"][2] - e["box"][0] > 24
                 and 70 < (e["box"][1] + e["box"][3]) / 2 < H - 70]
        if len(cands) < 6:
            continue
        for _ in range(per_page):
            k = rng.choice([2, 2, 3])
            items = []
            for e in rng.sample(cands, len(cands)):
                c = ((e["box"][0] + e["box"][2]) / 2, (e["box"][1] + e["box"][3]) / 2)
                if all(abs(c[0] - d[0]) + abs(c[1] - d[1]) > 160 for _, d in items):
                    items.append((e, c))
                if len(items) == k:
                    break
            if len(items) < k:
                continue
            pauses = [rng.uniform(1.0, 1.5) for _ in items]
            arrive = []

            def act():
                r.cursor(rng.randint(80, W - 80), rng.randint(120, H - 120), 0.5)
                t0 = time.time()
                for (e, c), p in zip(items, pauses):
                    r.cursor(c[0] + rng.uniform(-6, 6), c[1] + rng.uniform(-3, 3), 0.0)
                    nap(0.45); arrive.append(time.time() - t0 + 0.5); nap(p)
                r.cursor(rng.choice([rng.randint(30, 200), rng.randint(W - 200, W - 30)]), rng.randint(H - 90, H - 30), 0.7)
            clip, dur, nf = r.record(act)
            last = r.shot()
            if rng.random() < 0.6:
                j = rng.randrange(k); speech = rng.choice(POINT_NOW); at = arrive[j] + 0.3; mode = "timed"
            else:
                j = rng.choice(list(range(k)) + [k - 1]); at = dur - 0.2; mode = "ordinal"
                word = "last" if (j == k - 1 and rng.random() < 0.4) else ORD[j]
                speech = rng.choice([f"click the {word} one I pointed at", f"open the {word} one",
                                     f"the {word} thing I pointed to, click it"])
            e = items[j][0]
            cx, cy = (e["box"][0] + e["box"][2]) / 2, (e["box"][1] + e["box"][3]) / 2
            r.emit(media=[video(clip, frames=48, pixels=48 * 301056), img(last)], prompt="", speech=speech,
                   speech_at=round(at, 2), target="click(%d, %d)" % grid_pt(cx, cy), box=box1000(e["box"]),
                   kind="point", mode=mode, pauses=k, need="video+audio", repo=repo, clip_s=round(dur, 2))
            n += 1
    return n


TASKS = [t_answers, t_type_goto, t_scroll, t_key_escape, t_toast, t_toast, t_toast, t_count_change, t_count_change,
         t_menu_count, t_menu_count, t_memory, t_memory, t_point2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("repos", nargs="+"); ap.add_argument("--pause", type=float, default=1.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tasks", default="", help="comma list of task function names (default: the full mix)")
    a = ap.parse_args()
    tasks = [globals()[t] for t in a.tasks.split(",")] if a.tasks else TASKS
    os.makedirs(a.out, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path="/usr/bin/google-chrome", headless=True, args=["--no-first-run", "--disable-gpu"])
        ctx = browser.new_context(viewport={"width": W, "height": H}, device_scale_factor=1, locale="en-US")
        page = ctx.new_page(); page.set_default_timeout(20000)
        global PAGE
        PAGE = page
        r = Rec(page, a.out, a.pause)
        for i, repo in enumerate(a.repos):
            rng = random.Random(f"{a.seed}-{repo}")
            got = {}
            for t in tasks:
                try:
                    got[t.__name__] = got.get(t.__name__, 0) + t(r, repo, rng)
                except Exception as e:
                    got[t.__name__] = f"err {str(e)[:60]}"
                nap(a.pause)
            print(f"[{i+1}/{len(a.repos)}] {repo} {got}", flush=True)
        browser.close()


if __name__ == "__main__":
    main()
