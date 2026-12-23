"""Shared by the stage-D data generator (gh_traj.py) and the closed-loop eval (github_agent.py), so the training rows
and the test see exactly the same prompt, action vocabulary and browser execution."""
import re

from gitclick.page_capture import H, W, nap

ACT = re.compile(r'^\s*(click|type|key|scroll|answer|back|done|wait)\((.*)\)\s*$', re.S)
MAX_HIST = 8
KEYS = {"enter": "Enter", "escape": "Escape", "esc": "Escape", "tab": "Tab", "backspace": "Backspace",
        "ctrl": "Control", "control": "Control", "cmd": "Meta", "meta": "Meta", "alt": "Alt", "shift": "Shift",
        "up": "ArrowUp", "down": "ArrowDown", "left": "ArrowLeft", "right": "ArrowRight"}


def prompt(goal, history):
    """The goal plus the model's own earlier actions (the last MAX_HIST, numbered from the episode start)."""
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
    if name in ("back", "done", "wait"):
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


def key_name(k):
    return "+".join(KEYS.get(p.strip().lower(), p.strip()) for p in k.split("+"))


def execute(r, name, arg):
    """Run one action in the browser while recording it; returns (clip path, seconds, frames)."""
    def do():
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
                r.page.go_back(wait_until="domcontentloaded", timeout=15000)
            except Exception:
                pass
        nap(1.6)
        try:
            r.page.wait_for_load_state("domcontentloaded", timeout=8000)
        except Exception:
            pass
        nap(0.4)
    return r.record(do)


FIRST_ITEM_JS = r"""
([repo, kind]) => {
  // first issue/PR link of the list itself: below the Open/Closed bar, so pinned items above the list are skipped
  const bar = [...document.querySelectorAll('a[href*="state%3Aclosed"]')].find(a => /^Closed/.test((a.innerText || '').trim()));
  const y = bar ? bar.getBoundingClientRect().bottom : 0;
  const rx = new RegExp('/' + repo.replace('/', '\\/') + '/' + kind + '/\\d+$');
  const a = [...document.querySelectorAll('a[href]')].find(a => rx.test(a.getAttribute('href')) && a.getBoundingClientRect().top > y
                                                          && (a.innerText || '').trim().length > 2);
  return a ? a.getAttribute('href') : null;
}
"""
