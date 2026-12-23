"""Stage D/E data: goal-only multi-step trajectories on live github.com from a scripted, state-based expert.

Each step the expert looks at the live page (URL + visible DOM elements) and picks the next action; the row is
[clip of the previous action, screenshot] + prompt(goal, history) -> action, the same format github_agent.py tests.
In about a third of episodes one injected mistake (a wrong click or scroll) is executed and kept in the history
but not trained on; the expert then recovers from wherever it landed (back(), Escape, or carrying on), so the model
sees recovery and learns not to repeat itself. Answers are only given once the number/tag is on screen.

Stage E adds: more task kinds (forks, branches, license, language, closed PR, PR search), a random start page for
every kind (repo home, github.com, the owner's page or another repo), mistakes at any step (a wrong click, a scroll,
or a back() that may do nothing), and recovery that goes back once and then moves forward.

Stage F adds: a done() row when a navigation goal is reached (the model never learned to stop before: live it
reached the page, went back and re-opened it), the dark theme in half the episodes (prefers-color-scheme), five
"open the X page" kinds that contrast with the "tell me X" kinds, and more casual goal wordings.

usage: record_tasks.py OUT_DIR REPO [REPO ...] [--seed 0] [--mistake 0.45] [--others repos.train]
"""
import argparse
import fcntl
import time
import json
import os
import random
import re
import sys
import urllib.parse

from playwright.sync_api import sync_playwright

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # the repository root, so this file also runs as a script
from gitclick import page_capture  # noqa: E402
from gitclick.agent_io import FIRST_ITEM_JS, execute, prompt  # noqa: E402
from gitclick.github_agent import gt_closed, gt_closedpr, gt_file, gt_prword, gt_release, gt_word  # noqa: E402
from gitclick.page_capture import COUNTER_JS, ELEMENTS_JS, H, W, Rec, grid_pt, img, nap, video  # noqa: E402

GOALS = {
    "release": ["What is the latest release of {r}?", "Find the newest release version of {r}.",
                "Which version did {r} release most recently?", "What's the newest version of {r}?"],
    "prcount": ["How many open pull requests does {r} have?", "Tell me the number of open PRs in {r}.",
                "Find out how many pull requests are open in {r}.",
                "How many PRs are open on {r}?"],
    "issuecount": ["How many open issues does {r} have?", "Tell me the number of open issues in {r}.",
                   "How many issues are open in {r}?"],
    "file": ["Open the file {t} in {r}.", "Show me {t} from {r}.", "Navigate to {t} in the {r} repo.", "Open {t} in {r}."],
    "closed": ["Open the newest closed issue in {r}.", "Show me the latest closed issue of {r}.",
               "Open the most recently closed issue of {r}."],
    "findrepo": ["Go to the {r} repository.", "Open {r} on GitHub.", "Take me to the {r} repo.", "Open {r}.",
                 "Show me the {r} repo.", "Pull up {r}."],
    "search": ["Search {r}'s issues for \"{t}\" and open one of the results.",
               "Find an issue in {r} mentioning \"{t}\" and open it."],
    "commit": ["Open the latest commit in {r}.", "Show me the most recent commit of {r}.",
               "Open the newest commit of {r}."],
    "newestpr": ["Open the newest open pull request in {r}.", "Show me the latest pull request in {r}.",
                 "Open the most recent pull request of {r}."],
    "forks": ["How many forks does {r} have?", "Tell me the fork count of {r}.", "How many times has {r} been forked?", "What's the fork count of {r}?"],
    "branches": ["How many branches does {r} have?", "Tell me the number of branches in {r}.",
                 "Find out how many branches {r} has.", "How many branches are in {r}?"],
    "license": ["What license does {r} use?", "Which license is {r} released under?", "Tell me the license of {r}.", "What's the license of {r}?"],
    "language": ["What is the main programming language of {r}?", "Which language is {r} mostly written in?",
                 "Tell me the primary language of {r}.", "What language is {r} written in?"],
    "closedpr": ["Open the newest closed pull request in {r}.", "Show me the most recently closed PR of {r}.",
                 "Open the latest closed PR of {r}."],
    "prsearch": ["Search {r}'s pull requests for \"{t}\" and open one of the results.",
                 "Find a pull request in {r} mentioning \"{t}\" and open it."],
    # stage F: open a page (navigate, then done()) -- contrasts with the question kinds above (answer on screen)
    "openreleases": ["Open the releases page of {r}.", "Show me the releases of {r}.", "Go to {r}'s releases.",
                     "Take me to the list of releases in {r}."],
    "openissues": ["Open the issues of {r}.", "Show me {r}'s issues.", "Go to the issues tab of {r}.",
                   "Take me to the issue list of {r}."],
    "openpulls": ["Open the pull requests of {r}.", "Show me {r}'s PRs.", "Go to the pull requests tab of {r}.",
                  "Take me to the open PRs of {r}."],
    "openbranches": ["Open the branches page of {r}.", "Show me the branches of {r}.", "Go to {r}'s branch list."],
    "opencommits": ["Open the commit history of {r}.", "Show me the commits of {r}.", "Go to the list of commits in {r}."],
}
OPEN = {"openreleases": r"/releases", "openissues": r"/issues", "openpulls": r"/pulls", "openbranches": r"/branches",
        "opencommits": r"/commits(/[^/]+)?"}
TOP_JS = r"""([home, rx]) => { const re = new RegExp('^' + rx + '$', 'i');
  const a = [...document.querySelectorAll('a[href]')].find(a => { try {
      const p = new URL(a.href).pathname.replace(/\/$/, '').toLowerCase();
      return p.startsWith(home) && re.test(p.slice(home.length)) && a.getBoundingClientRect().height > 0; } catch (x) { return false; } });
  return a ? a.getBoundingClientRect().top : null; }"""
REPO_KINDS = ("release", "file", "closed", "search", "commit", "newestpr", "forks", "branches", "license", "language",
              "closedpr", "prsearch") + tuple(OPEN)
OVERLAY_JS = r"""() => !!([...document.querySelectorAll('[role=dialog],[role=menu],details[open] > :not(summary),dialog[open]')]
  .find(e => { const r = e.getBoundingClientRect(); return r.width > 40 && r.height > 40 && getComputedStyle(e).visibility !== 'hidden'; }))"""
FOCUS_JS = "() => { const a = document.activeElement; return a ? [a.tagName, a.id || '', (a.getAttribute('aria-label') || '') + ' ' + (a.getAttribute('placeholder') || ''), a.value || ''] : null }"


SEARCH_LOCK = os.path.join(os.environ.get("TMPDIR", "/tmp"), "gh_search.lock")
SEARCH_GAP = 9.0  # seconds between searches across all workers (logged-out search is rate limited per IP)


def search_slot():
    """Block until this worker may send a search (shared across processes through a lock file)."""
    with open(SEARCH_LOCK, "a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.seek(0)
        try:
            last = float(f.read().strip() or 0)
        except ValueError:
            last = 0
        wait = last + SEARCH_GAP - time.time()
        if wait > 0:
            nap(wait)
        f.seek(0); f.truncate(); f.write(str(time.time())); f.flush()
        fcntl.flock(f, fcntl.LOCK_UN)


def unblock(r):
    """If GitHub shows its rate-limit page, wait and reload off camera (never part of the data)."""
    for i in range(3):
        txt = r.page.evaluate("() => document.body ? document.body.innerText.slice(0, 3000) : ''")
        if "secondary rate limit" not in txt.lower() and "too many requests" not in txt.lower():
            return
        nap(30 + 30 * i)
        search_slot()
        try:
            r.page.reload(wait_until="domcontentloaded", timeout=30000); nap(2)
        except Exception:
            pass
    raise Stuck("rate limited")


class Stuck(Exception):
    pass


def url(r):
    return r.page.url.split("#")[0]


def path(r):
    p = urllib.parse.urlparse(url(r))
    return p.path.rstrip("/") or "/", urllib.parse.unquote_plus(p.query)


HIT_JS = r"""([x, y, box]) => {
  const t = document.elementFromPoint(x, y); if (!t) return false;
  const c = t.closest('a, button, input, summary, [role=button], [role=tab], [role=link]'); if (!c) return false;
  const r = c.getBoundingClientRect();
  return Math.abs(r.left - box[0]) < 3 && Math.abs(r.top - box[1]) < 3 && Math.abs(r.right - box[2]) < 3;
}"""
PAGE_REF = {}


def click(e, right=False):
    """Click the element's centre, or for a wrapped link a point on its first line (the box centre can be blank)."""
    b = e["box"]
    pts = [(b[2] - 24 if right else (b[0] + b[2]) / 2, (b[1] + b[3]) / 2), ((b[0] + b[2]) / 2, b[1] + 10),
           (b[0] + min(60, (b[2] - b[0]) / 2), b[1] + 10)]
    pg = PAGE_REF.get("page")
    x, y = pts[0]
    if pg is not None:
        x, y = next((pt for pt in pts if pg.evaluate(HIT_JS, [pt[0], pt[1], b])), pts[0])
    gx, gy = grid_pt(x, y)
    return f"click({gx}, {gy})", ("click", (gx, gy)), e


def find(es, pat, field="href", ymin=0):
    rx = re.compile(pat, re.I)
    return next((e for e in es if rx.search(e[field] or "") and e["box"][1] >= ymin), None)


def scroll(d="down"):
    return f'scroll(500, 600, "{d}", 3)', ("scroll", (500, 600, d, 3)), None


def answer(s):
    return f'answer("{s}")', ("answer", s), None


TYPE = lambda s: (f'type("{s}")', ("type", s), None)  # noqa: E731
KEY = lambda k: (f'key("{k}")', ("key", k), None)  # noqa: E731
BACK = ("back()", ("back", None), None)


def path_href(e):
    h = e["href"] or ""
    return urllib.parse.urlparse(h).path.rstrip("/") if h.startswith("http") else h.split("?")[0].rstrip("/")


class Expert:
    """next(r) -> (action string, parsed action, target element or None), or 'done'. Raises Stuck."""

    def __init__(self, kind, repo, t):
        self.kind, self.repo, self.t = kind, repo, t
        self.scrolls = 0
        self.selected = False
        self.entered = False
        self.escaped = False
        self.mistake_from = None  # set by episode() after an injected mistake: the URL before it

    def in_repo(self, p):
        return p.lower() == self.home().lower() or p.lower().startswith(self.home().lower() + "/")

    def next(self, r):
        if urllib.parse.urlparse(url(r)).netloc != "github.com":
            return BACK
        es = r.page.evaluate(ELEMENTS_JS)
        p, q = path(r)
        came, self.mistake_from = self.mistake_from, None
        if came and url(r) != came:  # an injected mistake moved us: undo it once
            a = self.off_path(r, es)
        elif self.kind in REPO_KINDS and not self.in_repo(p):
            a = self.via_owner(r, es, p, q) if self.owner_pages(p, q) else self.via_search(r, es, p, q)
        else:
            a = (self.k_open if self.kind in OPEN else getattr(self, "k_" + self.kind))(r, es, p, q)
        if a == "done" or a is None:
            return a
        if a[1][0] == "scroll":
            self.scrolls += 1
            if self.scrolls > 5:
                raise Stuck(f"too many scrolls at {url(r)[19:100]}")
            yy = 560 + 40 * (self.scrolls % 3)  # never three identical actions in a row (the test stops on that)
            return f'scroll(500, {yy}, "{a[1][1][2]}", 3)', ("scroll", (500, yy, a[1][1][2], 3)), None
        return a

    # ---- shared pieces
    def home(self):
        return f"/{self.repo}"

    def off_path(self, r, es):
        """Recovery: close an open menu/dialog first, otherwise go back."""
        if r.page.evaluate(OVERLAY_JS):
            return KEY("Escape")
        return BACK

    def via_search(self, r, es, p, q):
        """From any GitHub page to the repo home: a direct link if the page shows one (an owner page listing the
        repo), otherwise the header search (works logged out)."""
        direct = next((e for e in es if path_href(e).lower() == self.home().lower()), None)
        if direct and p != "/search":
            return click(direct)
        if p == "/search":
            unblock(r)
            es = r.page.evaluate(ELEMENTS_JS)
            e = next((e for e in es if path_href(e).lower() == self.home().lower()), None)
            return click(e) if e else scroll()
        f = r.page.evaluate(FOCUS_JS)
        if f and f[0] == "INPUT" and "search" in (f[2] + f[1]).lower() and "issues" not in f[1]:
            if f[3].strip().lower() != self.repo.lower():
                if f[3].strip() and not self.selected:
                    self.selected = True
                    return KEY("ctrl+a")
                return TYPE(self.repo)
            search_slot()
            return KEY("Enter")
        e = next((e for e in es if "search or jump to" in e["label"].lower()), None)
        return click(e) if e else self.off_path(r, es)

    def owner_pages(self, p, q):
        o = self.repo.split("/")[0].lower()
        return p.lower() in (f"/{o}", f"/orgs/{o}/repositories")

    def via_owner(self, r, es, p, q):
        """From the owner's page to the repo: its link if shown, else the Repositories tab and its filter box."""
        direct = next((e for e in es if path_href(e).lower() == self.home().lower()), None)
        if direct:
            return click(direct)
        name = self.repo.split("/")[1]
        listing = "/orgs/" in p or "tab=repositories" in q
        if not listing:
            e = next((e for e in es if "repositories" in e["href"].lower() and e["text"].startswith("Repositories")), None)
            return click(e) if e else self.off_path(r, es)
        f = r.page.evaluate(FOCUS_JS)
        if f and f[0] == "INPUT" and ("repositor" in f[2].lower()):
            if f[3].strip().lower() != name.lower():
                if f[3].strip() and not self.selected:
                    self.selected = True
                    return KEY("ctrl+a")
                return TYPE(name)
            if self.entered:
                return scroll()
            self.entered = True
            return KEY("Enter")
        e = next((e for e in es if e["tag"] == "input" and "repositor" in e["label"].lower()), None)
        return click(e) if e else scroll("up")

    def at_home(self, p):
        return p.lower() == self.home().lower()

    def tab(self, es, name):
        return next((e for e in es if path_href(e) == f"{self.home()}/{name}" and e["box"][1] < 200), None)

    # ---- tasks
    def k_release(self, r, es, p, q):
        if self.at_home(p) or p == f"{self.home()}/releases":
            e = next((e for e in es if "/releases/tag/" in e["href"] and (not self.at_home(p) or e["box"][0] > 850)), None)
            if e:
                name = re.split(r"\s+(?:on\s+)?(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\b", e["text"])[0]
                name = re.sub(r"\s*\b(Latest|Pre-release)\b\s*", " ", name).strip().replace('"', "'")
                return answer(f"The latest release is {name}.")
            return scroll()
        return self.off_path(r, es)

    def k_count(self, r, es, p, q, which, noun):
        if self.at_home(p):
            n = r.page.evaluate(COUNTER_JS, [f"{self.home()}/{which}", None])
            if n is None:
                raise Stuck("no counter")
            return answer(f"{self.repo} has {n} open {noun}.")
        if p.startswith(self.home() + "/"):
            return BACK
        if self.owner_pages(p, q):
            return self.via_owner(r, es, p, q)
        return self.via_search(r, es, p, q)

    def k_prcount(self, r, es, p, q):
        return self.k_count(r, es, p, q, "pulls", "pull requests")

    def k_issuecount(self, r, es, p, q):
        return self.k_count(r, es, p, q, "issues", "issues")

    def k_findrepo(self, r, es, p, q):
        if self.at_home(p):
            return "done"
        if self.owner_pages(p, q):
            return self.via_owner(r, es, p, q)
        return self.via_search(r, es, p, q)

    def k_file(self, r, es, p, q):
        d, f = self.t.split("/")
        if re.search(rf"^{re.escape(self.home())}/blob/[^/]+/{re.escape(d)}/{re.escape(f)}$", p):
            return "done"
        if self.at_home(p):
            e = next((e for e in es if re.search(rf"^{re.escape(self.home())}/tree/[^/]+/{re.escape(d)}$", path_href(e))), None)
            return click(e) if e else scroll()
        if re.search(rf"^{re.escape(self.home())}/tree/[^/]+/{re.escape(d)}$", p):
            e = next((e for e in es if re.search(rf"/blob/[^/]+/{re.escape(d)}/{re.escape(f)}$", path_href(e))), None)
            return click(e) if e else scroll()
        return self.off_path(r, es)

    def k_closed(self, r, es, p, q):
        return self.closed_list(r, es, p, q, "issues", "issues")

    def k_closedpr(self, r, es, p, q):
        return self.closed_list(r, es, p, q, "pulls", "pull")

    def k_search(self, r, es, p, q):
        return self.search_list(r, es, p, q, "issues", "issues", "issues-index-filter-input", "search issues")

    def k_prsearch(self, r, es, p, q):
        return self.search_list(r, es, p, q, "pulls", "pull", "repo-pulls-dashboard-filter-input", "search pull requests")

    def sidebar_answer(self, r, es, p, find_fn, say, where):
        """Read a fact off the repo home (top bar or sidebar), scrolling towards it until it is on screen
        (up if a stray click jumped the page past it). where: JS test for the element that shows the fact."""
        if self.at_home(p):
            v = find_fn(es)
            if v:
                return answer(say(v))
            top = r.page.evaluate("""(f) => { const t = new Function('a', 'return ' + f);
                const a = [...document.querySelectorAll('a')].find(a => t(a) && a.getBoundingClientRect().height > 0);
                return a ? a.getBoundingClientRect().top : null; }""", where)
            if top is None:
                raise Stuck("fact not on page")
            return scroll("up" if top < 0 else "down")
        return BACK

    def k_forks(self, r, es, p, q):
        def f(es):
            for e in es:
                m = re.match(r"^Fork\s*([\d.,]+k?)\b", e["text"]) or (re.match(r"^([\d.,]+k?) forks?$", e["text"])
                                                                      if path_href(e) == f"{self.home()}/forks" else None)
                if m:
                    return m.group(1)
        return self.sidebar_answer(r, es, p, f, lambda v: f"{self.repo} has {v} forks.",
                                   f"a.getAttribute('href') === '{self.home()}/forks'")

    def k_branches(self, r, es, p, q):
        def f(es):
            e = next((e for e in es if path_href(e) == f"{self.home()}/branches" and re.match(r"^[\d,]+ Branch", e["text"])), None)
            return e["text"].split()[0] if e else None
        return self.sidebar_answer(r, es, p, f, lambda v: f"{self.repo} has {v} branches.",
                                   f"a.getAttribute('href') === '{self.home()}/branches'")

    def k_license(self, r, es, p, q):
        def f(es):
            e = next((e for e in es if (e["href"].endswith("-ov-file") or e["href"] == "#") and re.search(r"\S license$", e["text"], re.I)), None)
            return re.sub(r" license$", "", e["text"], flags=re.I).replace('"', "'") if e else None
        return self.sidebar_answer(r, es, p, f, lambda v: f"{self.repo} uses the {v} license.",
                                   "/\\S license$/i.test(a.textContent.trim()) && /(-ov-file|^#)$/.test(a.getAttribute('href') || '')")

    def k_language(self, r, es, p, q):
        def f(es):
            e = next((e for e in es if path_href(e) == f"{self.home()}/search" and "l=" in e["href"]
                      and re.search(r"[\d.]+%$", e["text"])), None)
            return re.sub(r"\s*[\d.]+%$", "", e["text"]) if e else None
        return self.sidebar_answer(r, es, p, f, lambda v: f"The main language of {self.repo} is {v}.",
                                   f"(a.getAttribute('href') || '').startsWith('{self.home()}/search?l=')")

    def to_target(self, r, es):
        """Click the known target item (path self.t). If it is in the page but not clickable it is covered (a menu
        left open): Escape once; if it is off screen, scroll towards it."""
        e = next((e for e in es if path_href(e) == self.t), None)
        if e:
            return click(e)
        top = r.page.evaluate("""(t) => { const a = [...document.querySelectorAll('a[href]')].find(a => {
                try { return new URL(a.href).pathname.replace(/\\/$/, '') === t && a.getBoundingClientRect().height > 0; }
                catch (x) { return false; } });
            return a ? a.getBoundingClientRect().top : null; }""", self.t)
        if top is None:
            return scroll()
        if 0 <= top < H - 40:
            if not self.escaped:
                self.escaped = True
                return KEY("Escape")
            return scroll("up" if top < H / 2 else "down")
        return scroll("up" if top < 0 else "down")

    def first_item(self, es, kind):
        bar = next((e for e in es if "state%3Aclosed" in e["href"] and e["text"].startswith("Closed")), None)
        ymin = bar["box"][3] if bar else 330
        return next((e for e in es if re.search(rf"^{re.escape(self.home())}/{kind}/\d+$", path_href(e))
                     and e["box"][1] > ymin and len(e["text"]) > 2), None)

    def item_page(self, p, kind):
        """On an item page: done if it is the wanted one, otherwise go back to the list."""
        if re.search(rf"^{re.escape(self.home())}/{kind}/[0-9a-f]+$", p):
            return "done" if p == self.t else BACK
        return None

    def closed_list(self, r, es, p, q, lst, item):
        if (a := self.item_page(p, item)):
            return a
        if self.at_home(p):
            e = self.tab(es, lst)
            return click(e) if e else self.off_path(r, es)
        if p == f"{self.home()}/{lst}":
            if "state:closed" in q or "is:closed" in q:
                return self.to_target(r, es)
            e = next((e for e in es if "state%3Aclosed" in e["href"] and e["text"].startswith("Closed")), None)
            return click(e) if e else self.off_path(r, es)
        return self.off_path(r, es)

    def search_list(self, r, es, p, q, lst, item, input_id, input_label):
        w = self.t
        if re.search(rf"^{re.escape(self.home())}/{item}/\d+$", p):
            return "done" if w.lower() in r.page.evaluate("() => (document.querySelector('bdi, h1') || {}).textContent || ''").lower() else BACK
        if self.at_home(p):
            e = self.tab(es, lst)
            return click(e) if e else self.off_path(r, es)
        if p == f"{self.home()}/{lst}":
            if w.lower() in q.lower():
                e = next((e for e in es if re.search(rf"/{item}/\d+$", path_href(e)) and w.lower() in e["text"].lower()), None)
                if e:
                    return click(e)
                if self.scrolls >= 2:
                    raise Stuck("no matching result")
                return scroll()
            f = r.page.evaluate(FOCUS_JS)
            if f and f[1] == input_id:
                return TYPE(" " + w) if w.lower() not in f[3].lower() else KEY("Enter")
            e = next((e for e in es if e["tag"] == "input" and input_label in e["label"].lower()), None)
            return click(e, right=True) if e else self.off_path(r, es)
        return self.off_path(r, es)

    def k_commit(self, r, es, p, q):
        if (a := self.item_page(p, "commit")):
            return a
        if self.at_home(p):
            e = next((e for e in es if re.search(rf"^{re.escape(self.home())}/commits/", path_href(e)) and "Commits" in e["text"]), None)
            return click(e) if e else self.off_path(r, es)
        if p.startswith(f"{self.home()}/commits"):
            return self.to_target(r, es)
        return self.off_path(r, es)

    def k_open(self, r, es, p, q):
        """Open a repo page (releases, issues, PRs, branches, commits) from the repo home's tab / sidebar link."""
        rx, home = OPEN[self.kind], self.home().lower()
        rel = lambda x: x.lower()[len(home):] if x.lower().startswith(home) else None  # noqa: E731
        if rel(p) is not None and re.fullmatch(rx, rel(p)):
            return "done"
        if self.at_home(p):
            e = next((e for e in es if rel(path_href(e)) is not None and re.fullmatch(rx, rel(path_href(e)))
                      and e["box"][3] < H - 8), None)
            if e:
                return click(e)
            top = r.page.evaluate(TOP_JS, [home, rx])
            if top is None:
                raise Stuck("link not on page")
            if 0 <= top < H - 40:
                if not self.escaped:
                    self.escaped = True
                    return KEY("Escape")
                return scroll("up" if top < H / 2 else "down")
            return scroll("up" if top < 0 else "down")
        return self.off_path(r, es)

    def k_newestpr(self, r, es, p, q):
        if (a := self.item_page(p, "pull")):
            return a
        if self.at_home(p):
            e = self.tab(es, "pulls")
            return click(e) if e else self.off_path(r, es)
        if p == f"{self.home()}/pulls":
            return self.to_target(r, es)
        return self.off_path(r, es)


def mistake(r, rng, target):
    """A plausible wrong action: click some other visible element, a scroll, or back() (a no-op on the first page)."""
    u = rng.random()
    if u < 0.15:
        return "back()", ("back", None)
    if u < 0.35:
        d = rng.choice(["down", "down", "up"])
        x, y = rng.randint(200, 800), rng.randint(300, 800)
        return f'scroll({x}, {y}, "{d}", 3)', ("scroll", (x, y, d, 3))
    es = [e for e in r.page.evaluate(ELEMENTS_JS) if e["tag"] in ("a", "button", "summary")
          and not (target and e["box"] == target["box"]) and "sign" not in (e["text"] + e["label"]).lower()]
    if not es:
        return None
    s, a, _ = click(rng.choice(es))
    return s, a


def drop(files, why):
    for f in files:
        try:
            os.remove(f)
        except OSError:
            pass
    return 0, why


def episode(r, task, rng, mistake_p, max_steps=14):
    """Run one expert episode, emitting a row per expert step. Returns (#rows, outcome)."""
    r.fresh(task["start"], scheme=task.get("scheme")); PAGE_REF["page"] = r.page
    ex = Expert(task["kind"], task["repo"], task.get("t"))
    goal = task["goal"]
    hist, clip, rows, files = [], None, [], []
    inject = rng.randrange(0, 5) if rng.random() < mistake_p else -1
    injected = False
    for step in range(max_steps):
        try:
            a = ex.next(r)
        except Stuck as e:
            return drop(files, f"stuck: {e}")
        if a == "done":  # stage F: the goal page is on screen -> train the model to say so and stop
            shot = r.shot(); files.append(shot)
            media = ([video(clip, frames=24, pixels=24 * 100352)] if clip else []) + [img(shot)]
            rows.append(dict(media=media, prompt=prompt(goal, hist), target="done()", kind="traj_" + task["kind"],
                             need="none", repo=task["repo"], step=step, recovering=injected, src="gh-traj",
                             scheme=task.get("scheme")))
            break
        if a is None:
            return drop(files, "no action")
        act, parsed, target = a
        if step == inject and not injected and parsed[0] != "answer":
            m = mistake(r, rng, target)
            if m:
                injected = True
                if m[1][0] == "click":  # a wrong click is undone with back(); after a stray back() just carry on
                    ex.mistake_from = url(r)
                clip, _, _ = execute(r, *m[1])
                files.append(clip)
                hist.append(m[0])
                continue
        shot = r.shot(); files.append(shot)
        media = ([video(clip, frames=24, pixels=24 * 100352)] if clip else []) + [img(shot)]
        rows.append(dict(media=media, prompt=prompt(goal, hist), target=act, kind="traj_" + task["kind"], need="none",
                         repo=task["repo"], step=step, recovering=injected, src="gh-traj",
                         scheme=task.get("scheme")))
        if parsed[0] == "answer":
            break
        if len(hist) >= 2 and hist[-1] == hist[-2] == act:
            return drop(files, f"expert repeating {act} at {url(r)[19:90]}")
        clip, _, _ = execute(r, *parsed); files.append(clip)
        hist.append(act)
    else:
        return drop(files, f"out of steps at {url(r)[19:90]}: " + " ; ".join(h[:28] for h in hist[-8:]))
    for row in rows:
        r.emit(**row)
    return len(rows), ("ok+recovered" if injected else "ok")


def hpath(h):
    if not h:
        return None
    return (urllib.parse.urlparse(h).path if h.startswith("http") else h.split("?")[0]).rstrip("/")


def first_link(pg, page_url, pat):
    """Path of the first list link matching pat (the same one the expert will click: first in DOM order)."""
    pg.goto(page_url, wait_until="domcontentloaded"); nap(2)
    hs = pg.evaluate("""() => [...document.querySelectorAll('a[href]')].filter(a => (a.innerText || '').trim().length > 8)
        .map(a => a.getAttribute('href'))""")
    return next((p for p in map(hpath, hs) if p and re.search(pat, p)), None)


ALL_KINDS = ["release", "prcount", "issuecount", "file", "closed", "findrepo", "search", "commit", "newestpr",
             "forks", "branches", "license", "language", "closedpr", "prsearch"] + list(OPEN)


def make_tasks(scout, repo, rng, kinds=None, others=()):
    owner = repo.split("/")[0]
    g = lambda k, **kw: rng.choice(GOALS[k]).format(r=repo, **kw)  # noqa: E731
    tasks = []
    for k in kinds or ALL_KINDS:
        try:
            t = None
            if k == "release":
                if not gt_release(scout, repo):
                    continue
            elif k == "file":
                if not (t := gt_file(scout, repo, rng)):
                    continue
            elif k == "closed":
                if not (t := hpath(gt_closed(scout, repo))):
                    continue
            elif k == "newestpr":
                scout.goto(f"https://github.com/{repo}/pulls", wait_until="domcontentloaded"); nap(2)
                if not (t := hpath(scout.evaluate(FIRST_ITEM_JS, [repo, "pull"]))):
                    continue
            elif k == "commit":
                if not (t := first_link(scout, f"https://github.com/{repo}/commits", rf"^/{re.escape(repo)}/commit/[0-9a-f]{{7,40}}$")):
                    continue
            elif k == "search":
                if not (t := gt_word(scout, repo, rng)):
                    continue
            elif k == "closedpr":
                if not (t := hpath(gt_closedpr(scout, repo))):
                    continue
            elif k == "prsearch":
                if not (t := gt_prword(scout, repo, rng)):
                    continue
            u = rng.random()
            if k == "findrepo":
                start = "https://github.com/" if u < 0.4 else f"https://github.com/{owner}"
            elif k in ("prcount", "issuecount"):
                start = f"https://github.com/{owner}" if u < 0.7 else "https://github.com/"
            elif u < 0.55:
                start = f"https://github.com/{repo}"
            elif u < 0.7:
                start = "https://github.com/"
            elif u < 0.9 or not others:
                start = f"https://github.com/{owner}"
            else:
                start = f"https://github.com/{rng.choice([o for o in others if o != repo])}"
            scheme = "dark" if rng.random() < 0.5 else "light"
            tasks.append(dict(kind=k, repo=repo, t=t, start=start, goal=g(k, t=t), scheme=scheme))
        except Exception as e:
            print(f"  task {k} failed: {str(e)[:80]}", flush=True)
    return tasks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("repos", nargs="+")
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--mistake", type=float, default=0.45)
    ap.add_argument("--others", default="", help="file of repos used as unrelated start pages")
    ap.add_argument("--kinds", default="", help="comma list (default: the full mix)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path="/usr/bin/google-chrome", headless=True, args=["--no-first-run", "--disable-gpu"])
        ctx = browser.new_context(viewport={"width": W, "height": H}, device_scale_factor=1, locale="en-US")
        page = ctx.new_page(); page.set_default_timeout(20000); page_capture.PAGE = page; PAGE_REF["page"] = page
        scout = ctx.new_page(); scout.set_default_timeout(20000)
        r = Rec(page, a.out, 0)
        ep = os.path.join(a.out, "episodes.jsonl")
        done = set()
        if os.path.exists(ep):  # resume: skip tasks that already produced rows
            for l in open(ep):
                d = json.loads(l)
                if d["rows"] > 0:
                    done.add((d["repo"], d["kind"], d.get("t")))
        log = open(ep, "a")
        for i, repo in enumerate(a.repos):
            rng = random.Random(f"traj-{a.seed}-{repo}")
            got = {}
            others = [l.strip() for l in open(a.others)] if a.others else ()
            for task in make_tasks(scout, repo, rng, a.kinds.split(",") if a.kinds else None, others):
                if (repo, task["kind"], task.get("t")) in done:
                    continue
                try:
                    n, why = episode(r, task, rng, a.mistake)
                except Exception as e:
                    n, why = 0, f"error {str(e)[:60]}"
                got[task["kind"]] = f"{n}:{why}" if n == 0 else n
                log.write(json.dumps(dict(task, rows=n, why=why)) + "\n"); log.flush()
            print(f"[{i+1}/{len(a.repos)}] {repo} {got}", flush=True)
        browser.close()


if __name__ == "__main__":
    main()
