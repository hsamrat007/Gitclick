"""Stage G extra data: "open the Nth one" tasks (the Nth commit / issue / pull request / release in a list).

Stage F never asked the model to count down a list, so it clicks the first item. Same recorder and expert as
record_tasks.py (imported and extended): the scout reads the list in DOM order, the task names an ordinal, the expert
goes to the list (if the task does not start there), clicks that item (scrolling if it is below the fold) and says
done() on its page. Half the tasks start on the list page itself with a goal that does not name the repo ("open the
third commit"), like a user who is already looking at the list.

usage: record_nth.py OUT_DIR owner/repo ... [--seed N] [--per-kind 3]
"""
import re
import sys

import os as _os
import sys as _sys

_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))  # the repository root, so this file also runs as a script
from gitclick.datagen import record_tasks as F
from gitclick.datagen.record_tasks import BACK, H, click, nap, scroll

ORD = {1: ["first", "1st"], 2: ["second", "2nd"], 3: ["third", "3rd"], 4: ["fourth", "4th"], 5: ["fifth", "5th"],
       6: ["sixth", "6th"], 7: ["seventh", "7th"], 8: ["eighth", "8th"]}
N_WEIGHT = {1: 1, 2: 3, 3: 3, 4: 2, 5: 2, 6: 1, 7: 1, 8: 1}
# kind: (item-page path regex after the repo home, list path, nouns)
NTH = {"nthcommit": (r"/commit/[0-9a-f]{7,40}", "/commits", ["commit"]),
       "nthissue": (r"/issues/\d+", "/issues", ["issue"]),
       "nthpr": (r"/pull/\d+", "/pulls", ["pull request", "PR"]),
       "nthrelease": (r"/releases/tag/[^/%]+", "/releases", ["release"])}
WITH_REPO = ["Open the {o} {n} of {r}.", "Show me the {o} {n} in {r}.", "Go to the {o} {n} of {r}.",
             "Can you open the {o} {n} in {r}?", "In {r}, open the {o} {n} in the list."]
NO_REPO = ["Open the {o} {n}.", "Can you open the {o} {n}?", "Click on the {o} {n}.", "Show me the {o} {n}.",
           "Open the {o} {n} from the top."]
ON_LIST = NO_REPO + ["Open the {o} one.", "Click the {o} one in the list.", "Go to the {o} one."]

LIST_JS = r"""([repo, rx, minText, belowBar]) => {
  const re = new RegExp('^/' + repo.replace(/[.*+?^${}()|[\]\\]/g, '\\$&') + rx + '$');
  const bar = [...document.querySelectorAll('a[href*="state%3Aclosed"]')].find(a => /^Closed/.test((a.innerText || '').trim()));
  const y = belowBar && bar ? bar.getBoundingClientRect().bottom + window.scrollY : 0;  // skip pinned items above the list
  const out = [];
  for (const a of document.querySelectorAll('a[href]')) {
    let p; try { p = new URL(a.href).pathname.replace(/\/$/, ''); } catch (e) { continue; }
    const b = a.getBoundingClientRect();
    if (re.test(p) && (a.innerText || '').trim().length > minText && b.height > 0 && b.top + window.scrollY > y
        && !out.includes(p)) out.push(p);
  }
  return out;
}"""


def list_items(pg, repo, kind):
    """Paths of the list's items in the order shown (what "the third one" means)."""
    rx, lst, _ = NTH[kind]
    pg.goto(f"https://github.com/{repo}{lst}", wait_until="domcontentloaded"); nap(2.5)
    return pg.evaluate(LIST_JS, [repo, rx, 8 if kind == "nthcommit" else 2, kind in ("nthissue", "nthpr")])


def k_nth(self, r, es, p, q):
    rx, lst, _ = NTH[self.kind]
    home = self.home()
    if re.fullmatch(re.escape(home) + rx, p, re.I):
        return "done" if p == self.t else BACK  # the wrong item: back to the list
    on_list = p.startswith(home + "/commits") if self.kind == "nthcommit" else p == home + lst
    if on_list:
        return self.to_target(r, es)
    if self.at_home(p):
        if self.kind == "nthcommit":
            e = next((e for e in es if re.search(rf"^{re.escape(home)}/commits/", F.path_href(e)) and "Commits" in e["text"]), None)
        elif self.kind == "nthrelease":
            e = next((e for e in es if F.path_href(e).lower() == (home + lst).lower() and e["box"][3] < H - 8), None)
            if not e:
                top = r.page.evaluate(F.TOP_JS, [home.lower(), lst])
                if top is None:
                    raise F.Stuck("releases link not on page")
                if 0 <= top < H - 40:
                    if not self.escaped:
                        self.escaped = True
                        return F.KEY("Escape")
                    return scroll("up" if top < H / 2 else "down")
                return scroll("up" if top < 0 else "down")
        else:
            e = self.tab(es, lst[1:])
        return click(e) if e else self.off_path(r, es)
    return self.off_path(r, es)


for _k in NTH:
    setattr(F.Expert, "k_" + _k, k_nth)
F.REPO_KINDS = tuple(F.REPO_KINDS) + tuple(NTH)
PER_KIND = 3


def make_tasks(scout, repo, rng, kinds=None, others=()):
    owner = repo.split("/")[0]
    tasks = []
    for k in kinds or list(NTH):
        try:
            items = list_items(scout, repo, k)
            if len(items) < 2:
                continue
            ns = [n for n in N_WEIGHT if n <= len(items)]
            picked = []
            for _ in range(PER_KIND):
                n = rng.choices(ns, [N_WEIGHT[n] for n in ns])[0]
                if n in picked and len(ns) > len(picked):
                    n = rng.choice([x for x in ns if x not in picked])
                picked.append(n)
            for n in dict.fromkeys(picked):
                u, lst = rng.random(), NTH[k][1]
                if u < 0.5:
                    start, pool = f"https://github.com/{repo}{lst}", (ON_LIST if rng.random() < 0.75 else WITH_REPO)
                elif u < 0.85:
                    start, pool = f"https://github.com/{repo}", (NO_REPO if rng.random() < 0.4 else WITH_REPO)
                else:
                    start, pool = f"https://github.com/{owner}", WITH_REPO
                goal = rng.choice(pool).format(o=rng.choice(ORD[n]), n=rng.choice(NTH[k][2]), r=repo)
                tasks.append(dict(kind=k, repo=repo, t=items[n - 1], n=n, start=start, goal=goal,
                                  scheme="dark" if rng.random() < 0.5 else "light"))
        except Exception as e:
            print(f"  task {k} failed: {str(e)[:80]}", flush=True)
    return tasks


F.make_tasks = make_tasks

if __name__ == "__main__":
    if "--per-kind" in sys.argv:
        i = sys.argv.index("--per-kind"); PER_KIND = int(sys.argv[i + 1]); del sys.argv[i:i + 2]
    F.main()
