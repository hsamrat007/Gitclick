"""Closed-loop long-horizon test on live github.com (logged out, held-out repos).

The model gets only a goal. Each step it sees [clip of its previous action, current screenshot] + the goal (the same
format as the multi-step training rows), outputs one action, and the browser executes it. The episode ends on
answer(...), after MAX_STEPS, or when the same action repeats 3 times in a row. Success is checked from the final
URL / answer against ground truth scraped from GitHub first.

Tasks (start page -> goal):
  release   repo home   -> "What is the latest release of R?"          answer contains the latest tag
  prcount   owner page  -> "How many open pull requests does R have?"  answer contains the PR counter
  file      repo home   -> "Open the file F/G in R."                    final URL is .../blob/.../F/G
  closed    repo home   -> "Open the newest closed issue in R."          final URL is that issue
  findrepo  github.com  -> "Go to the R repository."                     final URL is github.com/R
  search    repo home   -> "Search R's issues for 'W' and open one."    final page is an issue with W in the title

Stage F options: --need-done (navigation goals no longer end when the page is reached: the model must say done()
on the right page; "reached" is logged as well, so the old metric is still available), --dark (prefers-color-scheme
dark), --voice-set eval|eval_in and --mic for spoken goals, and the "open" task set (open the X page of R).

usage: github_agent.py MODEL OUT_DIR REPO [REPO ...] [--tasks a,b] [--max-steps 15]
"""
import argparse
import json
import os
import random
import re
import sys
import time

import torch
from playwright.sync_api import sync_playwright
from transformers import AutoModelForImageTextToText, AutoProcessor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # the repository root, so this file also runs as a script
from gitclick import page_capture  # noqa: E402
from gitclick.page_capture import COUNTER_JS, H, W, Rec, img, nap, video  # noqa: E402
from gitclick.train import build  # noqa: E402
from gitclick.agent_io import FIRST_ITEM_JS, execute, parse, prompt  # noqa: E402

class Model:
    def __init__(self, path):
        self.proc = AutoProcessor.from_pretrained(path, trust_remote_code=True)
        self.m = AutoModelForImageTextToText.from_pretrained(path, trust_remote_code=True, dtype=torch.bfloat16,
                                                             device_map="cuda").eval()

    def act(self, media, goal, audio=None):
        ex = {"media": media, "prompt": goal, "target": "click(0, 0)"}
        if audio:
            ex["audio"] = audio
        f, pl = build(self.proc, ex)
        inp = {k: (x[:, :pl] if k in ("input_ids", "attention_mask") else x) for k, x in f.items()}
        inp = {k: (x.to("cuda", dtype=torch.bfloat16) if x.is_floating_point() else x.to("cuda")) for k, x in inp.items()}
        with torch.inference_mode():
            o = self.m.generate(**inp, max_new_tokens=48, do_sample=False)
        return self.proc.tokenizer.decode(o[0, pl:], skip_special_tokens=True).strip()


# ---------------------------------------------------------------- ground truth (scraped with a second tab)

def gt_release(pg, repo):
    pg.goto(f"https://github.com/{repo}/releases/latest", wait_until="domcontentloaded"); nap(1)
    m = re.search(r"/releases/tag/([^/?#]+)", pg.url)
    return m.group(1) if m else None


def gt_prcount(pg, repo):
    pg.goto(f"https://github.com/{repo}", wait_until="domcontentloaded"); nap(1.5)
    return pg.evaluate(COUNTER_JS, [f"/{repo}/pulls", None])


def gt_file(pg, repo, rng):
    pg.goto(f"https://github.com/{repo}", wait_until="domcontentloaded"); nap(1.5)
    dirs = pg.evaluate(f"""() => [...new Set([...document.querySelectorAll('a[href^="/{repo}/tree/"]')]
        .map(a => a.getAttribute('href')).filter(h => h.split('/').length === 6 && !h.includes('?')))]""")
    rng.shuffle(dirs)
    for d in dirs[:4]:
        pg.goto("https://github.com" + d, wait_until="domcontentloaded"); nap(1.5)
        files = pg.evaluate(f"""() => [...new Set([...document.querySelectorAll('a[href^="/{repo}/blob/"]')]
            .map(a => a.getAttribute('href')).filter(h => h.split('/').length === 7))]""")
        if files:
            parts = rng.choice(files).split("/")
            return f"{parts[5]}/{parts[6]}"
    return None


def gt_closed(pg, repo):
    pg.goto(f"https://github.com/{repo}/issues?q=is%3Aissue%20state%3Aclosed", wait_until="domcontentloaded"); nap(2)
    return pg.evaluate(FIRST_ITEM_JS, [repo, "issues"])


def gt_word(pg, repo, rng):
    pg.goto(f"https://github.com/{repo}/issues", wait_until="domcontentloaded"); nap(2)
    titles = pg.evaluate(f"""() => [...document.querySelectorAll('a[href*="/{repo}/issues/"]')]
        .map(a => a.textContent.trim()).filter(t => t.length > 12)""")
    words = [w for t in titles for w in re.findall(r"[A-Za-z]{6,}", t)]
    common = {"should", "support", "github", "please", "update", "feature", "request", "issues", "version"}
    words = [w for w in words if w.lower() not in common]
    return rng.choice(words) if words else None


def sidebar(pg, repo):
    """Repo-home facts for the unseen-kind test: forks, branches, license, main language."""
    pg.goto(f"https://github.com/{repo}", wait_until="domcontentloaded"); nap(1.5)
    return pg.evaluate("""(repo) => {
      const a = h => [...document.querySelectorAll('a')].filter(x => (x.getAttribute('href')||'').split('?')[0] === h)
          .map(x => x.textContent.trim().replace(/\\s+/g, ' ')).filter(Boolean);
      const lic = [...document.querySelectorAll('a[href$="-ov-file"]')].map(x => x.textContent.trim()).find(t => / license$/i.test(t));
      const lang = [...document.querySelectorAll('h2')].find(h => h.textContent.trim() === 'Languages');
      const lm = lang ? lang.parentElement.innerText.replace(/\\s+/g, ' ').match(/^Languages\\s+(.+?)\\s+[\\d.]+%/) : null;
      const f = a(`/${repo}/forks`).map(t => t.match(/^([\\d.,]+k?) forks?$/i)).find(Boolean);
      const b = a(`/${repo}/branches`).map(t => t.match(/^([\\d,]+) Branch/i)).find(Boolean);
      const tg = a(`/${repo}/tags`).map(t => t.match(/^([\\d,]+) ?tags?$/i)).find(Boolean);
      return {tags: tg ? tg[1] : null, forks: f ? f[1] : null, branches: b ? b[1] : null, license: lic ? lic.replace(/ license$/i, '') : null,
              language: lm ? lm[1] : null};
    }""", repo)


def gt_closedpr(pg, repo):
    pg.goto(f"https://github.com/{repo}/pulls?q=is%3Apr+is%3Aclosed", wait_until="domcontentloaded"); nap(2)
    return pg.evaluate(FIRST_ITEM_JS, [repo, "pull"])


def gt_prword(pg, repo, rng):
    pg.goto(f"https://github.com/{repo}/pulls", wait_until="domcontentloaded"); nap(2)
    titles = pg.evaluate(f"""() => [...document.querySelectorAll('a[href*="/{repo}/pull/"]')]
        .map(a => a.textContent.trim()).filter(t => t.length > 12)""")
    words = [w for t in titles for w in re.findall(r"[A-Za-z]{6,}", t)]
    common = {"should", "support", "github", "please", "update", "feature", "request", "issues", "version", "bump", "dependabot"}
    words = [w for w in words if w.lower() not in common]
    return rng.choice(words) if words else None


# kinds never trained on: composed = trained skill from a new start page, novel = new target or new question
UNSEEN = "release_gh,file_gh,closed_owner,forks,branches,license,language,closedpr,prsearch"
# never trained even in stage E (stage E trains the kinds above): the generalisation test after stage E
UNSEEN2 = "tags,openrelease,newestissue,openlicense,actions,contributors"
# stage F trains these (navigate, then done())
OPENK = {"openreleases": "/releases", "openissues": "/issues", "openpulls": "/pulls", "openbranches": "/branches",
         "opencommits": "/commits(/[^/]+)?"}
OPEN_GOALS = {"openreleases": "Open the releases page of {r}.", "openissues": "Open the issues of {r}.",
              "openpulls": "Open the pull requests of {r}.", "openbranches": "Open the branches page of {r}.",
              "opencommits": "Open the commit history of {r}."}
NTHK = ("nthcommit", "nthissue", "nthpr", "nthrelease")  # "open the Nth one" (stage G)
ANSWER_KINDS = ("release", "prcount", "release_gh", "forks", "branches", "license", "language", "tags")


def gt_license_file(pg, repo):
    pg.goto(f"https://github.com/{repo}", wait_until="domcontentloaded"); nap(1.5)
    hs = pg.evaluate(f"""() => [...document.querySelectorAll('a[href^="/{repo}/blob/"]')].map(a => a.getAttribute('href'))""")
    return next((h for h in hs if re.search(r"/blob/[^/]+/(LICEN[SC]E|COPYING)[^/]*$", h, re.I)), None)


def gt_commit(pg, repo):
    pg.goto(f"https://github.com/{repo}/commits", wait_until="domcontentloaded"); nap(2)
    hs = pg.evaluate("""() => [...document.querySelectorAll('a[href]')].filter(a => (a.innerText || '').trim().length > 8)
        .map(a => a.getAttribute('href'))""")
    rx = re.compile(rf"^(https://github.com)?/{re.escape(repo)}/commit/[0-9a-f]{{7,40}}$")
    return next((h.replace("https://github.com", "") for h in hs if rx.search(h)), None)


def make_tasks(pg, repo, rng, kinds):
    owner = repo.split("/")[0]; tasks = []; sb = None
    for k in kinds:
        try:
            if k == "release" and (t := gt_release(pg, repo)):
                tasks.append(dict(kind=k, start=f"https://github.com/{repo}", goal=f"What is the latest release of {repo}?", gt=t))
            elif k == "prcount" and (t := gt_prcount(pg, repo)):
                tasks.append(dict(kind=k, start=f"https://github.com/{owner}", goal=f"How many open pull requests does {repo} have?", gt=t))
            elif k == "file" and (t := gt_file(pg, repo, rng)):
                tasks.append(dict(kind=k, start=f"https://github.com/{repo}", goal=f"Open the file {t} in {repo}.", gt=t))
            elif k == "closed" and (t := gt_closed(pg, repo)):
                tasks.append(dict(kind=k, start=f"https://github.com/{repo}", goal=f"Open the newest closed issue in {repo}.", gt=t))
            elif k == "findrepo":
                tasks.append(dict(kind=k, start="https://github.com/", goal=f"Go to the {repo} repository.", gt=repo))
            elif k == "search" and (t := gt_word(pg, repo, rng)):
                tasks.append(dict(kind=k, start=f"https://github.com/{repo}", goal=f"Search {repo}'s issues for \"{t}\" and open one of the results.", gt=t))
            elif k == "release_gh" and (t := gt_release(pg, repo)):
                tasks.append(dict(kind=k, start="https://github.com/", goal=f"What is the latest release of {repo}?", gt=t))
            elif k == "file_gh" and (t := gt_file(pg, repo, rng)):
                tasks.append(dict(kind=k, start="https://github.com/", goal=f"Open the file {t} in {repo}.", gt=t))
            elif k == "closed_owner" and (t := gt_closed(pg, repo)):
                tasks.append(dict(kind=k, start=f"https://github.com/{owner}", goal=f"Open the newest closed issue in {repo}.", gt=t))
            elif k == "openrelease" and (t := gt_release(pg, repo)):
                tasks.append(dict(kind=k, start=f"https://github.com/{repo}", goal=f"Open the page of the latest release of {repo}.", gt=t))
            elif k == "newestissue":
                pg.goto(f"https://github.com/{repo}/issues", wait_until="domcontentloaded"); nap(2)
                if (t := pg.evaluate(FIRST_ITEM_JS, [repo, "issues"])):
                    tasks.append(dict(kind=k, start=f"https://github.com/{repo}", goal=f"Open the newest open issue in {repo}.", gt=t))
            elif k == "issuesearch_owner" and (t := gt_word(pg, repo, rng)):
                tasks.append(dict(kind=k, start=f"https://github.com/{owner}", goal=f"Search {repo}'s issues for \"{t}\" and open one of the results.", gt=t))
            elif k == "commit_gh" and (t := gt_commit(pg, repo)):
                tasks.append(dict(kind=k, start="https://github.com/", goal=f"Open the latest commit in {repo}.", gt=t))
            elif k == "openlicense" and (t := gt_license_file(pg, repo)):
                tasks.append(dict(kind=k, start=f"https://github.com/{repo}", goal=f"Open the license file of {repo}.", gt=t))
            elif k == "actions":
                tasks.append(dict(kind=k, start=f"https://github.com/{repo}", goal=f"Open the Actions tab of {repo}.", gt=f"/{repo}/actions"))
            elif k == "contributors":
                tasks.append(dict(kind=k, start=f"https://github.com/{repo}", goal=f"Open the contributors page of {repo}.",
                                  gt=f"/{repo}/graphs/contributors"))
            elif k == "tags":
                sb = sb or sidebar(pg, repo)
                if sb.get("tags"):
                    tasks.append(dict(kind=k, start=f"https://github.com/{repo}", goal=f"How many tags does {repo} have?", gt=sb["tags"]))
            elif k in ("forks", "branches", "license", "language"):
                sb = sb or sidebar(pg, repo)
                q = {"forks": f"How many forks does {repo} have?", "branches": f"How many branches does {repo} have?",
                     "license": f"What license does {repo} use?", "language": f"What is the main programming language of {repo}?"}[k]
                if sb.get(k):
                    tasks.append(dict(kind=k, start=f"https://github.com/{repo}", goal=q, gt=sb[k]))
            elif k in OPENK:
                tasks.append(dict(kind=k, start=f"https://github.com/{repo}", goal=OPEN_GOALS[k].format(r=repo), gt=repo))
            elif k in NTHK:  # one task from the list page ("open the third commit"), one from the repo home
                from gitclick.datagen import record_nth as G
                items = G.list_items(pg, repo, k)
                noun = G.NTH[k][2][0]
                for where in ("list", "home"):
                    ns = [n for n in range(2, 7) if n <= len(items)]
                    if not ns:
                        continue
                    n = rng.choice(ns)
                    if where == "list":
                        tasks.append(dict(kind=k, start=f"https://github.com/{repo}{G.NTH[k][1]}", n=n,
                                          goal=f"Open the {G.ORD[n][0]} {noun}.", gt=items[n - 1]))
                    else:
                        tasks.append(dict(kind=k, start=f"https://github.com/{repo}", n=n,
                                          goal=f"Open the {G.ORD[n][0]} {noun} of {repo}.", gt=items[n - 1]))
            elif k == "closedpr" and (t := gt_closedpr(pg, repo)):
                tasks.append(dict(kind=k, start=f"https://github.com/{repo}", goal=f"Open the newest closed pull request in {repo}.", gt=t))
            elif k == "prsearch" and (t := gt_prword(pg, repo, rng)):
                tasks.append(dict(kind=k, start=f"https://github.com/{repo}", goal=f"Search {repo}'s pull requests for \"{t}\" and open one of the results.", gt=t))
        except Exception as e:
            print(f"  gt {k} failed: {str(e)[:80]}", flush=True)
    return tasks


def check(task, page, answer):
    k = {"release_gh": "release", "file_gh": "file", "closed_owner": "closed", "closedpr": "closed", "newestissue": "closed",
         "commit_gh": "closed", "actions": "closed", "contributors": "closed", "issuesearch_owner": "search", "tags": "branches",
         **{n: "closed" for n in NTHK}}.get(task["kind"], task["kind"])
    gt, url = task["gt"], page.url.split("?")[0].split("#")[0].rstrip("/")
    if k == "release":  # the release title often differs from the tag (php-8.6.1 vs PHP 8.6.1): compare the version
        if answer is None:
            return False
        v = re.findall(r"\d+(?:\.\d+)+", gt)
        return (v[0] in answer) if v else gt.lstrip("v").lower() in answer.lower()
    if k in ("forks", "branches"):  # the number as GitHub shows it (17.4k, 4)
        return answer is not None and re.search(rf"(?<![\d.]){re.escape(gt.replace(',', ''))}(?![\d])", answer.replace(",", ""), re.I) is not None
    if k in ("license", "language"):
        norm = lambda x: re.sub(r"[^a-z0-9+#]", "", x.lower())
        return answer is not None and norm(gt) in norm(answer)
    if k == "prsearch":
        if not re.search(r"/pull/\d+$", url):
            return False
        title = page.evaluate("() => (document.querySelector('bdi, h1') || {}).textContent || ''")
        return gt.lower() in title.lower()
    if k == "prcount":
        return answer is not None and re.search(rf"(?<![\d.]){re.escape(gt)}(?![\d])", answer.replace(",", "")) is not None
    if k in OPENK:
        home = f"https://github.com/{gt}".lower()
        return url.lower().startswith(home) and re.fullmatch(OPENK[k], url.lower()[len(home):]) is not None
    if k == "openrelease":
        return url.endswith("/releases/tag/" + gt)
    if k == "openlicense":
        return re.sub(r"/blob/[^/]+/", "/blob/X/", url).endswith(re.sub(r"/blob/[^/]+/", "/blob/X/", gt))
    if k == "file":
        return "/blob/" in url and url.endswith("/" + gt)
    if k == "closed":
        return url.endswith(gt)
    if k == "findrepo":
        return url.lower() == f"https://github.com/{gt}".lower()
    if k == "search":
        if not re.search(r"/issues/\d+$", url):
            return False
        title = page.evaluate("() => (document.querySelector('bdi, h1') || {}).textContent || ''")
        return gt.lower() in title.lower()
    return False


def run_episode(model, r, task, max_steps, log, hist_prompt=True, need_done=False, scheme=None):
    """-> (ok, steps, why, history, reached). need_done: a navigation goal only counts if the model says done() on
    the right page; reached = the right page was on screen at some point (the stage D/E metric)."""
    r.fresh(task["start"], scheme=scheme)  # new tab: back() at the start must not reach the previous task's pages
    clip, history, answer, reached, waits = None, [], None, False, 0
    for step in range(max_steps + 8):
        shot = r.shot()
        media = ([video(clip, frames=24, pixels=24 * 100352)] if clip else []) + [img(shot)]
        text = prompt(task["goal"], history) if hist_prompt else task["goal"]
        if task.get("audio"):  # spoken goal: the text prompt keeps only the action history
            text = text.split("\n", 1)[1]
        t0 = time.time(); out = model.act(media, text, task.get("audio")); dt = time.time() - t0
        name, arg = parse(out)
        history.append(out)
        log.write(json.dumps({"step": step, "out": out, "url": r.page.url, "shot": shot, "s": round(dt, 2)}) + "\n")
        if name is None:
            return False, step + 1, "unparsable: " + out[:60], history, reached
        if name == "wait":  # stage G: "the page is not ready"; look again (does not count as an action)
            history.pop(); waits += 1
            if waits > 8:
                return False, step + 1, "kept waiting", history, reached
            nap(0.4)
            continue
        if len(history) > max_steps:
            break
        if name == "answer":
            answer = arg
            ok = check(task, r.page, answer)
            return ok, step + 1, f"answered {arg[:60]!r}", history, reached or ok
        if name == "done":
            ok = task["kind"] not in ANSWER_KINDS and check(task, r.page, None)
            return ok, step + 1, "done on the right page" if ok else f"done too early at {r.page.url[19:80]}", history, reached
        if len(history) >= 3 and history[-1] == history[-2] == history[-3]:
            return (check(task, r.page, None) and not need_done), step + 1, "repeat x3", history, reached
        clip, _, _ = execute(r, name, arg)

        if check(task, r.page, None) and task["kind"] not in ANSWER_KINDS:
            reached = True
            if not need_done:
                return True, step + 1, "reached", history, reached
    why = "reached, never said done" if (need_done and reached) else "out of steps"
    return (check(task, r.page, answer) and not need_done), max_steps, why, history, reached


def say(tasks, wav_dir, seed, voice_set="eval", mic=False):
    """Speak each goal with the TTS env (Kokoro lives there, not in this env); sets task["audio"]."""
    import hashlib, subprocess
    os.makedirs(wav_dir, exist_ok=True)
    for t in tasks:
        t["audio"] = os.path.join(wav_dir, hashlib.md5(f"{seed}|{t['goal']}".encode()).hexdigest()[:16] + ".wav")
    job = os.path.join(wav_dir, f"job-{os.getpid()}.json")
    json.dump([[t["goal"], t["audio"]] for t in tasks], open(job, "w"))
    subprocess.run([os.environ.get("WEMM_TTS_PYTHON", sys.executable), os.path.join(os.path.dirname(os.path.abspath(__file__)), "datagen", "speech_synth.py"), "--say", job, "--seed", str(seed),
                    "--voice-set", voice_set] + (["--mic"] if mic else []), check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model"); ap.add_argument("out"); ap.add_argument("repos", nargs="+")
    ap.add_argument("--tasks", default="release,prcount,file,closed,findrepo,search", help="or 'unseen'")
    ap.add_argument("--max-steps", type=int, default=15); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-history", action="store_true", help="goal-only prompt (the stage C format)")
    ap.add_argument("--spoken", action="store_true", help="say the goal (Kokoro, voices unseen in training) instead of typing it")
    ap.add_argument("--voice-set", default="eval", help="eval (4 held-out voices) or eval_in (held-out Indian voice)")
    ap.add_argument("--mic", action="store_true", help="spoken goals through the laptop-mic simulation")
    ap.add_argument("--need-done", action="store_true", help="navigation goals must end with done() on the right page")
    ap.add_argument("--dark", action="store_true", help="prefers-color-scheme: dark")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    model = Model(a.model)
    res = open(os.path.join(a.out, "episodes.jsonl"), "a"); log = open(os.path.join(a.out, "steps.jsonl"), "a")
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path="/usr/bin/google-chrome", headless=True, args=["--no-first-run", "--disable-gpu"])
        ctx = browser.new_context(viewport={"width": W, "height": H}, device_scale_factor=1, locale="en-US")
        page = ctx.new_page(); page.set_default_timeout(20000); page_capture.PAGE = page
        scout = ctx.new_page(); scout.set_default_timeout(20000)
        r = Rec(page, a.out, 0)
        for repo in a.repos:
            rng = random.Random(f"{a.seed}-{repo}")
            tasks = make_tasks(scout, repo, rng, {"unseen": UNSEEN, "unseen2": UNSEEN2, "open": ",".join(OPENK), "nth": ",".join(NTHK)}.get(a.tasks, a.tasks).split(","))
            if a.spoken:
                say(tasks, os.path.join(a.out, "wav"), a.seed, a.voice_set, a.mic)
            for task in tasks:
                log.write(json.dumps({"episode": task, "repo": repo}) + "\n")
                try:
                    ok, steps, why, hist, reached = run_episode(model, r, task, a.max_steps, log, not a.no_history,
                                                                a.need_done, "dark" if a.dark else None)
                except Exception as e:
                    ok, steps, why, hist, reached = False, 0, f"error {str(e)[:80]}", [], False
                try:
                    rl = "secondary rate limit" in r.page.evaluate("() => document.body.innerText.slice(0, 3000)").lower()
                except Exception:
                    rl = False
                row = dict(repo=repo, **task, ok=ok, reached=reached, steps=steps, why=why, actions=hist, final_url=r.page.url,
                           rate_limited=rl)
                res.write(json.dumps(row) + "\n"); res.flush(); log.flush()
                print(f"{'OK ' if ok else 'BAD'} {repo:28s} {task['kind']:9s} {steps:2d} steps  {why[:70]}", flush=True)
        browser.close()


if __name__ == "__main__":
    main()
