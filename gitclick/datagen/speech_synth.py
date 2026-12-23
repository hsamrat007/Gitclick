"""Stage F spoken goals: more voices (incl. Indian-English timbres), casual wordings, and a laptop-mic simulation.

Stage E used 10 Kokoro voices reading the typed goal. Live on a real Mac the speech was a real person, a real
room and a MacBook mic, saying things their own way. Stage F:
  - 26 training voices: American, British and Indian (Kokoro's Hindi voices fed English phonemes = Indian timbre).
  - Half the spoken episodes use a casual wording instead of the typed goal ("pull up X", "how many PRs does X have").
    The repo is said "owner slash name" or "owner's name".
  - Mic simulation on most clips: gain, leading/trailing silence like the live recorder (it stops after 0.8 s of
    quiet), room reverb, band limit, background noise at 10-35 dB SNR.
Eval voices stay disjoint from training: af_sarah, am_adam, bf_alice, bm_lewis (as in stage E) + hm_psi (Indian).

rows mode:  speech_synth.py IN.jsonl OUT.jsonl WAV_DIR [--fraction 0.6] [--seed 0]
say mode:   speech_synth.py --say JOB.json [--seed 0] [--voice-set eval|eval_in] [--mic]
"""
import argparse
import hashlib
import json
import os
import random
import re

import numpy as np
import soundfile as sf
from kokoro import KPipeline

TRAIN_VOICES = [("a", v) for v in ["af_heart", "af_bella", "af_nicole", "am_michael", "am_fenrir", "am_puck", "af_alloy",
                                   "af_aoede", "af_jessica", "af_kore", "af_nova", "af_river", "af_sky", "am_echo",
                                   "am_eric", "am_liam", "am_onyx"]] + \
               [("b", v) for v in ["bf_emma", "bf_isabella", "bm_george", "bm_fable", "bf_lily", "bm_daniel"]] + \
               [("a", v) for v in ["hf_alpha", "hf_beta", "hm_omega"]]
VOICE_SETS = {"train": TRAIN_VOICES,
              "eval": [("a", "af_sarah"), ("a", "am_adam"), ("b", "bf_alice"), ("b", "bm_lewis")],
              "eval_in": [("a", "hm_psi")]}
FILLERS = ["", "", "", "", "uh, ", "okay, ", "hey, ", "can you ", "please ", "um ", "so "]

# casual wordings per training kind ({r} = the repo as spoken); kinds needing a file/word keep the typed goal
CASUAL = {
    "findrepo": ["open {r}", "{r}", "go to {r}", "show me the {r} repo", "can you pull up {r}", "I want to see {r} on github",
                 "take me to {r}", "find {r} for me"],
    "release": ["what's the latest version of {r}", "latest release of {r}", "what version is {r} on",
                "tell me the newest release of {r}"],
    "prcount": ["how many PRs does {r} have", "how many pull requests are open in {r}", "open PR count of {r}"],
    "issuecount": ["how many issues does {r} have", "how many open issues are there in {r}", "issue count of {r}"],
    "closed": ["open the last closed issue in {r}", "show me the most recent closed issue on {r}"],
    "commit": ["open the last commit of {r}", "show me {r}'s latest commit", "what was the last commit in {r}, open it"],
    "newestpr": ["open the newest PR in {r}", "show me the latest PR on {r}"],
    "forks": ["how many forks does {r} have", "fork count of {r}"],
    "branches": ["how many branches does {r} have", "branch count of {r}"],
    "license": ["what's {r}'s license", "which license does {r} have"],
    "language": ["what language is {r} in", "what's {r} written in"],
    "closedpr": ["open the last closed PR in {r}", "show me the most recent closed pull request on {r}"],
    "openreleases": ["open {r} releases", "show me the releases for {r}", "go to the releases of {r}"],
    "openissues": ["open {r} issues", "show me the issues on {r}", "go to {r} issues"],
    "openpulls": ["open {r} pull requests", "show me the PRs on {r}", "go to {r} PRs"],
    "openbranches": ["open {r} branches", "show me the branches on {r}"],
    "opencommits": ["open {r} commits", "show me the commit history of {r}", "go to the commits of {r}"],
}


def say_repo(repo, rng):
    o, n = repo.split("/")
    o, n = (re.sub(r"[-_.]", " ", x) for x in (o, n))
    return f"{o} slash {n}" if rng.random() < 0.75 else f"{o}'s {n}"


def spoken(text, rng):
    t = re.sub(r"(\w)/(\w)", r"\1 slash \2", text.strip()).replace("_", " ").replace("-", " ")
    f = rng.choice(FILLERS)
    return (f + t[0].lower() + t[1:]) if f else t


def wording(goal, kind, repo, rng):
    """The words to say for this episode: half the time a casual wording (when the kind has one), else the goal."""
    k = (kind or "").replace("traj_", "")
    if repo and k in CASUAL and rng.random() < 0.5:
        return (rng.choice(FILLERS) + rng.choice(CASUAL[k]).format(r=say_repo(repo, rng))).strip()
    return spoken(goal, rng)


def fft_conv(x, h):
    n = len(x) + len(h) - 1
    m = 1 << (n - 1).bit_length()
    return np.fft.irfft(np.fft.rfft(x, m) * np.fft.rfft(h, m), m)[:n]


def mic(wav, rng, sr=16000):
    """A laptop mic in a room: reverb, band limit, noise, gain and the live recorder's silences."""
    x = wav.astype(np.float64)
    if rng.random() < 0.5:  # room: exponentially decaying noise impulse response
        rt = rng.uniform(0.08, 0.4); n = int(rt * sr)
        h = np.random.default_rng(rng.randrange(1 << 30)).standard_normal(n) * np.exp(-6.9 * np.arange(n) / n)
        h[0] = 1.0
        wet = fft_conv(x, h)[:len(x)]
        wet *= np.abs(x).max() / (np.abs(wet).max() + 1e-9)
        a = rng.uniform(0.1, 0.4); x = (1 - a) * x + a * wet
    if rng.random() < 0.5:  # band limit: windowed-sinc band-pass ~[100-250 Hz, 5-7.5 kHz]
        lo, hi = rng.uniform(100, 250) / sr, rng.uniform(5000, 7500) / sr
        t = np.arange(-128, 129)
        bp = (2 * hi * np.sinc(2 * hi * t) - 2 * lo * np.sinc(2 * lo * t)) * np.hamming(len(t))
        x = np.convolve(x, bp, mode="same")
    x = x / (np.abs(x).max() + 1e-9) * rng.uniform(0.15, 0.9)
    pre, post = int(rng.uniform(0.05, 0.4) * sr), int(rng.uniform(0.5, 0.95) * sr)
    x = np.concatenate([np.zeros(pre), x, np.zeros(post)])
    if rng.random() < 0.8:  # background noise, coloured from white (alpha 0) to pink (alpha 1) in the FFT domain
        g = np.random.default_rng(rng.randrange(1 << 30))
        spec = np.fft.rfft(g.standard_normal(len(x)))
        f = np.maximum(np.fft.rfftfreq(len(x), 1 / sr), 20.0)
        noise = np.fft.irfft(spec / f ** (rng.uniform(0, 1) / 2), len(x))
        sp = np.sqrt(np.mean(x[pre:len(x) - post] ** 2) + 1e-12)
        snr = rng.uniform(10, 35)
        x = x + noise / (np.sqrt(np.mean(noise ** 2)) + 1e-12) * sp / (10 ** (snr / 20))
    return np.clip(x, -1, 1).astype(np.float32)


class Speaker:
    def __init__(self, voices):
        self.voices = voices
        self.pipes = {lang: KPipeline(lang_code=lang, device="cuda") for lang in {l for l, _ in voices}}

    def say(self, text, path, rng, aug=False):
        lang, voice = rng.choice(self.voices); speed = rng.uniform(0.85, 1.2)
        if not os.path.exists(path):
            chunks = [res.audio.numpy() for res in self.pipes[lang](text, voice=voice, speed=speed)]
            wav = np.concatenate(chunks) if chunks else np.zeros(2400, np.float32)
            wav = np.interp(np.arange(0, len(wav), 1.5), np.arange(len(wav)), wav).astype(np.float32)  # 24k -> 16k
            if aug:
                wav = mic(wav, rng)
            sf.write(path, wav, 16000)
        return voice


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inp", nargs="?"); ap.add_argument("out", nargs="?"); ap.add_argument("wavs", nargs="?")
    ap.add_argument("--fraction", type=float, default=0.6); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mic-p", type=float, default=0.75, help="share of training clips through the mic simulation")
    ap.add_argument("--say"); ap.add_argument("--voice-set", default="eval"); ap.add_argument("--mic", action="store_true")
    a = ap.parse_args()
    if a.say:
        sp = Speaker(VOICE_SETS[a.voice_set])
        for text, path in json.load(open(a.say)):
            rng = random.Random(f"{a.seed}|{text}")
            sp.say(spoken(text, rng), path, rng, aug=a.mic)
        return
    sp = Speaker(TRAIN_VOICES)
    os.makedirs(a.wavs, exist_ok=True)
    n = tot = 0
    with open(a.out, "w") as out:
        for line in open(a.inp):
            r = json.loads(line); tot += 1
            goal, rest = r["prompt"].split("\n", 1)
            key = f"{a.seed}|{r.get('repo')}|{goal}"
            rng = random.Random(key)  # per episode: every step of an episode gets the same words, voice and mic
            if rng.random() < a.fraction:
                text = wording(goal, r.get("kind"), r.get("repo"), rng)
                aug = rng.random() < a.mic_p
                path = os.path.join(a.wavs, hashlib.md5(key.encode()).hexdigest()[:16] + ".wav")
                r = dict(r, audio=path, spoken=text, voice=sp.say(text, path, rng, aug), mic=aug, prompt=rest)
                n += 1
            out.write(json.dumps(r) + "\n")
    print(f"rows: {n}/{tot} now have a spoken goal", flush=True)


if __name__ == "__main__":
    main()
