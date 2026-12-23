# Gitclick

Gitclick is a fine-tune of [tencent/WeMM-Video-2B](https://huggingface.co/tencent/WeMM-Video-2B) that drives a web
browser from spoken or typed commands: it hears the microphone and watches the screen directly, and replies with one
action at a time. The model weights and the model card are on Hugging Face: https://huggingface.co/hsam007/Gitclick

This repository is the code around the model: the servers, the Mac client, the training script, the data recorders and the test tools.
Everything here was written for github.com pages at 1280 x 800. The limits in the model card apply to all of it.

## Layout

```
gitclick/                  the Python package
  github_agent.py          model wrapper (Model.act), task makers, answer checkers, step-by-step test on live GitHub
  agent_io.py              prompt format, action parser, how each action is performed in a Playwright page
  page_capture.py          browser capture: screenshots, clips, element lists, cursor overlay
  train.py                 fine-tuning script (full weights)
  server/
    stream_server.py       streaming engine and TCP server: about 4 model calls a second, guard rules
    turn_server.py         older turn-based HTTP server: one action per request
    speech_gate.py         "is this sound a request?" check used by turn_server.py
  datagen/
    record_tasks.py        scripted recorder for multi-step GitHub tasks (with deliberate mistakes and recoveries)
    record_nth.py          recorder for "open the Nth item" tasks
    streaming_rows.py      cuts recorded tasks into streaming training rows, including wait() moments
    speech_synth.py        synthetic speech for the commands (Kokoro voices, laptop-microphone simulation)
  evals/
    streaming.py           the streaming test on live GitHub: typed or spoken commands fed in real time
    single_step.py         single-step test: a click must land inside the target's box
    ablation.py            checks that the model uses the video and the audio
    screenspot.py          ScreenSpot pointing test
mac/                       the Mac client (runs on your Mac, talks to the server)
  stream_client.py         streaming client: sends frames and microphone audio, performs the actions
  voice_client.py          window, input and safety code used by stream_client.py; also the turn-based voice client
  live_client.py           turn-based client that drives its own logged-out Chrome
```

## Setup

Server side (Linux, one GPU; the streaming server used about 8 GB of GPU memory). Run everything from the top folder
of this repository:

```bash
pip install -r requirements.txt
hf download hsam007/Gitclick --local-dir model
playwright install chrome        # only for the recorders and the live tests
```

Mac side (macOS, a Chromium browser: Brave, Chrome, Edge or Arc):

```bash
pip install -r mac/requirements.txt
```

The terminal that runs the client needs three macOS permissions: Screen Recording (to see the page), Accessibility
(to click, type and read control labels) and Microphone.

## Run

1. Start the streaming server on the GPU machine. It listens on 127.0.0.1 only.

   ```bash
   python -m gitclick.server.stream_server "$PWD/model" --port 8132 --hz 4
   ```

   Options: `--undo` lets the model go back by itself after a click (off by default); `--drop-p 0.97` is how sure
   the model must be of `wait()` for a sound to be dropped as "not a command" (`-1` turns that off).

2. On the Mac, open github.com in the front browser window and start the client. `WEMM_SERVER` is an ssh
   destination for the GPU machine; the client opens the tunnel itself. `WEMM_SSH_KEY` names a key file if needed.
   Leave `WEMM_SERVER` unset if the server runs on the same machine or you opened the tunnel yourself.

   ```bash
   WEMM_SERVER=user@gpu-host python mac/stream_client.py
   ```

   The client sets the page zoom to 67% and resizes the window so the page lays out at 1280 x 800 (undo the zoom
   with cmd+0). Then speak a command and pause. Speaking again while it works replaces the command. Ctrl+C quits.
   Each command is logged under `mac/runs/` (audio, events, one screenshot per action): these logs hold your voice
   and your screen, so treat them as private.

One step from Python, without the server:

```python
import os
from gitclick.github_agent import Model
from gitclick.agent_io import prompt

m = Model(os.path.abspath("model"))
media = [{"type": "image", "path": "page.jpg"}]                      # a 1280 x 800 screenshot
print(m.act(media, prompt("Open the pull requests tab.", [])))      # typed command
print(m.act(media, "Previous actions: none", audio="command.wav"))  # spoken command, 16 kHz
```

The older turn-based pair is `python -m gitclick.server.turn_server MODEL` (HTTP, port 8131, one action per request)
with `mac/voice_client.py` (listens, then acts until the model answers or says done) or `mac/live_client.py`
(drives a separate logged-out Chrome through the DevTools protocol; a goal can be typed or spoken).

Every file under `gitclick/` with a command line also runs as a module, for example
`python -m gitclick.evals.streaming --help` or `python -m gitclick.train --help`.

Settings read from the environment: `WEMM_SERVER`, `WEMM_SSH_KEY` (Mac client), `WEMM_ROOT` (the folder that holds
`data/`, for `streaming_rows.py`), `WEMM_TTS_PYTHON` (the Python that has Kokoro installed, if it is not the current
one), `SCREENSPOT_DIR` (the folder with the ScreenSpot parquet files), `TMPDIR`.

No training data, recordings or repository lists are included. The recorders take repository names
(`owner/name`) on the command line.

## Guard rules

In the engine (`gitclick/server/stream_server.py`):

- an action is held until the microphone has been quiet for 0.3 s;
- after the speech ends, if the model is at least 97% sure of `wait()`, or its first forced action is an untargeted
  `back()` or `scroll`, the command ends with "no command heard";
- a `back()` after the model's own click is not performed ("kept the page") unless `--undo` is set;
- a command ends after 5 scrolls in a row, the same action 3 times, or 15 actions.

In the Mac client:

- a click is refused when the control's accessibility label matches a list of words that suggest a change to an
  account or a payment (star, fork, delete, merge, comment, submit, sign out, pay, send, buy and similar);
- typing into a multi-line text box is refused;
- cmd+Enter and ctrl+Enter are refused.

These rules are a word list and a few counters. They lower the risk; they do not remove it.

## Limits

- Research preview. It performs real clicks and key presses; do not leave it unattended on a logged-in account.
- GitHub pages only for multi-step tasks; other sites were not measured.
- Described targets ("the button above Issues", "the second one") are weak; name the control instead.
- No free-text typing or dictation, no editing, no keyboard shortcuts.
- No memory between commands: each command starts fresh.
- English only; all training and test speech was synthetic.
- The tests that drive live github.com depend on the site's current layout and may need selector updates.
