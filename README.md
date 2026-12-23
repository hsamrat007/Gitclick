# Gitclick

Gitclick is a fine-tune of [tencent/WeMM-Video-2B](https://huggingface.co/tencent/WeMM-Video-2B) that drives a web
browser from spoken or typed commands: it hears the microphone and watches the screen directly, and replies with one
action at a time. The model weights and the model card are on Hugging Face: https://huggingface.co/hsam007/Gitclick

This repository is the code around the model: the servers, the Mac client, the training script, the data recorders and the test tools.
Everything here was written for github.com pages at 1280 x 800. The limits in the model card apply to all of it.

## Setup

Server side (Linux, one GPU; the streaming server used about 8 GB of GPU memory):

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

1. Start the streaming server on the GPU machine. `CKPT` is the full path of the folder that holds the weights (the
   `model` folder downloaded above). It listens on 127.0.0.1 only.

   ```bash
   python wemm_stream.py /full/path/to/CKPT --port 8132 --hz 4
   ```

   Options: `--undo` lets the model go back by itself after a click (off by default); `--drop-p 0.97` is how sure
   the model must be of `wait()` for a sound to be dropped as "not a command" (`-1` turns that off).

2. On the Mac, open github.com in the front browser window and start the client. `WEMM_SERVER` is an ssh
   destination for the GPU machine; the client opens the tunnel itself. `WEMM_SSH_KEY` names a key file if needed.
   Leave `WEMM_SERVER` unset if the server runs on the same machine or you opened the tunnel yourself.

   ```bash
   WEMM_SERVER=user@gpu-host python mac/gh_stream.py
   ```

   The client sets the page zoom to 67% and resizes the window so the page lays out at 1280 x 800 (undo the zoom
   with cmd+0). Then speak a command and pause. Speaking again while it works replaces the command. Ctrl+C quits.
   Each command is logged under `mac/runs/` (audio, events, one screenshot per action): these logs hold your voice
   and your screen, so treat them as private.

The older turn-based pair is `wemm_serve.py` (HTTP, port 8131, one action per request) with `mac/gh_voice.py`
(listens, then acts until the model answers or says done) or `mac/gh_live.py` (drives a separate logged-out Chrome
through the DevTools protocol; a goal can be typed or spoken).

## Files

| File | What it does |
| --- | --- |
| `wemm_stream.py` | Streaming engine and TCP server: rolling video, audio and history per client, about 4 model calls a second, guard rules. The wire protocol is in its docstring. |
| `wemm_serve.py` | Turn-based HTTP server: one action per request, plus `/hear` (is this sound a request?). |
| `speech_gate.py` | The `/hear` check used by `wemm_serve.py` (a small Whisper model for the transcript, then a small text model that answers yes or no). |
| `gh_agent.py` | Model wrapper (`Model.act`), task makers, answer checkers and the step-by-step test on live GitHub. |
| `agent_io.py` | Prompt format, action parser, and how each action is performed in a Playwright page. |
| `train.py` | Fine-tuning script (full weights). `--init` takes a model folder or a Hub id. |
| `build_stageG.py` | Cuts recorded tasks into streaming training rows, including `wait()` moments. Set `WEMM_ROOT` to the folder that holds `data/`. |
| `gh_rich.py` | Browser recorder: screenshots, clips, element lists, cursor overlay. |
| `gh_traj_f.py` | Scripted recorder for multi-step GitHub tasks (with deliberate mistakes and recoveries). |
| `gh_traj_g.py` | Recorder for "open the Nth item" tasks. |
| `tts_traj_f.py` | Synthetic speech for the commands (Kokoro voices, casual wordings, laptop-microphone simulation). |
| `gh_stream_eval.py` | The streaming test on live GitHub: typed or spoken commands fed in real time. |
| `gh_eval_v2.py` | Single-step test on GitHub rows: a click must land inside the target's box, an answer must contain the target's number. |
| `ablate.py` | Checks that the model uses the video and the audio (scores with each one removed or swapped). |
| `screenspot_eval.py` | ScreenSpot pointing test. Set `SCREENSPOT_DIR` to the folder with the parquet files. |
| `mac/gh_stream.py` | Streaming Mac client: sends frames and microphone audio, performs the actions. |
| `mac/gh_voice.py` | Window, input and safety code used by `gh_stream.py`; also the turn-based voice client. |
| `mac/gh_live.py` | Turn-based client that drives its own logged-out Chrome. |

Settings read from the environment: `WEMM_SERVER`, `WEMM_SSH_KEY` (Mac client), `WEMM_ROOT` (data builder),
`WEMM_TTS_PYTHON` (the Python that has Kokoro installed, if it is not the current one), `SCREENSPOT_DIR`, `TMPDIR`.

No training data, recordings or repository lists are included. The recorders take repository names
(`owner/name`) on the command line.

## Guard rules

In the engine (`wemm_stream.py`):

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
