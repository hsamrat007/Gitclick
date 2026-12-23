"""Serve the fine-tuned WeMM GitHub agent for a remote client (the Mac): one action per request.

POST /act  JSON {"shot": b64 jpg, "clip": b64 zip of jpg frames or null, "audio": b64 16 kHz wav or null,
                 "text": prompt text (goal + "Previous actions..." or, for a spoken goal, only the history part)}
        -> {"out": "click(512, 300)", "s": seconds}
POST /hear JSON {"audio": b64 16 kHz wav} -> {"text": Whisper transcript, "p": P(it is a request to the assistant)}
        (the Mac's always-on mic asks this before acting, so background talk and TV are ignored)
The media go into the model exactly as in github_agent.py: [video(prev clip, 24 frames)] + [img(screenshot)].
Listens on 127.0.0.1 only; the client reaches it through an ssh -L tunnel.

usage: turn_server.py CKPT [--port 8131]
"""
import argparse
import base64
import json
import os
import sys
import time
import uuid
from http.server import BaseHTTPRequestHandler, HTTPServer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # the repository root, so this file also runs as a script
from gitclick.github_agent import Model  # noqa: E402
from gitclick.page_capture import img, video  # noqa: E402

TMP = os.path.join(os.environ.get("TMPDIR", "/tmp"), "gitclick_turn")
os.makedirs(TMP, exist_ok=True)
MODEL = None
GATE = None


def save(b64, ext):
    p = os.path.join(TMP, f"{uuid.uuid4().hex}.{ext}")
    with open(p, "wb") as f:
        f.write(base64.b64decode(b64))
    return p


class H(BaseHTTPRequestHandler):
    def do_GET(self):
        self._send(200, {"ok": True})

    def do_POST(self):
        if self.path == "/hear":
            try:
                import soundfile as sf
                req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                a, sr = sf.read(save(req["audio"], "wav"), dtype="float32")
                t0 = time.time(); text, p = GATE.hear(a, sr)
                print(f"{time.strftime('%H:%M:%S')} hear {time.time() - t0:.2f}s p={p:.2f} | {text}", flush=True)
                return self._send(200, {"text": text, "p": p})
            except Exception as e:
                print("error:", repr(e), flush=True)
                return self._send(500, {"error": repr(e)})
        if self.path != "/act":
            return self._send(404, {"error": "not found"})
        try:
            req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            media = []
            if req.get("clip"):
                media.append(video(save(req["clip"], "zip"), frames=24, pixels=24 * 100352))
            media.append(img(save(req["shot"], "jpg")))
            audio = save(req["audio"], "wav") if req.get("audio") else None
            t0 = time.time()
            out = MODEL.act(media, req["text"], audio)
            dt = round(time.time() - t0, 2)
            print(f"{time.strftime('%H:%M:%S')} {dt}s {'spoken ' if audio else ''}-> {out}", flush=True)
            self._send(200, {"out": out, "s": dt})
        except Exception as e:  # keep serving
            print("error:", repr(e), flush=True)
            self._send(500, {"error": repr(e)})

    def _send(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt"); ap.add_argument("--port", type=int, default=8131)
    a = ap.parse_args()
    MODEL = Model(a.ckpt)
    from gitclick.server.speech_gate import Gate
    GATE = Gate()
    import numpy as np
    GATE.hear(np.zeros(16000, np.float32))  # warm up
    print(f"ready {a.ckpt} on 127.0.0.1:{a.port}", flush=True)
    HTTPServer(("127.0.0.1", a.port), H).serve_forever()
