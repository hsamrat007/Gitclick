"""Speech gate for the always-on mic: Whisper transcript + 'is this a request to the assistant?' (yes/no logits)."""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

SYSTEM = ("You filter an always-on microphone for a voice assistant that operates a web browser. You see one "
          "transcribed utterance. Answer yes only if it is a complete instruction or question directed at the "
          "assistant asking it to do, open, find, show or tell something. Answer no for background conversation, "
          "TV or video audio, fragments, filler, greetings alone, single words like 'done' or 'huh', and anything "
          "not addressed to the assistant. Answer with one word: yes or no.")
SHOTS = [("Open the issues of facebook slash react.", "yes"), ("How many stars does this repo have?", "yes"),
         ("Show me the closed ones.", "yes"), ("go back", "yes"), ("so then I told him to come tomorrow", "no"),
         ("Thanks for watching, see you next time.", "no"), ("okay", "no"), ("done.", "no"),
         ("of the river in the morning", "no"), ("Can you open the second file?", "yes"),
         ("Hello, show me the pull requests.", "yes")]


class Gate:
    def __init__(self):
        self.asr = pipeline("automatic-speech-recognition", model="openai/whisper-small.en", device=0,
                            torch_dtype=torch.float16)
        name = "Qwen/Qwen2.5-1.5B-Instruct"
        self.tok = AutoTokenizer.from_pretrained(name)
        self.lm = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16, device_map="cuda").eval()
        self.yes = [self.tok.encode(w)[0] for w in ("yes", "Yes")]
        self.no = [self.tok.encode(w)[0] for w in ("no", "No")]

    def hear(self, audio, sr=16000):
        t = self.asr({"raw": audio, "sampling_rate": sr})["text"].strip()
        if len(t.strip(" .?!,")) < 3:
            return t, 0.0
        msgs = [{"role": "system", "content": SYSTEM}]
        for u, y in SHOTS:
            msgs += [{"role": "user", "content": u}, {"role": "assistant", "content": y}]
        msgs.append({"role": "user", "content": t})
        txt = self.tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        ids = self.tok(txt, return_tensors="pt").input_ids.to("cuda")
        with torch.inference_mode():
            lg = self.lm(ids).logits[0, -1].float()
        p = torch.softmax(torch.stack([lg[self.yes].logsumexp(0), lg[self.no].logsumexp(0)]), 0)[0].item()
        return t, round(p, 3)


if __name__ == "__main__":
    import glob, sys, time, soundfile as sf
    g = Gate()
    for f in sorted(glob.glob(sys.argv[1] + "/*.wav")):
        a, sr = sf.read(f, dtype="float32")
        t0 = time.time(); t, p = g.hear(a, sr)
        print(f"{f.split('/')[-1]} p={p:.2f} {time.time() - t0:.2f}s | {t}")
