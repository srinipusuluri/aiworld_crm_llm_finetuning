"""Before/after comparison page.  Run: .venv/bin/python app.py  ->  http://127.0.0.1:8766"""
import json
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import mlx.core as mx
from mlx_lm import generate, load

from rules import RULES, fewshot, task_of

ROOT = Path(__file__).parent
BASE = "Qwen/Qwen2.5-1.5B-Instruct"
QBASE = str(ROOT / "models/qwen-4bit")
MODELS = {  # key: (model, adapter folder or None)
    "base": (BASE, None),
    "fewshot": (BASE, None),  # same weights as "base", plus examples in the prompt
    "lora": (BASE, ROOT / "adapters/lora"),
    "base_4bit": (QBASE, None),
    "qlora": (QBASE, ROOT / "adapters/qlora"),
}
LOADED = {}
ROWS = [json.loads(l) for l in open(ROOT / "data/test.jsonl")]
EXAMPLES = [dict(zip(("system", "user", "expected"), (m["content"] for m in r["messages"])))
            for r in ROWS[:30]]  # 10 per task


def answer(key, system, user, rules=False):
    shots = fewshot(system) if key == "fewshot" else []
    if rules:
        system += RULES.get(task_of(system), "")
    spec = MODELS[key]
    if spec not in LOADED:
        # Hold at most three loaded models.
        while len(LOADED) >= 3:
            del LOADED[next(iter(LOADED))]
        mx.clear_cache()
        mx.clear_cache()
        path, adapter = spec
        if adapter and not (adapter / "adapters.safetensors").exists():
            raise FileNotFoundError(f"The {key} model is not ready: it is still training. "
                                    "Use LoRA for now, or try again in a few minutes.")
        LOADED[spec] = load(path, adapter_path=str(adapter) if adapter else None)
    LOADED[spec] = LOADED.pop(spec)  # most recently used goes last
    model, tok = LOADED[spec]
    prompt = tok.apply_chat_template(
        [{"role": "system", "content": system}, *shots, {"role": "user", "content": user}],
        add_generation_prompt=True)
    start = time.time()
    text = generate(model, tok, prompt=prompt, max_tokens=150).strip()
    return {"text": text, "seconds": round(time.time() - start, 2),
            "examples": [f'{q["content"]}\n=> {a["content"]}' for q, a in zip(shots[::2], shots[1::2])]}


class Handler(BaseHTTPRequestHandler):
    timeout = 10  # an idle browser connection must not block this one-thread server

    def send(self, code, body, kind="application/json"):
        data = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", kind + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/":
            self.send(200, (ROOT / "index.html").read_text(), "text/html")
        elif self.path == "/explain" and (ROOT / "explain.html").exists():
            self.send(200, (ROOT / "explain.html").read_text(), "text/html")
        elif self.path == "/summary" and (ROOT / "results/summary.json").exists():
            self.send(200, (ROOT / "results/summary.json").read_text())
        elif self.path == "/examples":
            self.send(200, json.dumps(EXAMPLES))
        else:
            self.send(404, "{}")

    def do_POST(self):
        # Only answer JSON requests addressed to this machine.
        if (self.path != "/generate" or self.headers.get("Host") not in ("127.0.0.1:8766", "localhost:8766")
                or self.headers.get("Content-Type") != "application/json"):
            return self.send(403, "{}")
        try:
            req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self.send(200, json.dumps(answer(req["model"], req["system"], req["user"],
                                             req.get("rules", False))))
        except Exception as e:
            self.send(500, json.dumps({"error": f"{type(e).__name__}: {e}"}))


print("Open http://127.0.0.1:8766")
HTTPServer(("127.0.0.1", 8766), Handler).serve_forever()
