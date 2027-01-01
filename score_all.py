"""Final scoring: every configuration, same code, on the test set and the benchmark.

Run after run.sh has trained both adapters.  Usage: score_all.py [--only NAME ...]
Writes results/final_<config>.json (with every raw output) and results/summary.json.

content match = the parsed fields equal the expected ones (code fences ignored)
strict match  = the reply is also usable as it stands (bare JSON / exact lines)
"""
import argparse
import json
import time
from pathlib import Path

import mlx.core as mx
from mlx_lm import generate, load

from rules import RULES, fewshot, task_of

ROOT = Path(__file__).parent
BASE = "Qwen/Qwen2.5-1.5B-Instruct"
QBASE = str(ROOT / "models/qwen-4bit")
CONFIGS = {  # name: (model, adapter, rules in prompt)
    "base": (BASE, None, False),
    "base_rules": (BASE, None, True),
    "fewshot": (BASE, None, False),
    "lora": (BASE, "adapters/lora", False),
    "base_4bit": (QBASE, None, False),
    "base_4bit_rules": (QBASE, None, True),
    "qlora": (QBASE, "adapters/qlora", False),
}


def parse(task, text):
    if task == "note":
        return dict(l.split(": ", 1) for l in text.strip().splitlines() if ": " in l)
    text = text.strip().removeprefix("```json").removeprefix("```").removesuffix("```")
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        return {}
    return value if isinstance(value, dict) else {}


def grade(task, gold, out):
    want, got = parse(task, gold), parse(task, out)
    # Compare as JSON text so that 1 is not accepted for true.
    same = [k in got and json.dumps(got[k]) == json.dumps(v) for k, v in want.items()]
    content = all(same) and len(got) == len(want)
    if task == "note":
        strict = out == gold
    else:
        strict = content and out.startswith("{") and out.endswith("}")
    return {"content": content, "strict": strict, "fields_ok": sum(same), "fields": len(want)}


def summarise(records):
    n = len(records)
    return {"n": n,
            "content": sum(r["content"] for r in records),
            "strict": sum(r["strict"] for r in records),
            "field": sum(r["fields_ok"] for r in records) / sum(r["fields"] for r in records)}


def read(path, suite=None):
    rows = [json.loads(l) for l in open(ROOT / path)]
    for r in rows:
        r.setdefault("suite", suite)
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--only", nargs="+", choices=list(CONFIGS), default=list(CONFIGS))
    args = p.parse_args()
    rows = read("data/test.jsonl", "test") + read("bench/crm_bench.jsonl")

    for name in args.only:
        path, adapter, rules = CONFIGS[name]
        mx.clear_cache()
        mx.reset_peak_memory()
        model, tok = load(path, adapter_path=str(ROOT / adapter) if adapter else None)
        records, start = [], time.time()
        for row in rows:
            system, user, gold = (m["content"] for m in row["messages"])
            task = task_of(system)
            messages = [{"role": "system", "content": system + (RULES[task] if rules else "")},
                        *(fewshot(system) if name == "fewshot" else []),
                        {"role": "user", "content": user}]
            prompt = tok.apply_chat_template(messages, add_generation_prompt=True)
            out = generate(model, tok, prompt=prompt, max_tokens=150).strip()
            records.append({"suite": row["suite"], "task": task, "input": user,
                            "expected": gold, "output": out, **grade(task, gold, out)})
        result = {"seconds": time.time() - start, "peak_gb": mx.get_peak_memory() / 1e9,
                  "suites": {}, "tasks": {}}
        for key, field in (("suites", "suite"), ("tasks", "task")):
            for value in dict.fromkeys(r[field] for r in records):
                result[key][value] = summarise(
                    [r for r in records if r[field] == value
                     and (field == "suite" or r["suite"] == "test")])
        (ROOT / f"results/final_{name}.json").write_text(
            json.dumps({**result, "records": records}, indent=1))
        print(name, json.dumps(result["suites"]), flush=True)
        del model, tok

    done = {}
    for name in CONFIGS:
        f = ROOT / f"results/final_{name}.json"
        if f.exists():
            data = json.loads(f.read_text())
            data.pop("records")
            done[name] = data
    (ROOT / "results/summary.json").write_text(json.dumps(done, indent=1))


if __name__ == "__main__":
    main()
