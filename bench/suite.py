#!/usr/bin/env python3
"""Fixed realistic suite for lossless-lever A/B. Usage: suite.py <tag> [base] [model]
Results appended to /tmp/suite_results.jsonl on the host running this."""
import json
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

TAG = sys.argv[1]
BASE = sys.argv[2] if len(sys.argv) > 2 else "http://127.0.0.1:18010"
MODEL = sys.argv[3] if len(sys.argv) > 3 else "swift-fs"
OUT = "/tmp/suite_results.jsonl"


def chat(prompt, max_tokens, budget=0, timeout=300):
    body = {"model": MODEL, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "temperature": 0,
            "thinking_token_budget": budget, "stream": True,
            "stream_options": {"include_usage": True}}
    req = urllib.request.Request(BASE + "/v1/chat/completions",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    first, chunks, usage, metrics = None, [], None, None
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data:"):
                continue
            p = line[5:].strip()
            if p == "[DONE]":
                break
            d = json.loads(p)
            if d.get("usage"):
                usage = d["usage"]
            if d.get("metrics"):
                metrics = d["metrics"]
            if not d.get("choices"):
                continue
            piece = d["choices"][0].get("delta", {}).get("content") or ""
            if piece and first is None:
                first = time.perf_counter() - t0
            chunks.append(piece)
    wall = time.perf_counter() - t0
    ct = usage["completion_tokens"]
    tps = (ct - 1) / max(wall - (first or 0), 1e-6)
    return {"text": "".join(chunks), "ttft_ms": round((first or 0) * 1000),
            "tokens": ct, "wall_s": round(wall, 2), "decode_tps": round(tps, 1),
            "reasoning_tokens": usage.get("completion_tokens_details", {}).get("reasoning_tokens"),
            "spec_metrics": metrics}


PROMPTS = [
    ("count", "Count from 1 to 200, comma separated.", 700, 0),
    ("code", "Write a Python function merge_sorted(a, b) that merges two sorted lists into one sorted list, then write 3 unit tests for it using assert.", 600, 0),
    ("prose", "Write a 250-word short story about a lighthouse keeper who discovers the sea is rising in reverse.", 500, 0),
    ("reason", "A train leaves Amsterdam at 09:00 at 80 km/h. Another leaves Utrecht at 09:30 at 100 km/h toward Amsterdam. The distance is 50 km. When do they meet? Show your reasoning.", 600, 200),
    ("chat", "Explain in 3 sentences why the sky is blue.", 200, 0),
]

rows = []
for name, prompt, mt, budget in PROMPTS:
    r = chat(prompt, mt, budget)
    r["case"] = name
    rows.append(r)
    acc = None
    sm = r.get("spec_metrics") or {}
    sd = sm.get("speculative_decoding") if isinstance(sm, dict) else None
    if isinstance(sd, dict):
        acc = sd.get("mean_acceptance_length") or sd.get("acceptance_length")
    print(f"{name:7s} tps={r['decode_tps']:6.1f} ttft={r['ttft_ms']:5d}ms "
          f"tok={r['tokens']:4d} acc={acc} text={r['text'][:60]!r}")

# correctness gate
g = chat("What is 17+25? Answer with just the number.", 300, 30)
ok = "42" in g["text"]
print(f"gate 17+25: {'PASS' if ok else 'FAIL'} text={g['text'][:40]!r}")

# concurrency 4
def one(i):
    return chat(f"Write a {200+i}-word story about a robot learning to paint.", 500, 0)
t0 = time.perf_counter()
with ThreadPoolExecutor(4) as ex:
    rs = list(ex.map(one, range(4)))
wall = time.perf_counter() - t0
tot = sum(r["tokens"] for r in rs)
agg = round(tot / wall, 1)
print(f"conc4: {tot} tok in {wall:.1f}s -> {agg} agg tok/s")

rec = {"tag": TAG, "ts": time.strftime("%H:%M:%S"), "rows": rows,
       "gate_pass": ok, "conc4_agg_tps": agg,
       "count_tps": rows[0]["decode_tps"]}
with open(OUT, "a") as f:
    f.write(json.dumps(rec) + "\n")
print(f"SAVED {TAG} -> {OUT}")
