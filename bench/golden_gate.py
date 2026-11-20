"""Golden-output gate for cudagraph/PLE-staging changes (chat endpoint, suite format).
Usage: python3 golden_gate.py record <out.json>   # reference config
       python3 golden_gate.py compare <ref.json>  # candidate config
Equivalence set = structured prompts (counting/code/arith/needle): temp-0 spec
decode must be token-exact there; PLE staging bugs corrupt n-gram rows and
show up immediately in counting. Prose/dutch are informational (open-ended
argmax near-ties can flip run-to-run even on identical configs).
"""
import json
import sys
import urllib.request

URL = "http://127.0.0.1:18010/v1/chat/completions"
FILLER = ("The lighthouse keeper wrote in his log every evening. "
          "Rain tapped the glass. Ships passed far out. ")
PROMPTS = {
    "counting": ("Count from 1 to 300, comma separated.", 700, True),
    "code": ("Write a Python function merge_sorted(a, b) that merges two sorted "
             "lists into one sorted list, with a docstring and type hints.", 300, True),
    "arith": ("What is 17 + 25? Answer with just the number.", 24, True),
    "needle21k": (FILLER * 350 + "\n\nThe brass key to the lighthouse was hidden "
                  "inside the blue ceramic owl on the third shelf.\n\n" + FILLER * 350 +
                  "\n\nQuestion: Where was the brass key hidden? Answer in one sentence.", 60, True),
    "prose": ("Continue this story in the same style: The tide did not come in; "
              "it went out. Elias watched from the cliff.", 400, False),
    "dutch": ("Schrijf een kort verhaal in het Nederlands over een vuurtorenwachter "
              "die een vreemde brief vindt.", 220, False),
}


def run():
    out = {}
    for name, (prompt, mt, _strict) in PROMPTS.items():
        body = json.dumps({
            "model": "swift-fs",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": mt, "temperature": 0, "thinking_token_budget": 0,
        }).encode()
        req = urllib.request.Request(URL, data=body,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=300) as r:
            resp = json.loads(r.read())
        out[name] = resp["choices"][0]["message"]["content"]
        print(f"{name}: {len(out[name] or '')} chars")
    return out


mode, path = sys.argv[1], sys.argv[2]
if mode == "record":
    json.dump(run(), open(path, "w"), indent=1)
    print("RECORDED ->", path)
elif mode == "compare":
    ref = json.load(open(path))
    cur = run()
    ok = True
    for k, (_p, _mt, strict) in PROMPTS.items():
        same = ref.get(k) == cur.get(k)
        if strict and not same:
            ok = False
            print(f"DIVERGENCE {k}:\n  ref={str(ref.get(k))[:150]!r}\n  cur={str(cur.get(k))[:150]!r}")
        else:
            print(f"{'MATCH' if same else 'INFO-DIFF'} {k}{'' if strict else ' (non-strict)'}")
    print("BYTE_EQUIVALENCE:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)
