import json, urllib.request

def needle(filler_mult, label):
    filler = "The harbor master logged the tide tables every morning before sunrise. " * filler_mult
    secret = "In the middle of the ledger, one entry stood out: the brass key to the lighthouse was hidden inside the blue ceramic owl on the third shelf. "
    prompt = filler + secret + filler + "\n\nQuestion: Where exactly was the brass key to the lighthouse hidden? Answer in one short sentence."
    body = {"model": "swift-fs", "messages": [{"role": "user", "content": prompt}],
            "temperature": 0, "max_tokens": 120, "thinking_token_budget": 0}
    req = urllib.request.Request("http://127.0.0.1:18010/v1/chat/completions",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=600))
    txt = r["choices"][0]["message"]["content"]
    u = r.get("usage", {})
    ok = "owl" in txt.lower() and ("shelf" in txt.lower() or "blue" in txt.lower())
    print(f"{label}: prompt_tokens={u.get('prompt_tokens')} NEEDLE={'PASS' if ok else 'FAIL'} text={txt[:120]!r}", flush=True)

needle(900, "needle_21k")
needle(4200, "needle_100k")
