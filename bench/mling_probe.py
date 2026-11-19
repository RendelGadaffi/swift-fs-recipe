import json, time, urllib.request

def bench(name, prompt, n=220):
    body = {"model": "swift-fs", "messages": [{"role": "user", "content": prompt}],
            "temperature": 0, "max_tokens": n, "thinking_token_budget": 0}
    req = urllib.request.Request(
        "http://127.0.0.1:18010/v1/chat/completions",
        data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.time()
    r = json.load(urllib.request.urlopen(req, timeout=180))
    dt = time.time() - t0
    u = r["usage"]
    tps = u["completion_tokens"] / dt
    txt = r["choices"][0]["message"]["content"][:60]
    print(f"{name}: {tps:.1f} tok/s ({u['completion_tokens']} tok, {dt:.2f}s) text={txt!r}", flush=True)

bench("dutch_prose", "Schrijf een kort verhaal van ongeveer 200 woorden over een vuurtorenwachter die op een stormachtige nacht een vreemd signaal ontvangt. Schrijf in het Nederlands.")
bench("spanish_prose", "Escribe una historia corta de unas 200 palabras sobre un farero que recibe una señal extraña en una noche de tormenta. Escribe en español.")
bench("dutch_code", "Leg in het Nederlands uit wat een Python decorator doet en schrijf een voorbeeld van een decorator die de uitvoeringstijd van een functie meet. Geef commentaar in het Nederlands.")
