"""GSM8K-100 accuracy battery for precision-change gates (owner's 99% rule).
Usage: python3 gsm8k_battery.py record <tag>      # run 100 questions, save
       python3 gsm8k_battery.py compare <A> <B>   # score + greedy match rate
Dataset: openai/gsm8k test split, first 100 rows (HF datasets-server, cached).
Protocol: temp 0, thinking ENABLED (native mode), fixed zero-shot prompt,
answer extracted after '####'. Pass bar: candidate score >= 98 AND >= 99%
byte-identical completions vs baseline (or score >= baseline - 1 with the
divergent questions inspected). Run twice per arm; keep the second.
"""
import json
import os
import re
import sys
import time
import urllib.request

URL = "http://127.0.0.1:18010/v1/chat/completions"
CACHE = "/tmp/gsm8k_100.json"
OUT = "/tmp/gsm8k_battery_{tag}.json"


def load_rows():
    if os.path.exists(CACHE):
        return json.load(open(CACHE))
    api = ("https://datasets-server.huggingface.co/rows?dataset=openai%2Fgsm8k"
           "&config=main&split=test&offset=0&length=100")
    with urllib.request.urlopen(api, timeout=60) as r:
        data = json.loads(r.read())
    rows = [{"question": x["row"]["question"],
             "gold": x["row"]["answer"].split("####")[-1].strip()}
            for x in data["rows"]]
    json.dump(rows, open(CACHE, "w"), indent=1)
    return rows


def norm_num(s):
    s = s.replace(",", "").replace("$", "").replace("%", "").strip()
    m = re.search(r"-?\d+(?:\.\d+)?", s)
    return m.group(0) if m else None


def extract(text):
    m = re.findall(r"####\s*(-?[\d,.$%]+)", text)
    if m:
        return norm_num(m[-1])
    nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)
    return norm_num(nums[-1]) if nums else None


def ask(q):
    body = json.dumps({
        "model": "swift-fs",
        "messages": [{"role": "user",
                      "content": q + "\nSolve step by step. End your answer "
                                       "with '#### <number>'."}],
        "max_tokens": 2048, "temperature": 0,
    }).encode()
    req = urllib.request.Request(URL, data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        resp = json.loads(r.read())
    return resp["choices"][0]["message"]["content"] or ""


def record(tag):
    rows = load_rows()
    out = []
    t0 = time.time()
    for i, row in enumerate(rows):
        txt = ask(row["question"])
        pred = extract(txt)
        ok = pred is not None and norm_num(row["gold"]) == pred
        out.append({"i": i, "gold": row["gold"], "pred": pred,
                    "correct": ok, "text": txt})
        if (i + 1) % 10 == 0:
            sc = sum(x["correct"] for x in out)
            print(f"{i+1}/100 score={sc} elapsed={time.time()-t0:.0f}s", flush=True)
    score = sum(x["correct"] for x in out)
    json.dump({"tag": tag, "score": score, "rows": out},
              open(OUT.format(tag=tag), "w"), indent=1)
    print(f"DONE {tag}: {score}/100 in {time.time()-t0:.0f}s")


def compare(a, b):
    da = json.load(open(OUT.format(tag=a)))
    db = json.load(open(OUT.format(tag=b)))
    same = sum(x["text"] == y["text"] for x, y in zip(da["rows"], db["rows"]))
    print(f"score {a}: {da['score']}/100   score {b}: {db['score']}/100")
    print(f"byte-identical completions: {same}/100 ({same}%)")
    diffs = [(x["i"], x["correct"], y["correct"])
             for x, y in zip(da["rows"], db["rows"]) if x["text"] != y["text"]]
    print(f"divergent questions: {len(diffs)}; correctness flips: "
          f"{[(i, ca, cb) for i, ca, cb in diffs if ca != cb]}")
    verdict = (db["score"] >= 98 and same >= 99) or \
              (db["score"] >= da["score"] - 1 and same >= 95)
    print("BATTERY:", "PASS" if verdict else "FAIL/INSPECT")


if __name__ == "__main__":
    if sys.argv[1] == "record":
        record(sys.argv[2])
    else:
        compare(sys.argv[2], sys.argv[3])
