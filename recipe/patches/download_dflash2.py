import json, os, urllib.request, pathlib

REPO = "incoai/Qwen3.8-Flash-Next-DFlash2"
DEST = pathlib.Path("/models/dflash2-qwen38")
DEST.mkdir(parents=True, exist_ok=True)

api = f"https://huggingface.co/api/models/{REPO}"
meta = json.load(urllib.request.urlopen(api, timeout=60))
files = [s["rfilename"] for s in meta.get("siblings", [])]
print("repo files:", files)

want = [f for f in files if f.endswith((".json", ".safetensors", ".txt", ".model"))
        and not f.startswith(("assets/", "patches/"))]
for f in want:
    dst = DEST / f
    if dst.exists() and dst.stat().st_size > 0:
        print(f"skip {f} (exists)")
        continue
    url = f"https://huggingface.co/{REPO}/resolve/main/{f}"
    print(f"downloading {f} ...", flush=True)
    urllib.request.urlretrieve(url, dst)
    print(f"  {dst.stat().st_size/1e6:.1f} MB", flush=True)
print("DONE", sorted(p.name for p in DEST.iterdir()))
