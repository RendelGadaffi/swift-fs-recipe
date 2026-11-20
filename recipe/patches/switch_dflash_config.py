import json, pathlib, re

p = pathlib.Path("/home/rendel/serve-flashstates.sh")
s = p.read_text()
mounts = re.findall(r"-v\s+([^\s\\]+)", s)
print("MOUNTS:", mounts)
m = re.search(r"'(\{\"method\":\"mtp\".*?\})'", s)
assert m, "spec anchor"
old = json.loads(m.group(1))
print("OLD SPEC:", json.dumps(old))
new = {
    "method": "dflash",
    "model": "/models/dflash2-qwen38",
    "num_speculative_tokens": 3,
    "rejection_sample_method": "block",
    "draft_sample_method": "probabilistic",
    "truncate_acceptance_at_stop": True,
    "disable_eagle_block_drop": True,
}
# if /models is not mounted wholesale, mount the draft dir and use /dflash2
if not any(x.startswith("/models:") or x == "/models" for x in mounts):
    if "-v /models/dflash2-qwen38:/dflash2:ro" not in s:
        # insert after the first -v mount line
        first = re.search(r"^(\s*)-v\s+[^\n]+\n", s, re.M)
        assert first
        s = s[:first.end()] + first.group(1) + "-v /models/dflash2-qwen38:/dflash2:ro \\\n" + s[first.end():]
    new["model"] = "/dflash2"
s = s.replace(m.group(1), json.dumps(new, separators=(",", ":")))
p.write_text(s)
print("NEW SPEC:", json.dumps(new))
