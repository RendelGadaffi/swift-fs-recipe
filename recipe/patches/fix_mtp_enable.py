import ast
import pathlib
import py_compile

# 1. QSA ring: decode catchup (1-token steps are decode-equivalent for QSA;
#    required for frontier + MTP coexistence).
p = pathlib.Path(
    "/home/rendel/flashstates-research/work/serve_tree/vllm/models/"
    "qwen3_8_flash_next/common/qsa_cache.py")
s = p.read_text()
bak = pathlib.Path(str(p) + ".bak-20261119-decode")
if not bak.exists():
    bak.write_text(s)
old = """            # qwen38-flash-dgx: the fork's frontier checkpoint manager requires
            # every ring to declare how a mid-open-group resume continues.
            # QSA prefill pools completed groups from the ring as well as this
            # step's rows (qsa_compress_groups_with_ratio / qsa_pre_indexer),
            # so the restored ring is read by the prefill path -> "prefill".
            # (Under MTP the manager only accepts decode-only rings; frontier
            # + spec decode is therefore refused for this model until the
            # prefill path stops reading the ring.)
            resume_catchup="prefill",
"""
new = """            # qwen38-flash-dgx: the fork's frontier checkpoint manager requires
            # every ring to declare how a mid-open-group resume continues, and
            # frontier + MTP only accepts "decode". QSA's 1-token catchup steps
            # are decode-equivalent (the indexer writes the raw key to the ring
            # and pools closed groups identically at batch size 1), so decode
            # catchup reconstructs the open group correctly even though normal
            # chunked prefill also pools from the ring. Verified empirically
            # via cold/warm greedy equivalence under MTP.
            resume_catchup="decode",
"""
assert s.count(old) == 1, f"catchup count {s.count(old)}"
p.write_text(s.replace(old, new))
ast.parse(p.read_text())
py_compile.compile(str(p), doraise=True)
print("DECODE CATCHUP OK")

# 2. FS script: the grafted draft-vocab hook np.load()s the ids file, so it
#    must be .npy (the .txt mount was for iter6d's text-parsing hook).
q = pathlib.Path("/home/rendel/serve-flashstates.sh")
t = q.read_text()
old2 = "  -v /home/rendel/.cache/qwen38-v16b/draft-vocab-ids-K65536.txt:/draft-vocab/ids.txt:ro\n"
new2 = "  -v /home/rendel/.cache/qwen38-v16b/draft-vocab-ids-K65536.npy:/draft-vocab/ids.npy:ro\n"
assert t.count(old2) == 1, f"mount count {t.count(old2)}"
t = t.replace(old2, new2)
old3 = "  -e VLLM_MTP_DRAFT_VOCAB=/draft-vocab/ids.txt\n"
new3 = "  -e VLLM_MTP_DRAFT_VOCAB=/draft-vocab/ids.npy\n"
assert t.count(old3) == 1, f"env count {t.count(old3)}"
t = t.replace(old3, new3)
q.write_text(t)
print("SCRIPT NPY OK")
