import ast
import pathlib
import py_compile

p = pathlib.Path(
    "/home/rendel/flashstates-research/work/serve_tree/vllm/v1/kv_cache_interface.py")
s = p.read_text()
orig = s
bak = pathlib.Path(str(p) + ".bak-20261119-sbs")
if not bak.exists():
    bak.write_text(orig)


def rep(old, new, count=1):
    global s
    assert s.count(old) == count, f"pattern count {s.count(old)} != {count}: {old[:120]!r}"
    s = s.replace(old, new)


# 1. base KVCacheSpec.storage_block_size (iter6d semantics: block_size)
rep("""    @property
    def prefix_replay_tokens(self) -> int:
        \"\"\"DeepSeek-V4.1 only: bounded replay. Currently only for DSV41 SWA.\"\"\"
        return 0
""",
    """    @property
    def prefix_replay_tokens(self) -> int:
        \"\"\"DeepSeek-V4.1 only: bounded replay. Currently only for DSV41 SWA.\"\"\"
        return 0

    @property
    def storage_block_size(self) -> int:
        # qwen38-flash-dgx: DGX model code (qsa_cache.py) reads this; the
        # v0.33.0 base spec lacked it. Mirrors production KVCacheSpec.
        return self.block_size
""")

# 2. MLAAttentionSpec: keep compress_ratio readable after the fold, and
#    override storage_block_size = block_size // compress_ratio (iter6d).
rep("""            object.__setattr__(self, "tokens_per_state", compress_ratio)
        super().__post_init__()
        _apply_alignment_padding(self)

    @classmethod
    def merge(cls, specs: list[Self]) -> Self:
        assert all(isinstance(spec, MLAAttentionSpec) for spec in specs), (
""",
    """            object.__setattr__(self, "tokens_per_state", compress_ratio)
        super().__post_init__()
        _apply_alignment_padding(self)
        # qwen38-flash-dgx: DGX model code reads spec.compress_ratio back
        # (qsa_cache.py). The pop above leaves the class default (1), which
        # would silently zero out the compression. Re-sync the field with the
        # folded tokens_per_state; replace() re-runs this fold idempotently.
        if self.tokens_per_state >= 1:
            object.__setattr__(
                self, "compress_ratio", int(self.tokens_per_state)
            )

    @property
    def storage_block_size(self) -> int:
        # qwen38-flash-dgx: production MLAAttentionSpec returns
        # block_size // compress_ratio; tokens_per_state carries that ratio.
        return self.block_size // max(1, int(self.tokens_per_state))

    @classmethod
    def merge(cls, specs: list[Self]) -> Self:
        assert all(isinstance(spec, MLAAttentionSpec) for spec in specs), (
""")

# 3. SlidingWindowMLASpec: same override (iter6d parity).
rep("""    def __post_init__(self):
        assert self.model_version in (None, "deepseek_v4"), (
            f"Unsupported model version: {self.model_version}"
        )
        super().__post_init__()
        _apply_alignment_padding(self)

    @property
    def prefix_cacheable(self) -> bool:
        return not self.bounded_replay
""",
    """    def __post_init__(self):
        assert self.model_version in (None, "deepseek_v4"), (
            f"Unsupported model version: {self.model_version}"
        )
        super().__post_init__()
        _apply_alignment_padding(self)

    @property
    def storage_block_size(self) -> int:
        # qwen38-flash-dgx: production SlidingWindowMLASpec returns
        # block_size // compress_ratio.
        return self.block_size // max(1, int(self.tokens_per_state))

    @property
    def prefix_cacheable(self) -> bool:
        return not self.bounded_replay
""")

p.write_text(s)
ast.parse(s)
py_compile.compile(str(p), doraise=True)
print("KV SPEC FIX OK")
