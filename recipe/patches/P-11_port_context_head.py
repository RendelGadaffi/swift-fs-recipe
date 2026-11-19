#!/usr/bin/env python3
"""P-11: port recipe patch 0011 (context-aware sparse lm-head, vllm#59740)
+ 0014 per-batch head gate. Lossless: target verifies with full vocab;
the draft head only restricts proposals. NVFP4 rows variant (all kernel
helpers verified present in the fork). APPLY mode only; backups .bak-20261119-dv.
"""
import ast
import pathlib
import py_compile
import shutil
import sys

ROOT = pathlib.Path("/home/rendel/flashstates-research/work/serve_tree/vllm")
NEW = pathlib.Path("/tmp/draft_vocab_new.py")


def rd(rel):
    return (ROOT / rel).read_text()


def wr(rel, s):
    p = ROOT / rel
    bak = pathlib.Path(str(p) + ".bak-20261119-dv")
    if not bak.exists():
        bak.write_text(p.read_text())
    p.write_text(s)


def rep(s, old, new, n=1, tag=""):
    c = s.count(old)
    assert c == n, f"[{tag}] anchor count {c} != {n}: {old[:80]!r}"
    return s.replace(old, new)


# A. new module (verbatim from recipe patch 0011, extracted 649 lines)
dst = ROOT / "model_executor/layers/draft_vocab.py"
assert not dst.exists(), "draft_vocab.py already exists"
shutil.copy(NEW, dst)
ast.parse(dst.read_text())
print("A draft_vocab.py installed (649 lines)")

# B. config fields
s = rd("config/speculative.py")
s = rep(
    s,
    "    draft_confidence_threshold: float | None = Field(default=None, gt=0.0, le=1.0)",
    '''    draft_token_map: str | None = None
    """Path to a JSON list (or SGLang .pt) of target token ids the drafter's
    shared lm_head is restricted to; EOS ids are always added."""

    draft_token_map_dynamic_rows: int = Field(default=0, ge=0)
    """Rows outside draft_token_map picked per draft token by a low-rank
    scorer, with exact logits (context-aware sparse head)."""

    draft_token_map_dynamic_rank: int = Field(default=256, ge=1)
    """Rank of the lm_head SVD projection used to score dynamic rows."""

    draft_token_map_quantization: Literal["fp8", "nvfp4"] | None = None
    """Weight-only quantization of listed+dynamic rows; the scorer stays fp8."""

    draft_confidence_threshold: float | None = Field(default=None, gt=0.0, le=1.0)''',
    tag="B-fields",
)
wr("config/speculative.py", s)
print("B config fields added")

# C. validator + call
s = rd("config/vllm.py")
VALIDATOR = '''    def _verify_draft_token_map(self) -> None:
        spec = self.speculative_config
        if spec is None or spec.draft_token_map is None:
            if spec is not None and (
                spec.draft_token_map_dynamic_rows > 0
                or spec.draft_token_map_quantization is not None
            ):
                raise ValueError(
                    "draft_token_map_dynamic_rows/quantization need draft_token_map."
                )
            return
        error = None
        if spec.method != "mtp":
            error = f"requires method 'mtp', got {spec.method!r}"
        elif not self.use_v2_model_runner:
            error = "requires Model Runner V2"
        elif (
            spec.draft_token_map_dynamic_rows > 0
            and self.parallel_config.tensor_parallel_size > 1
        ):
            error = "dynamic rows do not support tensor parallelism yet"
        if error:
            raise ValueError(f"draft_token_map {error}.")

    def _verify_draft_confidence_threshold(self) -> None:'''
s = rep(s, "    def _verify_draft_confidence_threshold(self) -> None:", VALIDATOR, tag="C-method")
s = rep(
    s,
    "        self._verify_draft_confidence_threshold()",
    "        self._verify_draft_confidence_threshold()\n        self._verify_draft_token_map()",
    tag="C-call",
)
wr("config/vllm.py", s)
print("C validator added + called")

# D. mtp.py: token-map branch (0014 batch gate) + BF16-copy hook
s = rd("models/qwen3_8_flash_next/nvidia/mtp.py")
s = rep(
    s,
    '''def _dv_compute_logits(self, hidden_states: torch.Tensor, spec_step_idx: int = 0):
    st = getattr(self, "_dv_state", None)''',
    '''def _dv_compute_logits(self, hidden_states: torch.Tensor, spec_step_idx: int = 0):
    # 0011 context-aware head for single-token decode steps; 0014 gate: larger
    # batches (and multi-token prefill drafting) keep the cheap int4 slice.
    dv = getattr(self, "draft_vocab", None)
    if dv is not None and dv.token_ids is not None and hidden_states.shape[0] == 1:
        return dv.compute_logits(self.lm_head, hidden_states)
    st = getattr(self, "_dv_state", None)''',
    tag="D-branch",
)
HOOK = '''

def _dv_token_map_head(self):
    """Unquantized full-vocab head for draft_token_map row extraction.

    Dense bf16 shared head: return it directly. Quantized shared head: rebuild
    BF16 rows from the checkpoint packing via the tested _dv_gptq_rows reader.
    """
    head = self.lm_head
    w = getattr(head, "weight", None)
    if w is not None and w.dim() == 2:
        return head
    from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead

    rows, out_f, in_f, _ = _dv_gptq_rows()
    vocab = int(getattr(self.logits_processor, "org_vocab_size", 0)
                or self.logits_processor.vocab_size)
    wk = torch.cat([rows(list(range(i, min(i + _DV_CHUNK, out_f))))
                    for i in range(0, out_f, _DV_CHUNK)]).contiguous()
    dev = next(head.parameters()).device
    r = ParallelLMHead(vocab, in_f, params_dtype=torch.bfloat16,
                       prefix="mtp.draft_token_map_rows", disable_tp=True)
    r.weight = torch.nn.Parameter(wk.to(dev), requires_grad=False)
    return r

'''
s = rep(
    s,
    '''if _dv_os.environ.get("VLLM_MTP_DRAFT_VOCAB") or _dv_os.environ.get("VLLM_MTP_DRAFT_HEAD"):
    Qwen3_8FlashNextMTP.compute_logits = _dv_compute_logits  # type: ignore[method-assign]''',
    HOOK
    + '''if _dv_os.environ.get("VLLM_MTP_DRAFT_VOCAB") or _dv_os.environ.get("VLLM_MTP_DRAFT_HEAD"):
    Qwen3_8FlashNextMTP.compute_logits = _dv_compute_logits  # type: ignore[method-assign]
    Qwen3_8FlashNextMTP.draft_token_map_head = _dv_token_map_head  # type: ignore[method-assign]''',
    tag="D-hook",
)
wr("models/qwen3_8_flash_next/nvidia/mtp.py", s)
print("D mtp.py hooked (branch + head hook)")

# E. load hook in load_eagle_model (after head binding + buffer sharing)
s = rd("v1/worker/gpu/spec_decode/eagle/utils.py")
s = rep(
    s,
    "    return eagle_model",
    '''    # Only now does the drafter hold the lm_head it drafts with.
    if speculative_config.draft_token_map is not None:
        from vllm.model_executor.layers.draft_vocab import (
            DraftVocab,
            load_draft_token_map,
        )

        if getattr(eagle_model, "draft_vocab", None) is None:
            lp = eagle_model.logits_processor
            vocab = int(getattr(lp, "org_vocab_size", 0) or lp.vocab_size)
            eagle_model.draft_vocab = DraftVocab(lp, vocab)
        load_draft_token_map(eagle_model, vllm_config)

    return eagle_model''',
    tag="E-loadhook",
)
wr("v1/worker/gpu/spec_decode/eagle/utils.py", s)
print("E load hook added")

touched = [
    "model_executor/layers/draft_vocab.py",
    "config/speculative.py",
    "config/vllm.py",
    "models/qwen3_8_flash_next/nvidia/mtp.py",
    "v1/worker/gpu/spec_decode/eagle/utils.py",
]
for rel in touched:
    p = ROOT / rel
    ast.parse(p.read_text())
    py_compile.compile(str(p), doraise=True)
print("ALL COMPILE OK:", len(touched), "files")
print("P-11 APPLIED: context-aware NVFP4 head + 0014 batch gate")
