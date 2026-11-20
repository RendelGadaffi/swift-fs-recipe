#!/usr/bin/env python3
"""P-13: port the P-11 context-aware draft head to the DFlash2 path.

APPLY mode only. Target tree: the FlashStates fork serve tree on the DGX
Spark (same ROOT as P-11). Backups: per-file .bak-20261120-dvdf (written
once, never overwritten). Every edit is a rep() with an anchor-count
assert against the REAL fork snapshot code (anchors quoted below);
finishes with an ast.parse + py_compile sweep.

Prereqs (asserted, not installed): P-11 applied incl. the final/ kernel-drift
modules (draft_vocab.py with forced Triton fp8 kernel, 19-arg fp4 marlin call
site, marlin workspace), P-11 config fields + MTP hooks intact. P-12 dflash
capture/enablement already live (counting 114 tok/s at k=7).

What changes (MTP path untouched):
  A. config/vllm.py  _verify_draft_token_map: method gate 'mtp' -> ('mtp',
     'dflash'); MRV2 + dynamic-rows-TP1 requirements kept verbatim.
  B. gpu/spec_decode/dflash/utils.py  load_dflash_model: after lm_head
     sharing, build DraftVocab on the drafter + load_draft_token_map —
     verbatim mirror of the load_eagle_model hook (eagle/utils.py:147-158).
  C. models/qwen3_dflash2.py  DFlash2Qwen3ForCausalLM.__init__: stash the
     single-request block width k and the target checkpoint path.
  D. models/qwen3_dflash2.py  token-map branch where the drafter's logits
     are actually computed + compute_logits rows==1 branch +
     draft_token_map_head() BF16-copy hook.

ANCHOR ADAPTATIONS (snapshot reality vs the MTP pattern):
  * The DFlash2 head call is NOT compute_logits: DFlash2Speculator.
    _generate_draft (gpu/spec_decode/dflash2/speculator.py:226-228) calls
    model.compute_candidates(hidden_states.flatten(0, 1)), which runs
    candidate_logits_processor.get_top_k_tokens(self.lm_head, ...)
    (qwen3_dflash2.py:408-413) — that is the ~5 ms/block bf16 full-vocab
    GEMM. The token-map branch therefore goes into compute_candidates.
  * MTP's 0014 gate is rows==1 because MTP calls the head once per step
    per request. DFlash2 flattens (num_reqs, k) mask rows into ONE call
    (speculator.py:222-228: num_sample = num_reqs * num_speculative_steps),
    so single-request decode is rows == k, not rows == 1. Gate adapted to
    (rows == 1 or rows == k); batches >= 2 requests keep the shared bf16
    head. A literal rows==1 branch is ALSO added to compute_logits for
    generic callers (dormant on the DFlash2 speculator path).
  * Activation is config-driven (draft_token_map field), so the hooks are
    plain class methods / loader code — no env-gated monkeypatch like
    mtp.py's VLLM_MTP_DRAFT_VOCAB block. Without the config fields the
    loader never builds draft_vocab and every branch falls through to the
    stock shared-head path (dormant code, instant rollback).
"""
import ast
import pathlib
import py_compile

ROOT = pathlib.Path("/home/rendel/flashstates-research/work/serve_tree/vllm")
BAK = ".bak-20261120-dvdf"
MARK = "P-13"


def rd(rel):
    return (ROOT / rel).read_text()


def wr(rel, s):
    p = ROOT / rel
    bak = pathlib.Path(str(p) + BAK)
    if not bak.exists():
        bak.write_text(p.read_text())
    p.write_text(s)


def rep(s, old, new, n=1, tag=""):
    c = s.count(old)
    assert c == n, f"[{tag}] anchor count {c} != {n}: {old[:80]!r}"
    return s.replace(old, new)


# ---------------------------------------------------------------- preflight
# P-11 final modules must be baked (PROVENANCE.md P-11: three kernel-drift
# fixes). Markers taken from recipe/patches/final/ verbatim.
dv_path = ROOT / "model_executor/layers/draft_vocab.py"
assert dv_path.exists(), "P-11 missing: run P-11_port_context_head.py first"
assert "force_kernel=TritonFP8ScaledMMLinearKernel" in dv_path.read_text(), (
    "draft_vocab.py is not the final/ version (Humming-import drift fix missing)"
)
assert "is_k_full=True" in rd(
    "model_executor/layers/quantization/utils/marlin_utils_fp4.py"
), "fp4 marlin 19-arg call-site fix missing (P-11 final/marlin_utils_fp4.py)"
assert "_marlin_workspace" in rd("model_executor/kernels/linear/nvfp4/marlin.py"), (
    "nvfp4 marlin workspace fix missing (P-11 final/nvfp4_marlin_kernel.py)"
)
# P-11 config fields + MTP integration must already exist and stay untouched.
assert "    draft_token_map: str | None = None" in rd("config/speculative.py"), (
    "P-11 config fields missing"
)
assert "load_draft_token_map(eagle_model, vllm_config)" in rd(
    "v1/worker/gpu/spec_decode/eagle/utils.py"
), "P-11 MTP load hook missing"
assert "Qwen3_8FlashNextMTP.draft_token_map_head = _dv_token_map_head" in rd(
    "models/qwen3_8_flash_next/nvidia/mtp.py"
), "P-11 MTP head hook missing"
# Idempotence guard: refuse to double-apply.
for rel in (
    "config/vllm.py",
    "v1/worker/gpu/spec_decode/dflash/utils.py",
    "model_executor/models/qwen3_dflash2.py",
):
    assert MARK not in rd(rel), f"{rel} already carries {MARK} — not re-applying"
print("preflight OK: P-11 final modules + MTP hooks present, targets clean")

# ------------------------------------------------------- A. config validator
# Anchor (config/vllm.py:1079-1081, inside _verify_draft_token_map):
#         error = None
#         if spec.method != "mtp":
#             error = f"requires method 'mtp', got {spec.method!r}"
#         elif not self.use_v2_model_runner:
# The MRV2 elif and the dynamic-rows TP>1 elif below stay verbatim.
s = rd("config/vllm.py")
s = rep(
    s,
    '''        if spec.method != "mtp":
            error = f"requires method 'mtp', got {spec.method!r}"''',
    '''        # P-13: the DFlash2 drafter (method 'dflash') joins 'mtp'; the
        # MRV2 and dynamic-rows-TP1 requirements below are unchanged.
        if spec.method not in ("mtp", "dflash"):
            error = f"requires method 'mtp' or 'dflash', got {spec.method!r}"''',
    tag="A-validator",
)
wr("config/vllm.py", s)
print("A validator: draft_token_map now accepts method 'dflash' (MRV2+TP1 kept)")

# ---------------------------------------------------------- B. dflash loader
# Anchor (gpu/spec_decode/dflash/utils.py:75, tail of load_dflash_model,
# right after the lm_head-sharing block ending line 73
# 'dflash_model.lm_head = target_lm_head'):
#     return dflash_model
# Replacement mirrors eagle/utils.py:147-158 (load_eagle_model) verbatim,
# with eagle_model -> dflash_model.
s = rd("v1/worker/gpu/spec_decode/dflash/utils.py")
s = rep(
    s,
    "    return dflash_model",
    '''    # P-13: only now does the drafter hold the lm_head it drafts with.
    # Mirrors the load_eagle_model hook in gpu/spec_decode/eagle/utils.py.
    if speculative_config.draft_token_map is not None:
        from vllm.model_executor.layers.draft_vocab import (
            DraftVocab,
            load_draft_token_map,
        )

        if getattr(dflash_model, "draft_vocab", None) is None:
            lp = dflash_model.logits_processor
            vocab = int(getattr(lp, "org_vocab_size", 0) or lp.vocab_size)
            dflash_model.draft_vocab = DraftVocab(lp, vocab)
        load_draft_token_map(dflash_model, vllm_config)

    return dflash_model''',
    tag="B-loadhook",
)
wr("v1/worker/gpu/spec_decode/dflash/utils.py", s)
print("B loader: DraftVocab + load_draft_token_map after lm_head sharing")

# ------------------------------------------------- C. qwen3_dflash2.py init
# Anchor (qwen3_dflash2.py:402-406, DFlash2Qwen3ForCausalLM.__init__):
#         self.candidate_logits_processor = LogitsProcessor(
#             vllm_config.model_config.get_vocab_size(),
#             scale=float(draft_config.get("output_multiplier", 1.0)),
#             soft_cap=softcap if softcap > 0 else None,
#         )
s = rd("model_executor/models/qwen3_dflash2.py")
s = rep(
    s,
    '''        self.candidate_logits_processor = LogitsProcessor(
            vllm_config.model_config.get_vocab_size(),
            scale=float(draft_config.get("output_multiplier", 1.0)),
            soft_cap=softcap if softcap > 0 else None,
        )''',
    '''        self.candidate_logits_processor = LogitsProcessor(
            vllm_config.model_config.get_vocab_size(),
            scale=float(draft_config.get("output_multiplier", 1.0)),
            soft_cap=softcap if softcap > 0 else None,
        )
        # P-13: single-request block width for the token-map gate. DFlash2
        # flattens (num_reqs, k) mask rows into ONE head call, so batch==1
        # reads rows == k here (MTP's per-step head sees rows == 1 instead).
        self._dv_block_rows = int(
            getattr(vllm_config.speculative_config, "num_speculative_tokens", 0)
            or 0
        )
        # P-13: target checkpoint path for the draft_token_map_head BF16
        # rebuild (vllm_config.model_config is the TARGET's config here).
        self._dv_target_ckpt = vllm_config.model_config.model''',
    tag="C-init",
)
print("C init: block width + target ckpt path stashed")

# ------------------------------------------- D. qwen3_dflash2.py head branch
# Anchor (qwen3_dflash2.py:408-413 — the drafter's actual logits call):
#     def compute_candidates(
#         self, hidden_states: torch.Tensor
#     ) -> tuple[torch.Tensor, torch.Tensor]:
#         return self.candidate_logits_processor.get_top_k_tokens(
#             self.lm_head, hidden_states, self.model.candidate_selector.top_k
#         )
# get_top_k_tokens (fork logits_processor.py) returns (global ids, float32
# values) with scale/soft cap applied to the k SELECTED values only (both
# monotonic -> selection unchanged); _dv_candidate_top_k mirrors that tail.
D_NEW = '''    def compute_candidates(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # P-13 context-aware draft head: the stock call below is the
        # ~5 ms/block bf16 full-vocab GEMM (248320 rows) this port cuts to
        # ~0.5 ms via DraftVocab (32,768 listed NVFP4 rows + 16,384 per-row
        # dynamic rows, exact logits, scatter to full vocab).
        # Gate adapted from the P-11/0014 rows==1 MTP gate: DFlash2 batches
        # all k mask-token rows of a request into one call, so single-request
        # decode is rows == k (_dv_block_rows), not rows == 1. Batches >= 2
        # requests keep the shared bf16 head. The branch is shape-static per
        # captured cudagraph batch size (rows = num_reqs * k is fixed per
        # graph), so each graph bakes its own branch.
        dv = getattr(self, "draft_vocab", None)
        rows = hidden_states.shape[0]
        if (
            dv is not None
            and dv.token_ids is not None
            and (rows == 1 or rows == self._dv_block_rows)
        ):
            return self._dv_candidate_top_k(dv, hidden_states)
        return self.candidate_logits_processor.get_top_k_tokens(
            self.lm_head, hidden_states, self.model.candidate_selector.top_k
        )

    def _dv_candidate_top_k(
        self, dv, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Top-k over the token-map rows. Mirrors the tail of
        LogitsProcessor.get_top_k_tokens: dv scatters to global target ids,
        values become float32, and the candidate processor's scale/soft cap
        are applied to the k selected values only (monotonic -> same
        selection as the full-vocab head)."""
        logits = dv.compute_logits(self.lm_head, hidden_states)
        values, ids = torch.topk(
            logits, self.model.candidate_selector.top_k, dim=-1
        )
        values = values.float()
        lp = self.candidate_logits_processor
        if lp.scale != 1.0:
            values = values * lp.scale
        if lp.soft_cap is not None:
            values = torch.tanh(values / lp.soft_cap) * lp.soft_cap
        return ids, values

    def compute_logits(
        self, hidden_states: torch.Tensor
    ) -> torch.Tensor | None:
        # P-13: literal 0014 rows==1 gate for generic compute_logits callers
        # (the DFlash2 speculator drafts via compute_candidates, not this).
        # Multi-row prefill/batch calls keep the shared bf16 head via super()
        # (DFlashQwen3ForCausalLM.compute_logits, qwen3_dflash.py:801-816).
        dv = getattr(self, "draft_vocab", None)
        if (
            dv is not None
            and dv.token_ids is not None
            and hidden_states.shape[0] == 1
        ):
            return dv.compute_logits(self.lm_head, hidden_states)
        return super().compute_logits(hidden_states)

    def draft_token_map_head(self):
        """Unquantized full-vocab head for draft_token_map row extraction
        (ports mtp.py's _dv_token_map_head, mtp.py:599-620). Dense bf16
        shared head: return it directly. Quantized shared head: rebuild a
        BF16 copy — first from the target checkpoint's bf16 lm_head.weight
        shard (the Swift build ships bf16 rows even when quantization_config
        declares lm_head, PROVENANCE P-09), else via mtp.py's tested
        _dv_gptq_rows GPTQ reader."""
        head = self.lm_head
        w = getattr(head, "weight", None)
        # Hardened vs the mtp.py reference: also require a floating-point
        # weight so a 2-dim packed int weight can never pass as dense.
        if w is not None and w.dim() == 2 and w.dtype.is_floating_point:
            return head
        import json as _json
        import os as _os
        from safetensors import safe_open as _safe_open

        from vllm.model_executor.layers.vocab_parallel_embedding import (
            ParallelLMHead,
        )

        vocab = int(getattr(self.logits_processor, "org_vocab_size", 0)
                    or self.logits_processor.vocab_size)
        ckpt = self._dv_target_ckpt
        wm = _json.load(
            open(_os.path.join(ckpt, "model.safetensors.index.json"))
        )["weight_map"]
        dev = next(head.parameters()).device
        if "lm_head.weight" in wm:
            with _safe_open(
                _os.path.join(ckpt, wm["lm_head.weight"]), "pt", device="cpu"
            ) as sf:
                wk = sf.get_tensor("lm_head.weight")
            in_f = wk.shape[1]
            wk = wk.to(dev, torch.bfloat16)
        else:
            from vllm.model_executor.models.qwen3_8_flash_next.nvidia.mtp import (
                _dv_gptq_rows,
            )

            rows, out_f, in_f, _ = _dv_gptq_rows()
            chunk = 16384
            wk = torch.cat(
                [rows(list(range(i, min(i + chunk, out_f))))
                 for i in range(0, out_f, chunk)]
            ).contiguous().to(dev)
        r = ParallelLMHead(vocab, in_f, params_dtype=torch.bfloat16,
                           prefix="dflash2.draft_token_map_rows", disable_tp=True)
        r.weight = torch.nn.Parameter(wk, requires_grad=False)
        return r'''
s = rep(
    s,
    '''    def compute_candidates(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.candidate_logits_processor.get_top_k_tokens(
            self.lm_head, hidden_states, self.model.candidate_selector.top_k
        )''',
    D_NEW,
    tag="D-headbranch",
)
wr("model_executor/models/qwen3_dflash2.py", s)
print("D qwen3_dflash2.py: compute_candidates gate + rows==1 compute_logits "
      "+ draft_token_map_head hook")

# ------------------------------------------------------------- compile sweep
touched = [
    "config/vllm.py",
    "v1/worker/gpu/spec_decode/dflash/utils.py",
    "model_executor/models/qwen3_dflash2.py",
]
for rel in touched + ["model_executor/layers/draft_vocab.py"]:
    p = ROOT / rel
    ast.parse(p.read_text())
    py_compile.compile(str(p), doraise=True)
print("ALL COMPILE OK:", len(touched), "files edited (+draft_vocab.py parsed)")
print("P-13 APPLIED: DFlash2 context head (config-gated; MTP path untouched)")
print("Next: add the 4 draft_token_map* fields to serve-flashstates-dflash.sh")
print("      spec JSON — see p13-plan.md (rollback = remove the fields).")