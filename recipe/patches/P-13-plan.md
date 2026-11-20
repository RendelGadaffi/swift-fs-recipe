# P-13 — DFlash2 context-aware draft head: apply / launch / gate / rollback

Port script: `p13_dflash_contexthead.py` (APPLY mode, per-file
`.bak-20261120-dvdf` backups, rep() anchor-count asserts, ast.parse +
py_compile sweep). Run on the box against the same tree as P-11:
`/home/rendel/flashstates-research/work/serve_tree/vllm`.

Goal: cut the DFlash2 drafter's ~5 ms/block bf16 full-vocab head (248,320
rows, shared with target) to ~0.5 ms via the proven P-11 DraftVocab
(32,768 static NVFP4 rows + 16,384 per-token dynamic rows, rank-256 fp8
Triton scorer, exact logits, scatter to full vocab). Counting 114 → ~120+
tok/s at k=7. Lossless: the target verifies every emitted token with the
full-vocab bf16 head; the map only restricts proposals.

## What the script edits (MTP path untouched)

| file | edit |
|---|---|
| `config/vllm.py` | `_verify_draft_token_map`: `method != "mtp"` → `method not in ("mtp", "dflash")`. MRV2 requirement + dynamic-rows TP1 gate kept verbatim. |
| `v1/worker/gpu/spec_decode/dflash/utils.py` | `load_dflash_model`: after lm_head sharing, build `DraftVocab(lp, vocab)` on the drafter + `load_draft_token_map` — verbatim mirror of the `load_eagle_model` hook (`eagle/utils.py:147-158`). |
| `models/qwen3_dflash2.py` | `__init__`: stash `_dv_block_rows` (=k) + `_dv_target_ckpt`. `compute_candidates`: token-map branch (the real head call). `compute_logits`: literal rows==1 branch for generic callers. `draft_token_map_head()`: dense-bf16 passthrough else BF16 rebuild (bf16 shard first, mtp `_dv_gptq_rows` fallback). |

Prereqs asserted by the script (fail fast, not installed): P-11 applied
with the `final/` kernel-drift modules (forced Triton fp8 kernel marker,
`is_k_full=True` fp4-marlin call site, `_marlin_workspace`), P-11 config
fields, P-11 MTP hooks intact; targets carry no `P-13` marker (no
double-apply). P-12 capture/enablement already live.

### Anchor adaptations (snapshot reality vs the MTP pattern)

1. **Head call site.** DFlash2 does not draft through `compute_logits`.
   `DFlash2Speculator._generate_draft` (`dflash2/speculator.py:226-228`)
   calls `model.compute_candidates(hidden_states.flatten(0,1))` →
   `candidate_logits_processor.get_top_k_tokens(self.lm_head, …)`
   (`qwen3_dflash2.py:408-413`). That is the ~5 ms GEMM; the branch goes
   there. A literal rows==1 `compute_logits` override is added too
   (dormant on the DFlash2 speculator path, covers generic callers).
2. **Gate semantics.** MTP's 0014 gate is `rows == 1` (one head call per
   step per request). DFlash2 flattens `(num_reqs, k)` mask rows into ONE
   call (`num_sample = num_reqs * num_speculative_steps`), so
   single-request decode is `rows == k`. Gate: `rows == 1 or rows == k`
   (`_dv_block_rows` from `speculative_config.num_speculative_tokens`).
   Batches ≥ 2 requests (rows ≥ 2k) keep the shared bf16 head.
3. **Top-k tail.** `get_top_k_tokens` applies scale/soft cap to the k
   *selected* values only (monotonic → same selection). `_dv_candidate_top_k`
   mirrors that: `dv.compute_logits` (full-vocab scatter, -inf outside the
   map) → `torch.topk` → `.float()` → candidate-lp `scale`/`soft_cap`.
   DraftVocab is built on the drafter's base `logits_processor` (as in the
   eagle hook), NOT the candidate one — `load_token_map` requires
   `lp.scale == 1.0` / `soft_cap is None`, and `output_multiplier` /
   `final_logit_softcapping` belong to the candidate processor.
4. **Activation.** Config-driven (`draft_token_map` set), so hooks are
   plain methods/loader code — no env-gated monkeypatch like mtp.py.
   Without the fields, nothing is constructed and every branch falls
   through to stock code.

## Config JSON delta — `serve-flashstates-dflash.sh`

Only the `SPEC=1` spec JSON changes (line 60). Before:

```json
{"method":"dflash","model":"/dflash2","num_speculative_tokens":7,"rejection_sample_method":"block","draft_sample_method":"probabilistic","truncate_acceptance_at_stop":true,"disable_eagle_block_drop":true}
```

After (4 fields appended; map file already on box, mounted via `/model`):

```json
{"method":"dflash","model":"/dflash2","num_speculative_tokens":7,"rejection_sample_method":"block","draft_sample_method":"probabilistic","truncate_acceptance_at_stop":true,"disable_eagle_block_drop":true,"draft_token_map":"/model/draft-token-map-32k.json","draft_token_map_dynamic_rows":16384,"draft_token_map_dynamic_rank":256,"draft_token_map_quantization":"nvfp4"}
```

Same values as the proven MTP config (P-11): ids 0..32765 + EOS → 32,768
rows. Optional cleanup: the launcher's leftover `VLLM_MTP_DRAFT_VOCAB` /
`VLLM_MTP_DRAFT_HEAD` envs are inert in dflash mode (MTP class never
instantiated); removing them is cosmetic. Do NOT touch
`serve-flashstates.sh` (MTP boot default).

## Launch / gate / bench protocol

1. **Apply + bake.** `python3 p13_dflash_contexthead.py` on the box;
   `ast.parse` + `compileall` the tree; rebuild `Dockerfile.fs`;
   md5-verify the 3 edited files INSIDE the image at the exact COPY
   destinations (source-tree checks prove nothing).
2. **CPU dry-run first** (own container, `--entrypoint bash`,
   `VLLM_TARGET_DEVICE=cpu`, no `-p`, no GPU): reproduces config/validator
   errors in ~60 s with zero swift-prod impact. Expect the validator to
   accept `method=dflash` + map fields (MRV2 on, TP1).
3. **Launch.** `SPEC=1 bash serve-flashstates-dflash.sh CONFIRM=1`
   (single-tenant GPU pool: script refuses while swift-prod/nemotron run).
   Poll `GET /v1/models` ≥ 600 s; HTTP 200 is the only success signal.
   On crash: `docker ps -a` + last ~50 log lines before concluding.
4. **Load-time gate (log line).** From `DraftVocab.load_token_map`:
   `Draft vocabulary: 32768 of 248320 tokens plus 16384 dynamic rows per
   draft token, nvfp4 rows.` — absence means the hook never ran (check
   spec JSON / method gate).
5. **Correctness gates.** Arithmetic: 17+25=42. Needles PASS @21,704 and
   @100,904 prompt tokens (GDN rollback without frontier is proven correct
   in this mode, P-12).
6. **Suite ×2, keep the second** (first-batch-after-boot is slow):
   `/tmp/suite.py` on spark → `suite_results.jsonl`; counting, code,
   prose, reason, chat, conc4. Baseline (P-12, k7): counting 114.0
   (acc 7.94/8), code 99.9. **Arithmetic gate for the win:** 114 tok/s ÷
   7.94 ≈ 14.36 blocks/s ≈ 69.7 ms/block; 5 → 0.5 ms head saves 4.5 ms →
   ~65.2 ms/block → ~122 tok/s. Accept counting ≥ 120 with acceptance
   ≥ ~7.9/8; code should not regress. `--per-request-spec-decode-metrics
   detailed` is already on — compare per-position acceptance histograms.
7. **Multilingual probe** (the P-11 keep-reason): Dutch prose + Dutch code
   + Spanish prose. Dynamic rows buy out-of-list recall (P-11: nl prose
   +19%, #67220 recall 64.8→88.6%); English structured acceptance is
   already ~99%, so expect flat there.
8. **A/B discipline.** Same image, config-only toggle (fields in/out).
   If counting regresses or acceptance drops materially, roll back and
   investigate before keeping (P-11 precedent: −2% structured was the
   price of the multilingual win on MTP; here the head is 10× costlier per
   block, so the trade should be net positive).

## Rollback

- **Config rollback (primary):** delete the 4 `draft_token_map*` fields
  from the spec JSON, relaunch. Code stays baked and dormant: the loader
  skips DraftVocab construction, every branch falls through to the stock
  shared-head path, the validator is inert without the field. This is the
  P-11 rollback pattern (`serve-flashstates.sh.bak-pre-dv` analog: keep a
  `.bak-pre-dvdf` copy of the dflash launcher before editing).
- **Source rollback (full):** restore the three `.bak-20261120-dvdf`
  files, rebuild, relaunch. MTP mode never touched either way.

## Risks

1. **Drafter `logits_processor` attrs.** `load_token_map` requires of the
   base lp: `scale == 1.0` (i.e. drafter `config.logit_scale == 1.0`),
   `soft_cap is None`, `head_dtype ∈ (None, weight.dtype)`, and a
   full-vocab unquantized bias-free shared head. Preflight on box: read
   `/dflash2/config.json` (`logit_scale`, `dflash_config.output_multiplier`,
   `final_logit_softcapping`) and `/model/config.json`
   (`quantization_config.lm_head == false` per P-09 → dense bf16 head).
   `output_multiplier`/softcap ≠ defaults are HANDLED (applied to selected
   top-k values); `logit_scale ≠ 1.0` would raise at load — contingency:
   construct DraftVocab on a neutral scale-1 LogitsProcessor (not
   implemented; fail-fast is intentional).
2. **Non-causal prefill rows>1 path.** DFlash2's head call only ever sees
   the k mask rows per request (`sample_indices`); prompt-length rows go
   through `precompute_and_store_context_kv`, which never touches the
   head. The `compute_logits` override keeps the literal rows==1 gate, so
   any generic multi-row caller stays on bf16. `qwen3_dflash.py` (v1) is
   NOT edited. Caveat: serving a dflash-v1 checkpoint WITH the map fields
   would load a DraftVocab that v1 never uses (wasted load work) — don't
   set the fields for v1.
3. **Cudagraph interaction.** `DFlashSpeculator.init_cudagraph_manager`
   uses FULL_DECODE_ONLY when draft attention supports it, else eager
   (PIECEWISE unsupported for dflash) — independent of the target's
   PIECEWISE mode. The branch is shape-static per captured batch size
   (rows = num_reqs×k fixed per graph): the num_reqs=1 graph bakes the
   context head, larger graphs bake bf16; replays dispatch by batch
   descriptor, so no shape-dependent divergence. DraftVocab weights are
   built at load (before capture); Triton kernels JIT during
   warmup/dummy_run, not inside capture; the dv path has no host syncs.
   If capture still fails: the manager already warns and falls back to
   eager; escape hatch `-cc.cudagraph_mode=NONE`. Watch capture logs and
   first-replay acceptance.
4. **NVFP4 approximation.** Listed/dynamic rows are weight-only quantized
   → small logit error vs bf16. Lossless by construction (target verifies
   full-vocab); acceptance may shift slightly — the suite + multilingual
   probe are the guard. Scorer stays fp8 (P-11: ranking survives fp8).
5. **Top-k implementation.** Branch uses `torch.topk` (sorted) instead of
   the fork's flashinfer radix `_topk`: tie ordering among equal logits
   can differ; values identical → negligible for the gumbel walk. If
   measurable, swap to the fork `_topk` helper.
6. **Memory.** Same construction as P-11 on the same box (NVFP4 listed
   rows + full-vocab candidate copy for dynamic gather + fp8 scorer +
   rank-256 basis): fits, but watch load-time memory (single-tenant pool,
   `--gpu-memory-utilization 0.9`, `--kv-cache-memory-bytes 21g`
   unchanged). OOM during load → drop `draft_token_map_dynamic_rows`
   first (static-only map still cuts the GEMM ~7.6×).
7. **Leftover MTP envs** in the dflash launcher (`VLLM_MTP_DRAFT_VOCAB`,
   `VLLM_MTP_DRAFT_HEAD=int4`): inert in dflash mode (patch targets
   `Qwen3_8FlashNextMTP`, never instantiated). Cosmetic cleanup only.

## Verification done at authoring time (sandbox, stdlib only)

- Port script `ast.parse` OK; applied against a scratch copy of the REAL
  fork snapshot: all 4 rep() anchors matched count==1, preflight passed,
  3 edited files + draft_vocab.py `ast.parse`/`py_compile` OK.
- Re-run refused by the P-13 idempotence marker.
- Post-edit AST: new methods inside `DFlash2Qwen3ForCausalLM`, loader hook
  inside `load_dflash_model`, validator MRV2+TP1 elifs intact, stock
  `get_top_k_tokens` fallback preserved exactly once.
- `mtp.py`, `eagle/utils.py`, `config/speculative.py` byte-identical
  (md5) after apply — MTP path untouched.