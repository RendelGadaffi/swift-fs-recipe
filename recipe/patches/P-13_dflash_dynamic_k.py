#!/usr/bin/env python3
"""P-13: per-batch-size k for the DFlash/DFlash2 block drafter (dynamic SD).

Problem (measured, P-12): DFlash2 k=7/block-8 counts 114.0 tok/s solo but
conc4 drops to 71.3 agg tok/s; static k=3 recovers conc4 to 83.5. Full blocks
waste verify (and draft) work on low-acceptance batches. The fork already has
the scheduler-side machinery — num_speculative_tokens_per_batch_size
(list of (range_start, range_end, k), inclusive ranges) — and Model Runner V2
truncates drafts centrally (gpu/model_runner.py: `draft_tokens[:,
num_spec_tokens:] = -1` + `set_draft_tokens(..., [:, :num_spec_tokens])`).
But DFlashSpeculator.propose ignores num_speculative_tokens except == 0:
the drafter ALWAYS runs the full 1+K block, so only verify shrinks.

This port makes the block width itself follow the scheduler's k:
  - propose derives k from num_speculative_tokens (clamped to [0, K]) and
    runs prepare/CG-dispatch/attn-metadata at nq = 1+k tokens per request;
  - _generate_draft (dflash + dflash2) recovers k from the uniform batch
    width (num_tokens // num_reqs - 1) so each captured tier graph drafts
    its own depth; the generic CudaGraphManager already captures per-tier
    graphs from the dense schedule (gpu/cudagraph_utils.py::_init_candidates,
    decode_query_len 8 > K 7 -> tiers {k+1});
  - DFlash2's Triton candidate walk writes draft_tokens with a fixed K row
    stride (tokens_stride) and keeps the realized-candidate cache K-strided
    (cache_stride) so the layout is stable when k changes between steps;
    the walk itself runs num_steps=k (constexpr -> one JIT variant per k);
  - per-k sample columns (arange(k) per request) replace the K-strided ones.

Gating / safety:
  - ACTIVE only when num_speculative_tokens_per_batch_size is configured
    (uses_dynamic_speculative_decoding()). Static launches: k == K everywhere,
    tokens_stride == num_steps, cache_stride == K -> byte-identical indexing.
  - DSpark and XPress opt out (_dynamic_k_supported = False): they inherit
    propose but keep their own non-k-aware sampling loops. LiLiCorr inherits
    the DFlash2 walk and is k-aware automatically.
  - dynamic k + enable_adaptive_verification raises at init: the candidate
    score cache is laid out per-k and the acceptance estimator reads K rows.
  - FULL-graph context step keeps the max width (K+1 rows): rows past the
    batch's real target tokens are PAD-slot-filled by _prepare_graph_replay,
    so no stale K/V is written (documented PAD semantics). Costs a little
    extra combine/precompute on narrow tiers; correctness unaffected.
  - The runner's central truncation still applies (belt and suspenders).

Lossless argument: k only changes how many mask positions are drafted and
verified; rejection sampling is unchanged, and the first k steps of the walk
see the same per-step inputs as a static-k launch of the same width (the
static k=3 arm already measured correct: needles/gates PASS at k=3 in P-12's
sweep). Acceptance may differ from k=7 because the block forward's mask
context differs — that is the intended static-k3-vs-k7 trade, not a bug.

STATUS: PORTED, UNMEASURED. Apply to the serve tree, rebuild, then A/B with
bench/suite.py (tags dflash2_dynk_1/2, keep second run) against dflash2_k7_2
(count 114.0 / conc4 71.3) and the static-k3 arm (conc4 83.5). Gates: 17+25=42,
needles @21.7k/100.9k, counting text exact. See docs/dflash2-dynamic-k.md.

Usage:
  python3 P-13_dflash_dynamic_k.py [--root /path/to/serve_tree/vllm] [--check]
  --check: verify anchors only, write nothing.
Idempotent: files already carrying the P-13 marker are skipped.
"""
import argparse
import ast
import pathlib
import py_compile
import sys

DEFAULT_ROOT = pathlib.Path("/home/rendel/flashstates-research/work/serve_tree/vllm")
MARKER = "P-13"
BAK_SUFFIX = ".bak-20261120-dynk"


class Patcher:
    def __init__(self, root: pathlib.Path, rel: str, check: bool):
        self.p = root / rel
        self.check = check
        self.s = self.p.read_text()
        self.n = 0
        if MARKER in self.s:
            print(f"SKIP {rel}: already patched")
            self.done = True
        else:
            self.done = False

    def rep(self, old: str, new: str, tag: str):
        if self.done:
            return
        c = self.s.count(old)
        assert c == 1, f"[{tag}] anchor count {c} (want 1): {old[:80]!r}"
        self.s = self.s.replace(old, new)
        self.n += 1

    def finish(self):
        if self.done:
            return
        ast.parse(self.s)
        if self.check:
            print(f"CHECK OK {self.p}: {self.n} edits would apply")
            return
        bak = pathlib.Path(str(self.p) + BAK_SUFFIX)
        if not bak.exists():
            bak.write_text(self.p.read_text())
        self.p.write_text(self.s)
        py_compile.compile(str(self.p), doraise=True)
        print(f"PATCHED {self.p}: {self.n} edits")


def patch_dflash(root: pathlib.Path, check: bool):
    t = Patcher(root, "v1/worker/gpu/spec_decode/dflash/speculator.py", check)

    # 1. init: dynamic-k gate + per-k sample columns
    t.rep(
        "        # Each request emits exactly (bonus + N mask) query tokens per step.\n"
        "        self.num_query_per_req = 1 + self.num_speculative_steps\n",
        "        # Each request emits exactly (bonus + N mask) query tokens per step.\n"
        "        self.num_query_per_req = 1 + self.num_speculative_steps\n"
        "\n"
        "        # P-13: per-batch-size k (dynamic SD). The scheduler picks k from\n"
        "        # num_speculative_tokens_per_batch_size; the runner passes it to\n"
        "        # propose as num_speculative_tokens and the block width follows it.\n"
        "        # Subclasses with their own sampling loops (DSpark, XPress) opt out\n"
        "        # via _dynamic_k_supported = False. Static launches are unchanged:\n"
        "        # k stays num_speculative_steps everywhere below.\n"
        "        self._dynamic_k = (\n"
        "            speculative_config.uses_dynamic_speculative_decoding()\n"
        "            and getattr(type(self), \"_dynamic_k_supported\", True)\n"
        "        )\n"
        "        if self._dynamic_k and speculative_config.enable_adaptive_verification:\n"
        "            raise ValueError(\n"
        "                \"num_speculative_tokens_per_batch_size is not compatible \"\n"
        "                \"with enable_adaptive_verification on the dflash block \"\n"
        "                \"drafter (P-13): the candidate-score cache is per-k.\"\n"
        "            )\n"
        "        # Per-k sampling columns: arange(k) per request. At k=K this\n"
        "        # equals self.sample_col; narrower k must not reuse K columns.\n"
        "        self._sample_col_by_k = {\n"
        "            k: torch.arange(k, dtype=torch.int32, device=device).repeat(\n"
        "                self.max_num_reqs\n"
        "            )\n"
        "            for k in range(1, self.num_speculative_steps + 1)\n"
        "        }\n",
        "dflash-init",
    )

    # 2. base _generate_draft: recover the tier/batch k from the block width
    t.rep(
        "        num_sample = num_reqs * self.num_speculative_steps\n"
        "        sample_hidden_states = last_hidden_states[self.sample_indices[:num_sample]]\n",
        "        # P-13: recover this graph/batch's k from the uniform block width.\n"
        "        # Capture descs and eager dflash batches are exact multiples of\n"
        "        # num_reqs (1 bonus + k mask tokens per request); anything else\n"
        "        # keeps the static depth.\n"
        "        k = self.num_speculative_steps\n"
        "        if self._dynamic_k and num_reqs > 0 and num_tokens_padded % num_reqs == 0:\n"
        "            k = min(max(num_tokens_padded // num_reqs - 1, 0), k)\n"
        "        num_sample = num_reqs * k\n"
        "        sample_hidden_states = last_hidden_states[self.sample_indices[:num_sample]]\n",
        "dflash-gen-k",
    )

    # 3. base _generate_draft: sample/view at k
    t.rep(
        "            self.sample_col[:num_sample],\n"
        "            self.draft_logits,\n"
        "            num_steps=self.num_speculative_steps,\n"
        "        )\n"
        "        self.draft_tokens[:num_reqs] = draft_tokens.view(\n"
        "            num_reqs, self.num_speculative_steps\n"
        "        )\n",
        "            self._sample_col_by_k[k][:num_sample],\n"
        "            self.draft_logits,\n"
        "            num_steps=k,\n"
        "        )\n"
        "        self.draft_tokens[:num_reqs] = draft_tokens.view(num_reqs, k)\n",
        "dflash-gen-sample",
    )

    # 4. propose: k/nq from the scheduler's choice
    t.rep(
        "        num_reqs = input_batch.num_reqs\n"
        "        if dummy_run and dp_sync_state is not None:\n"
        "            num_reqs = min(num_reqs, dp_sync_state.num_reqs)\n"
        "        num_target_tokens = input_batch.num_tokens\n"
        "        num_query_tokens = num_reqs * self.num_query_per_req\n"
        "        max_seq_len = input_batch.seq_lens_cpu_upper_bound[:num_reqs].max().item()\n"
        "        self.draft_max_seq_len = min(\n"
        "            max_seq_len + self.num_query_per_req, self.max_model_len\n"
        "        )\n",
        "        num_reqs = input_batch.num_reqs\n"
        "        if dummy_run and dp_sync_state is not None:\n"
        "            num_reqs = min(num_reqs, dp_sync_state.num_reqs)\n"
        "        # P-13: the scheduler's per-batch-size k (dynamic SD). The runner\n"
        "        # also truncates the returned drafts to k centrally; running the\n"
        "        # narrower block here makes the DRAFT cost scale down too, not\n"
        "        # just verify. None (profile/V1) keeps the static depth.\n"
        "        k = self.num_speculative_steps\n"
        "        if self._dynamic_k and num_speculative_tokens is not None:\n"
        "            k = min(max(num_speculative_tokens, 0), self.num_speculative_steps)\n"
        "        nq = 1 + k\n"
        "        num_target_tokens = input_batch.num_tokens\n"
        "        num_query_tokens = num_reqs * nq\n"
        "        max_seq_len = input_batch.seq_lens_cpu_upper_bound[:num_reqs].max().item()\n"
        "        self.draft_max_seq_len = min(max_seq_len + nq, self.max_model_len)\n",
        "dflash-propose-k",
    )

    # 5. propose: prepare inputs at (nq, k)
    t.rep(
        "                self.parallel_drafting_token_id,\n"
        "                self.num_query_per_req,\n"
        "                self.num_speculative_steps,\n"
        "                self.max_num_reqs,\n",
        "                self.parallel_drafting_token_id,\n"
        "                nq,\n"
        "                k,\n"
        "                self.max_num_reqs,\n",
        "dflash-propose-prepare",
    )

    # 6. propose: DP sync at nq
    t.rep(
        "            self._build_uniform_batch_dp_sync(\n"
        "                dp_sync_state,\n"
        "                num_reqs,\n"
        "                self.num_query_per_req,\n"
        "            )\n",
        "            self._build_uniform_batch_dp_sync(\n"
        "                dp_sync_state,\n"
        "                num_reqs,\n"
        "                nq,\n"
        "            )\n",
        "dflash-propose-dpsync",
    )

    # 7. propose: dispatch the tier graph at nq tokens/request
    t.rep(
        "        # Every DFlash step has exactly num_query_per_req tokens, so we can use FULL CGs\n"
        "        batch_desc, batch_sync = dispatch_cg_and_sync_dp(\n"
        "            self.query_cudagraph_manager,\n"
        "            num_reqs,\n"
        "            num_batch_tokens,\n"
        "            uniform_token_count=self.num_query_per_req,\n",
        "        # Every DFlash step has exactly nq tokens per request, so we can use\n"
        "        # FULL CGs. P-13: with dynamic SD the manager captured one tier per\n"
        "        # scheduled k (generic _init_candidates); dispatch picks the tier.\n"
        "        batch_desc, batch_sync = dispatch_cg_and_sync_dp(\n"
        "            self.query_cudagraph_manager,\n"
        "            num_reqs,\n"
        "            num_batch_tokens,\n"
        "            uniform_token_count=nq,\n",
        "dflash-propose-dispatch",
    )

    # 8. propose: eager attention metadata at nq
    t.rep(
        "            draft_attn_metadata = self._build_uniform_attn_metadata(\n"
        "                num_reqs=num_reqs,\n"
        "                batch_desc=batch_desc,\n"
        "                num_query_per_req=self.num_query_per_req,\n"
        "                seq_lens_cpu_upper_bound=input_batch.seq_lens_cpu_upper_bound,\n"
        "                step=self.num_query_per_req,\n",
        "            draft_attn_metadata = self._build_uniform_attn_metadata(\n"
        "                num_reqs=num_reqs,\n"
        "                batch_desc=batch_desc,\n"
        "                num_query_per_req=nq,\n"
        "                seq_lens_cpu_upper_bound=input_batch.seq_lens_cpu_upper_bound,\n"
        "                step=nq,\n",
        "dflash-propose-attn",
    )
    t.finish()


def patch_dflash2(root: pathlib.Path, check: bool):
    t = Patcher(root, "v1/worker/gpu/spec_decode/dflash2/speculator.py", check)

    # 9. walk kernel: fixed output row stride (draft_tokens is [max_reqs, K])
    t.rep(
        "    tokens_ptr,\n"
        "    realized_scores_ptr,\n"
        "    num_steps: tl.constexpr,\n"
        "    top_k: tl.constexpr,\n",
        "    tokens_ptr,\n"
        "    realized_scores_ptr,\n"
        "    num_steps: tl.constexpr,\n"
        "    # P-13: row stride of tokens_ptr. The walk runs num_steps=k but\n"
        "    # draft_tokens stays [max_reqs, K]; without the fixed stride a\n"
        "    # k<K walk would pack rows and corrupt every request after the first.\n"
        "    tokens_stride,\n"
        "    top_k: tl.constexpr,\n",
        "dflash2-walk-sig",
    )

    # 10. walk kernel: strided token store
    t.rep(
        "        token = tl.load(candidate_ptr + candidate_base + index, mask=valid, other=0)\n"
        "        tl.store(tokens_ptr + flat, token, mask=valid)\n",
        "        token = tl.load(candidate_ptr + candidate_base + index, mask=valid, other=0)\n"
        "        # P-13: K-strided row layout (flat stays compacted for scores).\n"
        "        tl.store(tokens_ptr + row * tokens_stride + step, token, mask=valid)\n",
        "dflash2-walk-store",
    )

    # 11. cache kernel: fixed cache row stride
    t.rep(
        "    draft_logits_stride_0,\n"
        "    draft_logits_stride_1,\n"
        "    num_steps: tl.constexpr,\n"
        "    top_k: tl.constexpr,\n",
        "    draft_logits_stride_0,\n"
        "    draft_logits_stride_1,\n"
        "    num_steps: tl.constexpr,\n"
        "    # P-13: row stride of cached_candidate_ids ([max_reqs, K, top_k]).\n"
        "    # K-strided so the per-(request, step) slots stay stable when k\n"
        "    # changes between steps; slots >= k keep older proposals masked.\n"
        "    cache_stride,\n"
        "    top_k: tl.constexpr,\n",
        "dflash2-cache-sig",
    )

    # 12. cache kernel: strided cache base
    t.rep(
        "    cache_base = (req_state * num_steps + step) * top_k\n",
        "    cache_base = (req_state * cache_stride + step) * top_k\n",
        "dflash2-cache-base",
    )

    # 13. CandidateSampler.sample: per-call num_steps
    t.rep(
        "        draft_tokens: torch.Tensor,\n"
        "        draft_logits: torch.Tensor | None,\n"
        "        use_fp64: bool,\n"
        "    ) -> None:\n"
        "        candidate_ids = candidate_ids.contiguous()\n",
        "        draft_tokens: torch.Tensor,\n"
        "        draft_logits: torch.Tensor | None,\n"
        "        use_fp64: bool,\n"
        "        num_steps: int | None = None,\n"
        "    ) -> None:\n"
        "        # P-13: walk depth for this batch (scheduler k); buffers stay\n"
        "        # K-sized. None keeps the static depth.\n"
        "        ns = self.num_steps if num_steps is None else num_steps\n"
        "        candidate_ids = candidate_ids.contiguous()\n",
        "dflash2-sample-sig",
    )

    # 14. walk launch at ns with K output stride
    t.rep(
        "            draft_tokens,\n"
        "            self.scores,\n"
        "            num_steps=self.num_steps,\n"
        "            top_k=self.top_k,\n",
        "            draft_tokens,\n"
        "            self.scores,\n"
        "            num_steps=ns,\n"
        "            tokens_stride=self.num_steps,\n"
        "            top_k=self.top_k,\n",
        "dflash2-walk-launch",
    )

    # 15. cache call at ns
    t.rep(
        "        if draft_logits is not None:\n"
        "            self._cache_draft_logits(\n"
        "                candidate_ids, num_reqs * self.num_steps, idx_mapping, draft_logits\n"
        "            )\n",
        "        if draft_logits is not None:\n"
        "            self._cache_draft_logits(\n"
        "                candidate_ids, num_reqs * ns, idx_mapping, draft_logits,\n"
        "                num_steps=ns,\n"
        "            )\n",
        "dflash2-cache-call",
    )

    # 16a. _cache_draft_logits signature
    t.rep(
        "    def _cache_draft_logits(\n"
        "        self,\n"
        "        candidate_ids: torch.Tensor,\n"
        "        num_sample: int,\n"
        "        idx_mapping: torch.Tensor,\n"
        "        draft_logits: torch.Tensor,\n"
        "    ) -> None:\n"
        "        block_k = triton.next_power_of_2(self.top_k)\n",
        "    def _cache_draft_logits(\n"
        "        self,\n"
        "        candidate_ids: torch.Tensor,\n"
        "        num_sample: int,\n"
        "        idx_mapping: torch.Tensor,\n"
        "        draft_logits: torch.Tensor,\n"
        "        num_steps: int | None = None,\n"
        "    ) -> None:\n"
        "        ns = self.num_steps if num_steps is None else num_steps\n"
        "        block_k = triton.next_power_of_2(self.top_k)\n",
        "dflash2-cache-meth-sig",
    )

    # 16b. cache launch at ns with K cache stride
    t.rep(
        "            draft_logits.stride(0),\n"
        "            draft_logits.stride(1),\n"
        "            num_steps=self.num_steps,\n"
        "            top_k=self.top_k,\n",
        "            draft_logits.stride(0),\n"
        "            draft_logits.stride(1),\n"
        "            num_steps=ns,\n"
        "            cache_stride=self.num_steps,\n"
        "            top_k=self.top_k,\n",
        "dflash2-cache-launch",
    )

    # 17. DFlash2._generate_draft: k from the block width, views at k
    t.rep(
        "        num_sample = num_reqs * self.num_speculative_steps\n"
        "        hidden_states = last_hidden_states[self.sample_indices[:num_sample]].view(\n"
        "            num_reqs, self.num_speculative_steps, -1\n"
        "        )\n"
        "        candidate_ids, unary_logits = self.model.compute_candidates(\n"
        "            hidden_states.flatten(0, 1)\n"
        "        )\n"
        "        candidate_ids = candidate_ids.view(\n"
        "            num_reqs, self.num_speculative_steps, self.top_k\n"
        "        )\n"
        "        unary_logits = unary_logits.view_as(candidate_ids)\n"
        "        scores = self._score_candidates(candidate_ids, unary_logits, hidden_states)\n",
        "        # P-13: this tier graph's / batch's k from the uniform block width\n"
        "        # (1 bonus + k mask tokens per request); static keeps K.\n"
        "        k = self.num_speculative_steps\n"
        "        if self._dynamic_k and num_reqs > 0 and num_tokens_padded % num_reqs == 0:\n"
        "            k = min(max(num_tokens_padded // num_reqs - 1, 0), k)\n"
        "        num_sample = num_reqs * k\n"
        "        hidden_states = last_hidden_states[self.sample_indices[:num_sample]].view(\n"
        "            num_reqs, k, -1\n"
        "        )\n"
        "        candidate_ids, unary_logits = self.model.compute_candidates(\n"
        "            hidden_states.flatten(0, 1)\n"
        "        )\n"
        "        candidate_ids = candidate_ids.view(num_reqs, k, self.top_k)\n"
        "        unary_logits = unary_logits.view_as(candidate_ids)\n"
        "        scores = self._score_candidates(\n"
        "            candidate_ids, unary_logits, hidden_states, num_query_per_req=1 + k\n"
        "        )\n",
        "dflash2-gen-k",
    )

    # 18. sampler call at k
    t.rep(
        "            self.draft_tokens,\n"
        "            self.draft_logits,\n"
        "            self.use_fp64_gumbel,\n"
        "        )\n",
        "            self.draft_tokens,\n"
        "            self.draft_logits,\n"
        "            self.use_fp64_gumbel,\n"
        "            num_steps=k,\n"
        "        )\n",
        "dflash2-gen-sample",
    )

    # 19. _score_candidates: anchor stride at the runtime block width
    t.rep(
        "    def _score_candidates(\n"
        "        self,\n"
        "        candidate_ids: torch.Tensor,\n"
        "        unary_logits: torch.Tensor,\n"
        "        hidden_states: torch.Tensor,\n"
        "    ) -> torch.Tensor:\n"
        "        num_reqs = candidate_ids.shape[0]\n"
        "        anchor_token_ids = self.input_buffers.input_ids[\n"
        "            : num_reqs * self.num_query_per_req : self.num_query_per_req\n"
        "        ]\n",
        "    def _score_candidates(\n"
        "        self,\n"
        "        candidate_ids: torch.Tensor,\n"
        "        unary_logits: torch.Tensor,\n"
        "        hidden_states: torch.Tensor,\n"
        "        num_query_per_req: int | None = None,\n"
        "    ) -> torch.Tensor:\n"
        "        num_reqs = candidate_ids.shape[0]\n"
        "        # P-13: anchors sit every nq = 1+k tokens in the query buffer.\n"
        "        nq = self.num_query_per_req if num_query_per_req is None else num_query_per_req\n"
        "        anchor_token_ids = self.input_buffers.input_ids[\n"
        "            : num_reqs * nq : nq\n"
        "        ]\n",
        "dflash2-score-anchors",
    )
    t.finish()


def patch_optouts(root: pathlib.Path, check: bool):
    for rel, name in (
        ("v1/worker/gpu/spec_decode/dspark/speculator.py", "DSpark"),
        ("v1/worker/gpu/spec_decode/xpress/speculator.py", "XPress"),
    ):
        t = Patcher(root, rel, check)
        t.rep(
            f"    _speculator_name = \"{name}\"\n",
            f"    _speculator_name = \"{name}\"\n"
            "    # P-13: inherits the k-aware propose but keeps its own non-k-aware\n"
            "    # sampling loop; stay at the static block width under dynamic SD.\n"
            "    _dynamic_k_supported = False\n",
            f"{name.lower()}-optout",
        )
        t.finish()


def main():
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--root", type=pathlib.Path, default=DEFAULT_ROOT)
    ap.add_argument("--check", action="store_true", help="verify anchors, write nothing")
    args = ap.parse_args()
    if not args.root.is_dir():
        print(f"ERROR: serve tree root not found: {args.root}", file=sys.stderr)
        sys.exit(2)
    patch_dflash(args.root, args.check)
    patch_dflash2(args.root, args.check)
    patch_optouts(args.root, args.check)
    print("P-13 DFLASH DYNAMIC-K PORT " + ("CHECK OK" if args.check else "OK"))


if __name__ == "__main__":
    main()
