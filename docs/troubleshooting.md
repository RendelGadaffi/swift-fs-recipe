# Troubleshooting — bring-up collisions and operational lessons

Every crash below was hit and fixed on 2026-11-19 during the FlashStates port.
Fix scripts + diffs: `recipe/patches/PROVENANCE.md`. General rule: **fix the
source tree, rebuild, md5-verify the edit inside the image at the exact COPY
destination, relaunch** — never hotpatch a running image.

## Launch crashes (symptom → cause → fix)

| symptom | cause | fix |
|---|---|---|
| `marlin_gemm() Expected Optional[Tensor] for 'perm' but found int` (int = 1125899907892224 = 2**50+2**20+2**10) | call-site/registration arg shift: `wtype.id` landed in the perm slot; DGX compiled op has 19 args (g_idx/perm/is_k_full inserted), fork wrapper still old layout | P-01 marlin graft; probe compiled schema: `torch.ops._C.marlin_gemm.default._schema` |
| `moe_align_block_size` schema mismatch at MoE layer | fork wrapper passes 8 args (scatter_idx), compiled base .so takes 7 | P-02; loud guard if scatter_idx ever supplied |
| `QSA raw cache must be [blocks, block_size, 1, width]` | fork's shared LBNHC pool binds `[B,H,N,C]` views; DGX QSA ops expect dense `[B,N,1,C]` | P-03 normalize when H==1 |
| `QSA compressed cache view is not block-dense` | attention page stride padded to mamba page alignment (block size forced to 1568); flat slot indexing would corrupt | P-03/04 density guard + normalization; never silently accept strided views |
| PLE mmap CPU copy dies inside CUDA graph capture; engine init crash | fork auto-enables breakable cudagraphs → CompilationMode.NONE + whole-forward capture | `VLLM_USE_BREAKABLE_CUDAGRAPH=0` → piecewise VLLM_COMPILE, splitting_ops keep PLE/GDN/QSA outside graphs |
| `mamba_frontier_checkpoint needs every indexer ring to declare resume_catchup; group N does not` | QSA ring specs lacked the declaration | P-06: `resume_catchup="decode"` + `compression_ratio`; `--mamba-cache-mode align` |
| `--mamba-spec-state-layout compact` rejected | unsupported for Qwen4Exp | drop the flag |
| `Fp8PerTensorOnlineMoEMethod.__init__() got an unexpected keyword argument 'layer'` | fp8_hybrid drafter-experts arm ctor drift | P-08: `moe=layer.moe_config`; patch BOTH root+tree copies |
| int4 draft head crash at load (`marlin_quantize` unpack) | fork helper returns 3-tuple, `input_dtype` 4th arg; call used foreign 6-tuple/bool form | P-07 |
| prod: `no module or parameter named 'lm_head.weight'` at 96% load | config declared quantized lm_head; checkpoint ships bf16 | P-09 config surgery |
| `The checkpoint ... model type qwen4_exp ... does not recognize` | config registry lives in TWO places (model registry + `_CONFIG_REGISTRY`/`configs/__init__.py`); graft hit only one | mirror every wiring site from the working image |

## The OOM lesson (run-4, 2026-11-19)

Stacked six untested infra flags in one launch: `max-num-seqs 32`,
`--async-scheduling`, dynamic-K per-batch schedule,
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, 64 PLE IO workers,
`max-num-batched-tokens 4096` — on top of 66 GiB weight load + 47.7 GiB PLE
prewarm. Result: container **OOM-killed mid weight-load** (stalled at 69% of
shards; `docker inspect`: `OOMKilled=true`, exit 137), host load average 22,
ssh/ping from the agent timed out.

**The host never died** (continuous uptime). Connection timeouts during thrash
were misdiagnosed as a host hang and a power cycle was wrongly advised. Rules:

1. Infra/scheduler flags go in **one at a time**, memory watched during load
   (`free -g` + container RSS; the recipe's memwatch pattern).
2. Diagnose container death with `docker inspect --format
   '{{.State.OOMKilled}} {{.State.ExitCode}}'` + `dmesg | grep -i oom`, never
   from connection evidence.
3. Check uptime before saying anything about the host's health.
4. Keep a one-command rollback to the last verified config
   (`recipe/patches/restore_run1.sh`).

## Prefix cache: 0% hits is architectural, not config

`enable_prefix_caching` + frontier + align all on, still 0 hits (warm TTFT ≈
cold, `cached_tokens=0`). Mechanism: `HybridCheckpointManager.complete(key)`
builds a recovery unit only when EVERY mamba group cached a boundary state; the
dilated PLE short-conv builder sets `supports_update_block_table=False` (single
per-request state slot, not per-boundary), so the PLE group never caches →
complete() never True → no units. Fix = rework dilated-conv state to be
boundary-checkpointable (replay last ≤(k−1)·dilation+1 tokens on resume —
upstream sliding-window precedent; or paged conv state; or host sidecar).
Correctness-risky: verify resumed-state logits == full re-prefill before
trusting hits. Decode throughput is independent of all this.

## Transient gate blip

One streaming gate request returned truncated content (`'\n\n4'` instead of
`'42'`) during the run-1 suite; 7/7 subsequent gates passed (solo + mixed
prefill load, streaming + non-streaming). Not reproduced. If it recurs: suspect
the GB10 accepted-tokens/streaming event class of bugs; capture the full
response (finish_reason, usage) and bisect draft-side flags.

## Diagnostics cheat sheet

```bash
docker ps -a                                   # exited containers hide from docker ps
docker inspect flashstates --format '{{.State.OOMKilled}} {{.State.ExitCode}} {{.State.FinishedAt}}'
docker logs --tail 50 flashstates
sudo dmesg -T | grep -i 'oom\|killed process'  # needs sudo
free -g                                        # unified pool: weights+KV+PLE page cache
curl -s http://127.0.0.1:18010/v1/models       # HTTP 200 = the only health signal
journalctl --user -u swift-fs                  # boot unit launch log
systemctl --user status swift-fs
```

Load takes ~4-5 min (weights ~53 s, torch.compile ~21 s, warmup ~10 s, graph
capture ~5 s, PLE prewarm in background). Poll ≥600 s; a 300 s window prints
"not healthy" for a model that comes up fine 90 s later.
