# Memory budget — the 121 GiB unified pool

GB10 has one unified LPDDR5x pool (~121 GiB usable) shared by CPU and GPU.
Everything below lives in it simultaneously; there is no separate VRAM.

| resident | size | notes |
|---|---|---|
| model weights (W4A16 experts + FP8 dense + bf16 rest) | ~65.6 GiB | reported by engine at load |
| KV cache budget | ~21 GiB | 788,481 tokens, 3.01× concurrency at 262k max-len; 12 full-attn layers × 24,576 B/token bf16 + QSA indexer ~1.5 KB/token |
| MTP drafter (layer + 512 bf16 experts, pre-FP8) | ~5 GiB | FP8 drafter experts halve the expert part |
| PLE trigram table | 47.7 GiB | 320,001,536 rows × 160 B, **mmap'd from NVMe** (`/models/ple-table-fp8`), pulled into **reclaimable page cache** by `VLLM_PLE_MMAP_PREWARM=1` — not pinned; kernel can evict |
| GDN/QSA state slots, buffers, CUDA graphs, allocator | few GiB | grows with max-num-seqs and capture sizes |

Consequences:

- **66 + 21 + 48 = 135 > 121**: the PLE page cache is already oversubscribed;
  under memory pressure it evicts → NVMe misses (~100 µs/row) during decode.
  Raising the KV budget to buy batch **steals PLE residency** — shrink the
  footprint (fp8 KV, bf16 GDN state) instead, then consider *lowering* the KV
  budget to return pages to PLE.
- The pool fits **one big model**. Launch gates check incumbent container
  identity (swift-prod / nemotron-bolt / llama-server:18009), never a free-RAM
  number — free RAM fluctuates with page cache and lies.
- Small cohabitants are fine: the kev-compressor llama-server (:8123, ~1 GiB)
  runs alongside via @reboot cron.
- **OOM during weight load** is the failure mode when launch config balloons
  (capture sizes, seq slots, allocator behavior) on top of the prewarm: run-4
  died at 69% of shards with `OOMKilled=true`. Watch `free -g` during load;
  one infra flag at a time.
- Checkpoint config must describe the actual weights: bf16 lm_head ⇒
  `quantization_config.lm_head: false` and no `lm_head` entry in
  `modules_in_block_to_quantize` (P-09), else the loader builds a quantized
  head and dies at 96%.

Boot-time memory watch pattern (from the upstream recipe): sample free memory +
per-process CPU/GPU memory every 10 s during load; warn when another process
grows ≥2 GiB or already holds GPU memory — all of it comes out of the KV cache.
