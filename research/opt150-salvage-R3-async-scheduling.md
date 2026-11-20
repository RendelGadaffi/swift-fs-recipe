# SALVAGED from deleg_b3971f26/task-1.log (agent hit 429 at final write)

{ "task": "Async draft/verify overlap, launch/sync-overhead cuts, and tree verification on DGX Spark GB10 for Swift-Qwen3.8-Flash-Next (FlashStates vLLM v0.33, MRV2, PIECEWISE) toward 150 tok/s single-stream structured decode", "verdicts": { "async_overlap": "YES for latency/CPU/launch, NO for bandwidth. Draft and verify stream weights from the same 230-245 GB/s LPDDR5x pool; overlap cannot create bandwidth (total bytes/BW invariant). What actually overlaps: CPU scheduler/metadata/PLE staging under GPU weight-streaming; launch gaps and latency-bound kernels (selector-walk, sampling, GDN commit …(+3307 chars)

---

current PIECEWISE serving: init_cudagraph_manager gives FULL only if decode_mode()==FULL, else NONE; 'PIECEWISE cudagraphs are not supported for dflash'", "evidence": "fork-snapshot/gpu/spec_decode/dflash/speculator.py:143-167; serve-flashstates-dflash.sh:34-35 (PIECEWISE + 12 splitting_ops incl ple_mmap_lookup)", "type": "measured-local code read"}, {"finding": "Cycle is strictly serial: rejection sample -> AsyncOutput D2H (side stream) -> postprocess_sampled -> speculator.propose (draft n+1), same stream; draft(n+1) waits on verify(n) sampling", "evidence": "fork-snapshot/gpu/model_runner.py …(+3359 chars)

---

"https://arxiv.org/abs/2609.27396", "claims": "guaranteed backbone-verify overlap: diffusion backbone precomputes draft representations for EVERY acceptance boundary during verify (bonus unspecified), tiny AR head combines revealed outcome + matching representation; DPara-single = two CUDA streams of ONE GPU captured in a single CUDA graph; 3.21x/3.52x vs AR on Qwen3-8B/14B", "type": "published (other hardware)"}, {"paper": "PEARL (ICLR 2025)", "url": "https://arxiv.org/abs/2408.11850", "claims": "pre-verify/post-verify remove mutual waiting, adaptive draft length, up to 1.50x vs vanilla SD; o …(+3350 chars)