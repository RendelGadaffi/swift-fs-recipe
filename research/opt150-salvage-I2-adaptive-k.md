# SALVAGED from deleg_b3971f26/task-6.log (agent hit 429 at final write)

{ "task": "DFlash2 per-batch-size k (dynamic speculative decoding) for FlashStates vLLM fork — artifacts only, no host execution", "status": "complete — ported and offline-verified, UNMEASURED (needs bake + bench on Spark)", "commit": "37af198 in /home/sandbox/dev/swift-fs-recipe (renamed P-13->P-14 after ID collision with parallel context-head port committed in 6bbcccc)", "key_findings": [ "num_speculative_tokens_per_batch_size (config/speculative.py:533) = inclusive (range_start, range_end, k) ranges; dense lookup clamps k to num_speculative_tokens and carries forward gaps/tail; validation l …(+3311 chars)

---

"Concurrent edits by parallel agent in same repo (context-head port, new bench records dflash2_k7_ctxhead_1/2: solo 120.6, conc4 65.2); baselines updated accordingly; their untracked research file left untouched", "Dense-lookup implementation and scheduler code are outside the snapshot; semantics taken from its two in-snapshot call sites — invalid schedule fails loud at config time", "Batch-2/3 k crossover unmeasured; default schedule is the conservative k7-solo/k3-batched reading" ], "next_steps_on_host": [ "Apply P-14 to serve tree, rebuild Dockerfile.fs, md5 bake-check the 4 edited files in …(+357 chars)

---

My in-progress script got swept into the parent's commit under the colliding P-13 name. Renumbering my work to P-14 and updating baselines (context-head made solo 120.6):