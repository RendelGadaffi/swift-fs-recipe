# SALVAGED from deleg_b3971f26/task-2.log (agent hit 429 at final write)

{ "task": "Attribute the ~25ms/cycle non-weight overhead in DFlash2 mode (114.0 tok/s counting, cycle ~70ms = verify ~45-50ms + block draft ~20ms) on DGX Spark; goal 150 tok/s structured decode", "verdict": "The 'non-weight' gap is ~half below-ruler weight execution and ~half true overhead. Verify: ideal union-corrected weight floor is ~19.4ms, but bf16 GEMV at 64% of the 230-245 GB/s ruler (+4.9ms), FP8-triton dense (+~1.8ms), fp32 GDN state r+w 226.5MB (+0.94ms) and PLE projections/KV (+1.1ms) lift GPU-side verify to ~28ms; on top sit eager PIECEWISE splitting-op orchestration (~62 Python br …(+3307 chars)

---

-dependent, UNMEASURED magnitude, mechanism code-verified", "scheduler_sampling_metadata_no_async": "1-3"}, "draft_block": {"weights_2.28GB_at_64pct_gemv": 14.8, "eager_orchestration_net": "4-8", "subtotal": "~15-22 (matches ~20)"}, "note": "labels: cycles/acceptance measured; byte math computed; GEMV/FP8 efficiencies measured-elsewhere applied here; PLE stall magnitude and net CPU exposure speculated — decisive tests in report §5" }, "ranked_levers_to_150": [ "1. Measure+kill PLE sync stall (prize ~5-20ms, count-reason gap suggests up to ~30): VLLM_PLE_MMAP_STATS_SEC=10 + pgmajfault/iostat fi …(+2144 chars)

---

The read-dedup layer is hiding files read before context compression; falling back to terminal to recover their content.