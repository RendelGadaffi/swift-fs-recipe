# Final patched modules (P-11 kernel-drift fixes)

These are the exact files baked into image `flashstates-spark:dev` after the
P-11 port (md5-verified at the COPY destination). To reproduce: run
`../P-11_port_context_head.py` (installs the verbatim recipe module + hooks),
then copy these over their tree paths:

| file | tree path |
|---|---|
| `draft_vocab.py` | `vllm/model_executor/layers/draft_vocab.py` |
| `marlin_utils_fp4.py` | `vllm/model_executor/layers/quantization/utils/marlin_utils_fp4.py` |
| `nvfp4_marlin_kernel.py` | `vllm/model_executor/kernels/linear/nvfp4/marlin.py` |

The three drift fixes (Humming-import → forced Triton fp8 kernel; fp4 marlin
19-arg call site; marlin workspace allocation) are documented in
`../PROVENANCE.md` § P-11. All are lossless: they change kernel dispatch /
argument plumbing, not math; the target model verifies every emitted token
with the full-precision full-vocabulary head regardless.
