"""CPU probe: does the draft ModelConfig auto-detect fp8 from quantization_config?
Mirrors speculative.py:1441 ModelConfig construction for method=dflash.
No GPU, no weights loaded — config resolution only.
"""
from vllm.config import ModelConfig

for quant in (None, "fp8"):
    try:
        mc = ModelConfig(
            model="/dflash2-fp8",
            runner="draft",
            dtype="bfloat16",
            quantization=quant,
            max_model_len=262144,
            trust_remote_code=False,
        )
        print(f"spec.quantization={quant!r} -> draft_model_config.quantization={mc.quantization!r}")
        hfq = getattr(mc.hf_config, "quantization_config", None)
        print(f"   hf_config.quantization_config={hfq}")
    except Exception as e:
        print(f"spec.quantization={quant!r} -> EXCEPTION {type(e).__name__}: {str(e)[:300]}")

# and the quant method resolution for a real ReplicatedLinear (CPU)
try:
    from vllm.model_executor.layers.linear import ReplicatedLinear
    from vllm.config import VllmConfig
    mc = ModelConfig(model="/dflash2-fp8", runner="draft", dtype="bfloat16",
                     quantization="fp8", max_model_len=262144)
    vc = VllmConfig(model_config=mc)
    print("VllmConfig.quant_config:", type(vc.quant_config).__name__ if vc.quant_config else None)
    if vc.quant_config is not None:
        layer = ReplicatedLinear(2560, 256, bias=False, quant_config=vc.quant_config, prefix="fc")
        print("fc quant_method:", type(layer.quant_method).__name__)
        print("fc params:", [n for n, _ in layer.named_parameters()])
except Exception as e:
    print("layer probe EXCEPTION:", type(e).__name__, str(e)[:300])
