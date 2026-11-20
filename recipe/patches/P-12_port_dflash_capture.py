#!/usr/bin/env python3
"""P-12: DFlash2 target-feature capture for Qwen3_8FlashNext (Qwen4Exp).

Ports the semantics of incoai's SGLang capture patch
(patches/qwen38-dflash2-capture.patch, validated TP1) to the vLLM fork:
DFlash2 was trained on COMPLETED zero-based layer outputs at layers
[5,15,25,35,45], averaged over the hc_count hyper-connection streams.

- inner model gains EagleModelMixin (aux_hidden_state_layers + setter);
- forward materializes the delayed HC combine at capture layers (same
  pattern the deepstack branch already uses), appends the hc-mean hidden;
- returns (hidden, aux) when capture is enabled (runner's eagle3/dflash
  machinery consumes the tuple);
- outer classes gain SupportsEagle3 (default set_aux walks to the inner).
Lossless: capture only reads states; target math unchanged (early combine
is the documented delayed-combine equivalence).
"""
import ast
import pathlib
import py_compile

ROOT = pathlib.Path("/home/rendel/flashstates-research/work/serve_tree/vllm")
REL = "models/qwen3_8_flash_next/nvidia/model.py"
p = ROOT / REL
bak = pathlib.Path(str(p) + ".bak-20261119-dflash")
if not bak.exists():
    bak.write_text(p.read_text())
s = p.read_text()


def rep(old, new, tag):
    global s
    assert s.count(old) == 1, f"[{tag}] count {s.count(old)}: {old[:70]!r}"
    s = s.replace(old, new)


# A. imports (standalone line before first model class; duplicate-module
# imports are legal and keep the existing import block untouched)
rep(
    "class Qwen3_8FlashNextSparseMoeBlock(Qwen3NextSparseMoeBlock):",
    "from vllm.model_executor.models.interfaces import (  # P-12 dflash capture\n"
    "    EagleModelMixin,\n"
    "    SupportsEagle3,\n"
    ")\n\n\n"
    "class Qwen3_8FlashNextSparseMoeBlock(Qwen3NextSparseMoeBlock):",
    "A-import",
)

# B. inner model mixin
rep(
    "class Qwen3_8FlashNextModel(nn.Module):",
    "class Qwen3_8FlashNextModel(EagleModelMixin, nn.Module):",
    "B-inner",
)

# C1. aux list init before the layer loop
rep(
    "        block_output = None\n        injection = None\n        last_layer = None",
    "        aux_hidden_states: list[torch.Tensor] = []\n"
    "        block_output = None\n        injection = None\n        last_layer = None",
    "C1-init",
)

# C2. capture after the deepstack branch (inside the layer loop)
rep(
    "                hidden_states = hidden_states + deepstack_embed",
    "                hidden_states = hidden_states + deepstack_embed\n"
    "            if layer_idx in self.aux_hidden_state_layers:\n"
    "                # P-12: DFlash2/EAGLE3 aux capture. Materialize the completed\n"
    "                # layer output (delayed HC combine — same equivalence the\n"
    "                # deepstack branch relies on), then average over the HC\n"
    "                # streams: the drafter's training semantics (incoai capture\n"
    "                # patch, TP1). features = len(layers) * hidden_size.\n"
    "                if block_output is not None:\n"
    "                    hidden_states = layer.mlp_hyper_connection.combine(\n"
    "                        hidden_states, block_output, injection\n"
    "                    )\n"
    "                    block_output = None\n"
    "                    injection = None\n"
    "                aux_hidden_states.append(\n"
    "                    hidden_states.unflatten(\n"
    "                        -1, (self.config.hc_count, self.config.hidden_size)\n"
    "                    ).mean(dim=-2)\n"
    "                )",
    "C2-capture",
)

# C3. tuple return when capture enabled
rep(
    "            self._mtp_hidden_buffer[:num_tokens].copy_(multi_hidden)\n"
    "        return sample_hidden_states",
    "            self._mtp_hidden_buffer[:num_tokens].copy_(multi_hidden)\n"
    "        if self.aux_hidden_state_layers:\n"
    "            return sample_hidden_states, aux_hidden_states\n"
    "        return sample_hidden_states",
    "C3-return",
)

# D/E. outer classes support the interface
rep(
    "class Qwen3_8FlashNextForCausalLM(\n    nn.Module,\n    HasInnerState,",
    "class Qwen3_8FlashNextForCausalLM(\n    nn.Module,\n    SupportsEagle3,\n    HasInnerState,",
    "D-causallm",
)
rep(
    "class Qwen3_8FlashNextForConditionalGeneration(\n"
    "    Qwen3_5ForConditionalGeneration,\n"
    "    HasInnerState,",
    "class Qwen3_8FlashNextForConditionalGeneration(\n"
    "    Qwen3_5ForConditionalGeneration,\n"
    "    SupportsEagle3,\n"
    "    HasInnerState,",
    "E-condgen",
)

p.write_text(s)
ast.parse(s)
py_compile.compile(str(p), doraise=True)
print("P-12 CAPTURE PORT OK")
