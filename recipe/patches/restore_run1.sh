#!/usr/bin/env bash
# restore_run1.sh — roll serve-flashstates.sh back to the VERIFIED run-1 winner
# (k=3, 65k slice int4 head, FP8 drafter experts, QSA index sharing, metrics).
# Removes ALL run-4 changes (seqs 32, batched 4096, async-scheduling,
# expandable_segments, workers 64, dynamic-K) implicated in the host hang.
set -euo pipefail
cd ~
cp serve-flashstates.sh serve-flashstates.sh.bak-run4-hung
cp serve-flashstates.sh.bak-prethroughput serve-flashstates.sh
python3 - <<'EOF'
import pathlib
p = pathlib.Path("/home/rendel/serve-flashstates.sh")
s = p.read_text()
def rep(old, new, n=1):
    global s
    assert s.count(old) == n, (old[:60], s.count(old))
    s = s.replace(old, new)
rep("  -e VLLM_MTP_DRAFT_HEAD=int4\n",
    "  -e VLLM_MTP_DRAFT_HEAD=int4\n  -e VLLM_DRAFTER_EXPERTS_FP8=1\n")
rep('"disable_eagle_block_drop":true}',
    '"disable_eagle_block_drop":true,"index_share_for_mtp_iteration":true}')
rep("  --mamba-frontier-checkpoint\n",
    "  --mamba-frontier-checkpoint\n  --per-request-spec-decode-metrics detailed\n")
p.write_text(s)
print("RUN1 WINNER RESTORED")
EOF
bash -n serve-flashstates.sh && echo SYNTAX_OK
echo "Now: docker stop flashstates (if running), then SPEC=1 bash ~/serve-flashstates.sh CONFIRM=1"
