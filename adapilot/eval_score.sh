#!/bin/bash
set -e
cd "$(dirname "$0")/.."

export PYTHONUNBUFFERED=1
export CLIP_MODEL_PATH="${CLIP_MODEL_PATH:-models/clip-vit-large-patch14}"
export HPS_MODEL_DIR="${HPS_MODEL_DIR:-models/HPSv2}"
export GDINO_MODEL_PATH="${GDINO_MODEL_PATH:-models/GroundingDINO}"
export QWEN4_API_BASE="${QWEN4_API_BASE:-}"
export QWEN4_MODEL="${QWEN4_MODEL:-Qwen4-35B-A3B-FP8}"

RESULT_ROOT="${RESULT_ROOT:-results/eval}"
WORKERS="${WORKERS:-32}"
export QWEN4_REFERENCE_CACHE_DIR="${QWEN4_REFERENCE_CACHE_DIR:-$RESULT_ROOT/.qwen4-references}"

flags=()
for flag in "${USE_LLM_OCR---use_llm_ocr}" "${USE_GDINO---use_gdino}" \
            "${USE_AESTHETIC---use_aesthetic}" "${USE_REALISM_PHYSICS---use_realism_physics}"; do
    [ -z "$flag" ] || flags+=("$flag")
done
if [ "${SKIP_EXISTING:-0}" = 1 ]; then
    flags+=(--skip_existing)
fi

success=0
failed=0
for dataset in "$RESULT_ROOT"/*; do
    [ -d "$dataset" ] || continue
    manifest=
    for candidate in "$dataset"/eval_output.json "$dataset"/val_raw*.json; do
        [ -f "$candidate" ] || continue
        if [[ "$manifest" =~ _step([0-9]+)\.json$ ]]; then
            current_step="${BASH_REMATCH[1]}"
            if [[ ! "$candidate" =~ _step([0-9]+)\.json$ ]] ||
               ((10#${BASH_REMATCH[1]} <= 10#$current_step)); then
                continue
            fi
        fi
        manifest="$candidate"
    done
    [ -n "$manifest" ] || continue
    if python -m adapilot.eval_metrics --json_path "$manifest" \
        --output_path "$dataset/eval_metrics.json" --workers "$WORKERS" "${flags[@]}"; then
        success=$((success + 1))
    else
        failed=$((failed + 1))
    fi
done

echo "Evaluation complete: $success succeeded / $failed failed"
if [ "$failed" -ne 0 ] || [ "$success" -eq 0 ]; then
    exit 1
fi

python - "$RESULT_ROOT" <<'PYEOF'
import json
from pathlib import Path
import sys

from adapilot.eval_metrics import write_summary

root = Path(sys.argv[1])
rows = []
for path in sorted(root.glob("*/eval_metrics.json")):
    with path.open(encoding="utf-8") as file:
        data = json.load(file)
    scores = data.get("summary", {}).get("__all__")
    if scores and data.get("config", {}).get("evaluator") == "qwen4" and not data.get("failed_samples"):
        rows.append({"dataset": path.parent.name, **scores})
output = write_summary(rows, root / "all_datasets_summary.xlsx")
print(f"[summary] Saved: {output}")
PYEOF
