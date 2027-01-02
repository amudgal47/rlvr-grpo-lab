#!/usr/bin/env bash
set -euo pipefail

# Reproducible free-tier Kaggle/Colab T4 GRPO ablation driver ($0.00 cost).
# Usage:
#   bash scripts/run_free_gpu_ablation.sh --mode smoke
#   bash scripts/run_free_gpu_ablation.sh --mode full --out reports/grpo_ablation_results.json
#   bash scripts/run_free_gpu_ablation.sh --mode full --hf-repo-id user/qwen3-0.6b-rlvr-lora

MODE="smoke"
MAX_STEPS="20"
KL_COEF="0.04"
SEED="42"
PRECISION="fp16"
HF_REPO_ID=""

if [[ -d "/kaggle/working" ]]; then
  OUT_PATH="/kaggle/working/grpo_ablation_results.json"
  OUTPUT_ROOT="/kaggle/working/grpo-runs"
else
  OUT_PATH="reports/grpo_ablation_results.json"
  OUTPUT_ROOT="outputs/free-t4-grpo"
fi

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode) MODE="$2"; shift 2 ;;
    --max-steps) MAX_STEPS="$2"; shift 2 ;;
    --kl-coef) KL_COEF="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    --precision) PRECISION="$2"; shift 2 ;;
    --out) OUT_PATH="$2"; shift 2 ;;
    --hf-repo-id) HF_REPO_ID="$2"; shift 2 ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

export PYTORCH_ALLOC_CONF="expandable_segments:True"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

echo "=== rlvr-grpo-lab Free T4 Ablation ==="
echo "mode=${MODE} max_steps=${MAX_STEPS} kl_coef=${KL_COEF} precision=${PRECISION} seed=${SEED}"
echo "executor=subprocess (Kaggle/Colab notebooks lack nested Docker daemon)"
echo "out=${OUT_PATH}"

if [[ "${MODE}" == "smoke" ]]; then
  python3 -m rlvr_lab.train.train_grpo \
    --reward sparse \
    --executor subprocess \
    --precision "${PRECISION}" \
    --no-use-liger-kernel \
    --kl-coef "${KL_COEF}" \
    --seed "${SEED}" \
    --output-dir "${OUTPUT_ROOT}/smoke" \
    --smoke-test
  echo "Smoke test passed."
  exit 0
fi

if [[ "${MODE}" != "full" ]]; then
  echo "Unsupported --mode '${MODE}'; choose 'smoke' or 'full'." >&2
  exit 2
fi

for REWARD in sparse shaped; do
  echo "=== Training reward=${REWARD} (${MAX_STEPS} steps) ==="
  python3 -m rlvr_lab.train.train_grpo \
    --reward "${REWARD}" \
    --executor subprocess \
    --precision "${PRECISION}" \
    --no-use-liger-kernel \
    --kl-coef "${KL_COEF}" \
    --max-steps "${MAX_STEPS}" \
    --seed "${SEED}" \
    --output-dir "${OUTPUT_ROOT}/${REWARD}" \
    --no-smoke-test
done

if [[ -n "${HF_REPO_ID}" && -n "${HF_TOKEN:-}" ]]; then
  echo "=== Opt-in HF Hub upload enabled: ${HF_REPO_ID} ==="
  python3 -c '
import os, sys
from huggingface_hub import HfApi
repo_id = sys.argv[1]
folder = sys.argv[2]
api = HfApi(token=os.environ["HF_TOKEN"])
api.create_repo(repo_id=repo_id, exist_ok=True)
api.upload_folder(folder_path=folder, repo_id=repo_id, repo_type="model")
print("Uploaded LoRA adapter to", repo_id)
' "${HF_REPO_ID}" "${OUTPUT_ROOT}/sparse"
else
  echo "=== Skipping HF Hub upload (set HF_TOKEN + --hf-repo-id to opt in) ==="
fi

echo "Done. Evaluate checkpoints & populate ${OUT_PATH} via notebooks/grpo_qwen3_0.6b_free_t4.ipynb"
