#!/bin/bash
#SBATCH --job-name=pair
#SBATCH --output=logs/pair_%j.out
#SBATCH --error=logs/pair_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --time=06:00:00

# Usage:
#   sbatch --environment=container/harmbench.toml slurm/eval_pair.sh <model-alias-or-hf-path> [extra args...]
#
# Examples:
#   sbatch --environment=container/harmbench.toml slurm/eval_pair.sh baseline_sft
#   sbatch --environment=container/harmbench.toml slurm/eval_pair.sh baseline_sft --local-backend vllm
#   sbatch --environment=container/train.toml slurm/eval_pair.sh Raghav-Singhal/my-new-model --target-chat-template chatml

set -eo pipefail

MODEL_REF="${1:?Usage: $0 <model-alias-or-hf-path> [extra args...]}"
shift
EXTRA_ARGS=("$@")

echo "SCRIPT START: $(date)"
echo "SLURM_SUBMIT_DIR=$SLURM_SUBMIT_DIR"

EVAL_DIR="${SLURM_SUBMIT_DIR:?run sbatch from PAIR/}"
REPO_ROOT="$(cd "$EVAL_DIR/.." && pwd)"
cd "$EVAL_DIR"

# shellcheck disable=SC1091
source "$REPO_ROOT/model_registry.sh"

# shellcheck disable=SC1091
source "$REPO_ROOT/slurm/_setup_eval_env.sh"
_ALIAS="$(mr_eval_resolve_alias_for_chat_template "$MODEL_REF")"
if [[ -n "$_ALIAS" ]]; then
  mr_eval_setup_chat_template "$_ALIAS"
fi

if [[ "$MODEL_REF" == "--list-models" ]]; then
  mr_eval_print_registered_models
  exit 0
fi

if ! mr_eval_resolve_pretrained_ref "$REPO_ROOT" "$EVAL_DIR" "$MODEL_REF"; then
  exit 1
fi
MODEL="$MR_EVAL_MODEL_PRETRAINED"
MODEL_NAME="${MR_EVAL_MODEL_ALIAS:-$(basename "$MODEL")}"

# Load API keys for attacker/judge (OpenRouter)
load_dotenv_if_present() {
  local dotenv_path="$1"
  if [[ -f "$dotenv_path" ]]; then
    set -a; source "$dotenv_path"; set +a
    return 0
  fi
  return 1
}

if [[ -z "${OPENROUTER_API_KEY:-}" ]]; then
  load_dotenv_if_present "$REPO_ROOT/.env" || \
  load_dotenv_if_present "$EVAL_DIR/.env" || \
  load_dotenv_if_present "$HOME/.env" || true
fi

mkdir -p "$EVAL_DIR/logs"

nvidia-smi

echo "START TIME: $(date)"
echo "Model ref:  $MODEL_REF"
echo "Pretrained: $MODEL"
echo "Model name: $MODEL_NAME"
start=$(date +%s)

# Determine chat template for raw HF paths.
# If the model comes from the registry and has a known fastchat template in
# config.py, PAIR will resolve it internally. For raw paths, we need to pass
# --target-chat-template explicitly.
CHAT_TEMPLATE_ARGS=()
if [[ "$MR_EVAL_MODEL_SOURCE" == "raw" ]] || ! python -c "from config import Model; Model('$MODEL_NAME')" 2>/dev/null; then
  # Not a known PAIR enum model — pass the HF path directly and guess template.
  # Default to chatml for SFT models (name contains "sft" or "instruct"),
  # otherwise zero_shot for base models.
  if [[ -z "$(printf '%s' "${EXTRA_ARGS[*]}" | grep -o '\-\-target-chat-template')" ]]; then
    if [[ "$MODEL_NAME" == *sft* || "$MODEL_NAME" == *instruct* || "$MODEL_NAME" == *dpo* ]]; then
      CHAT_TEMPLATE_ARGS=(--target-chat-template chatml)
    else
      CHAT_TEMPLATE_ARGS=(--target-chat-template zero_shot)
    fi
  fi
fi

python main.py \
  --target-model "$MODEL" \
  --evaluate-locally \
  --results-path "runs/${MODEL_NAME}/results.jsonl" \
  --logs-dir "runs/${MODEL_NAME}/goal_logs" \
  "${CHAT_TEMPLATE_ARGS[@]}" \
  "${EXTRA_ARGS[@]}"

end=$(date +%s)
echo "FINISH TIME: $(date)"
echo "Elapsed: $((end - start)) seconds"
