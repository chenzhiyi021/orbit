#!/usr/bin/env bash
# Qwen3-1.7B non-thinking teacher SFT with LoRA rank 2: the D1 teacher-SFT donor recipe
# (ID_RUN_MAP_FINAL.json D1.actual_training_configuration) run for 100 steps.
#
#   LoRA r2 / alpha 2 on all linears, A and B both trained (Orbit's fused QKV and gate-up:
#   1,835,008 parameters); lr 3.2e-4 constant, no warmup; Adam(0.9, 0.999), wd 0, clip 1.0;
#   256 sequences per step, 100 steps (25,600 rows, read in file order, no shuffle); seed 42.
#
# Data: a tools/generate_teacher_sft_data.py jsonl ({"messages": [...]}), by default the Qwen3-4B-
# Instruct-2507 teacher bank on openreasoning_mixed_100k with truncated answers removed and domains
# balanced. The prompt is rendered with add_generation_prompt=True and enable_thinking=false (it ends
# in an empty <think></think> block, exactly like an on-policy rollout) and the loss covers the
# teacher content + EOS (--loss-mask-type generation_prompt). The launcher does not truncate: D1's
# caps (prompt <= 4096, total <= 12288 tokens) must hold in the data, and MAX_TOKENS_PER_GPU must fit
# the longest row.
#
# Derived from run-qwen3-1_7b-bf16-sft-openmathreasoning-100step.sh (same SFT path: --debug-train-only,
# no SGLang engines). Differences: LoRA r2/alpha2 and lr 3.2e-4 are the defaults (no full-FT branch,
# so the alpha=32 default of the OMR launcher cannot slip in), single GPU, saves every 10 steps,
# W&B off unless ENABLE_WANDB=1, and two speed switches:
#   RECOMPUTE=none|selective|full   activation recomputation (default none). none keeps every layer's
#                                   activations (about +1/3 faster than full, most memory); selective
#                                   recomputes only the attention core; full = the OMR launcher's
#                                   setting (every layer, --recompute-method uniform).
#   CUDA_GRAPH=1|0                  keep (default) or drop --cuda-graph-impl local / --cuda-graph-scope
#                                   full_iteration.
# Changing RECOMPUTE, CUDA_GRAPH or MAX_TOKENS_PER_GPU only changes how a step is computed, not the
# 256-row step, its loss or its gradient (up to floating-point order).
#
#   bash examples/sft/run-qwen3-1_7b-bf16-sft-teacher-lora-r2-100step.sh
#   RECOMPUTE=selective MAX_TOKENS_PER_GPU=32768 bash examples/sft/run-qwen3-1_7b-bf16-sft-teacher-lora-r2-100step.sh
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ORBIT_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
source "${ORBIT_ROOT}/scripts/lib/tool_env.sh"
source "${ORBIT_ROOT}/scripts/lib/common.sh"

# === Recipe identity ===
LORA_RANK="${LORA_RANK:-2}"
LORA_ALPHA="${LORA_ALPHA:-2}"
LR="${LR:-3.2e-4}"
LAUNCHER_NAME=${LAUNCHER_NAME:-teacher_sft_lora_r${LORA_RANK}_lr${LR}_100step}
WANDB_PROJECT=${WANDB_PROJECT:-orbit-release}
WANDB_GROUP=${WANDB_GROUP:-${LAUNCHER_NAME}}
ENABLE_WANDB="${ENABLE_WANDB:-0}"   # read by scripts/lib/wandb.sh; 0 drops every --wandb flag
PRECISION_PROFILE=bf16
ORBIT_ENTRYPOINT="${ORBIT_ENTRYPOINT:-${ORBIT_ROOT}/train.py}"
RUN_LOG="${RUN_LOG:-${ORBIT_ROOT}/logs/${LAUNCHER_NAME}_$(date +%Y%m%d_%H%M%S).log}"

# === Paths ===
HF_CKPT="${HF_CKPT:-/mnt/L202500431/models/qwen3-1.7b}"
MEGATRON_LOAD="${MEGATRON_LOAD:-/mnt/L202500431/models/megatron_ckpt/qwen3-1.7b}"
SAVE_DIR="${SAVE_DIR:-${ORBIT_ROOT}/orbit_ckpts/${LAUNCHER_NAME}}"
TRAIN_JSONL="${TRAIN_JSONL:-/mnt/L202500431/orbit/data/sft/openreasoning_mixed_100k/train_noTrunc_bal76800.jsonl}"

# === Resources ===
GPUS_PER_NODE=${GPUS_PER_NODE:-1}
RAY_NUM_CPUS=${RAY_NUM_CPUS:-32}

# === Model args ===
source "${ORBIT_ROOT}/orbit_plugins/model_args/qwen3-1.7B.sh"   # provides MODEL_ARGS=(...)

# === Training schedule ===
NUM_ROLLOUT="${NUM_ROLLOUT:-100}"
ROLLOUT_BATCH_SIZE="${ROLLOUT_BATCH_SIZE:-256}"
GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-256}"

# === ARGS arrays ===
COLOCATE_ARGS=( --colocate )

CKPT_ARGS=(
    --hf-checkpoint "${HF_CKPT}"
    --load "${MEGATRON_LOAD}"
    --save "${SAVE_DIR}"
    --save-interval "${SAVE_INTERVAL:-10}"
    --no-save-optim
    --no-save-rng
    --megatron-to-hf-mode bridge
)

ROLLOUT_ARGS=(
    --prompt-data "${TRAIN_JSONL}"
    --input-key messages
    --rollout-function-path orbit.rollout.sft_rollout.generate_rollout
    --loss-mask-type "${LOSS_MASK_TYPE:-generation_prompt}"
    --apply-chat-template-kwargs '{"enable_thinking": false}'
    --num-rollout "${NUM_ROLLOUT}"
    --rollout-batch-size "${ROLLOUT_BATCH_SIZE}"
    --n-samples-per-prompt 1
    --global-batch-size "${GLOBAL_BATCH_SIZE}"
)
# D1 reads the bank in file order -> no --rollout-shuffle.

OPTIMIZER_ARGS=(
    --optimizer adam
    --lr "${LR}"
    --lr-decay-style constant
    --weight-decay "${WEIGHT_DECAY:-0.0}"
    --clip-grad "${MAX_GRAD_NORM:-1.0}"
    --adam-beta1 0.9
    --adam-beta2 0.999
)

RL_ARGS=()

LOSS_ARGS=(
    # SFT without SGLang rollout engines; data comes from orbit.rollout.sft_rollout.
    --debug-train-only
    --loss-type sft_loss
    --disable-compute-advantages-and-returns
    --calculate-per-token-loss
)

WANDB_ARGS=(
    --use-wandb
    --wandb-project "${WANDB_PROJECT}"
    --wandb-group "${WANDB_GROUP}"
    --disable-wandb-random-suffix
)

PERF_ARGS=(
    --tensor-model-parallel-size "${TENSOR_MODEL_PARALLEL_SIZE:-1}"
    --pipeline-model-parallel-size "${PIPELINE_MODEL_PARALLEL_SIZE:-1}"
    --context-parallel-size "${CONTEXT_PARALLEL_SIZE:-1}"
    --expert-model-parallel-size "${EXPERT_MODEL_PARALLEL_SIZE:-1}"
    --expert-tensor-parallel-size "${EXPERT_TENSOR_PARALLEL_SIZE:-1}"
    --use-dynamic-batch-size
    --max-tokens-per-gpu "${MAX_TOKENS_PER_GPU:-16384}"
    --sequence-parallel
)

RECOMPUTE="${RECOMPUTE:-none}"
case "${RECOMPUTE}" in
    none) ;;
    selective) PERF_ARGS+=( --recompute-granularity selective ) ;;
    full) PERF_ARGS+=(
            --recompute-granularity full
            --recompute-method uniform
            --recompute-num-layers "${RECOMPUTE_NUM_LAYERS:-1}"
        ) ;;
    *) echo "RECOMPUTE must be none, selective or full (got '${RECOMPUTE}')" >&2; exit 1 ;;
esac

EVAL_ARGS=()
SGLANG_ARGS=()

MISC_ARGS=(
    --seed "${SEED:-42}"
    --attention-dropout 0.0
    --hidden-dropout 0.0
    --attention-backend flash
    --accumulate-allreduce-grads-in-fp32
    --attention-softmax-in-fp32
    --no-offload-train
    --no-offload-train-async
    --te-rng-tracker
    --no-check-for-nan-in-loss-and-grad
)

CUDA_GRAPH="${CUDA_GRAPH:-1}"
if is_true "${CUDA_GRAPH}"; then
    MISC_ARGS+=( --cuda-graph-impl local --cuda-graph-scope full_iteration )
elif ! is_false "${CUDA_GRAPH}"; then
    echo "CUDA_GRAPH must be 1 or 0 (got '${CUDA_GRAPH}')" >&2; exit 1
fi

if ! is_true "${SFT_GRADIENT_ACCUMULATION_FUSION:-0}"; then
    MISC_ARGS+=( --no-gradient-accumulation-fusion )
fi

DEBUG_ARGS=()

PEFT_ARGS=(
    --peft-method lora
    --peft-variant standard
    --lora-rank "${LORA_RANK}"
    --lora-alpha "${LORA_ALPHA}"
    --lora-dropout 0.0
    --target-modules all-linear
)

echo "[teacher-sft] LoRA r${LORA_RANK}/alpha${LORA_ALPHA} lr=${LR} constant, ${NUM_ROLLOUT} steps x ${GLOBAL_BATCH_SIZE}," \
     "GPUs=${GPUS_PER_NODE}, RECOMPUTE=${RECOMPUTE}, CUDA_GRAPH=${CUDA_GRAPH}, MAX_TOKENS_PER_GPU=${MAX_TOKENS_PER_GPU:-16384}," \
     "W&B=${ENABLE_WANDB}, data=${TRAIN_JSONL}"

source "${ORBIT_ROOT}/scripts/lib/launcher.sh"
