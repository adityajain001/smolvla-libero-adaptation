#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
export MPLBACKEND="${VLA_MPLBACKEND:-Agg}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"

baseline=HuggingFaceVLA/smolvla_libero
seed="${SEED:-42}"
episodes="${EVAL_EPISODES:-1}"
export PATH="$PWD/.venv/bin:$PATH"

case "${1:-}" in
  eval)
    policy="${2:-$baseline}"
    output="${3:-runs/baseline-smoke}"
    command=(lerobot-eval
      "--policy.path=$policy" "--policy.device=cuda"
      --env.type=libero --env.task=libero_spatial '--env.task_ids=[0]'
      --env.control_mode=relative --env.max_parallel_tasks=1
      --eval.batch_size=1 "--eval.n_episodes=$episodes"
      "--seed=$seed" "--output_dir=$output")
    ;;
  train)
    train_episodes="${2:-}"
    if [[ ! "$train_episodes" =~ ^\[[0-9]+(,[0-9]+)*\]$ ]]; then
      echo "Provide verified demonstration episode IDs as a JSON list." >&2
      exit 2
    fi
    output="${3:-runs/adaptation-smoke}"
    steps="${STEPS:-10}"
    command=(lerobot-train
      "--policy.path=$baseline" --policy.device=cuda --policy.push_to_hub=false
      --dataset.repo_id=HuggingFaceVLA/libero "--dataset.episodes=$train_episodes"
      "--steps=$steps" "--save_freq=$steps" --eval_freq=0
      --batch_size=2 --wandb.enable=false
      "--seed=$seed" "--output_dir=$output")
    ;;
  *)
    echo 'Usage: bash experiment.sh eval [checkpoint] [run_dir]' >&2
    echo '       bash experiment.sh train "[episode_id,...]" [run_dir]' >&2
    exit 2
    ;;
esac

printf '%q ' "${command[@]}"
printf '\n'
if [[ "${DRY_RUN:-0}" == 1 ]]; then
  exit 0
fi
if [[ "$(uname -s)" != Linux ]]; then
  echo 'This LIBERO recipe requires Linux with a CUDA GPU. Use DRY_RUN=1 to inspect commands on macOS.' >&2
  exit 2
fi
if [[ -e "$output" ]]; then
  echo "Run directory already exists: $output. Choose a new one." >&2
  exit 2
fi
exec "${command[@]}"
