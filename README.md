# SmolVLA adaptation and inference on LIBERO

Part 1 is a one-task study of how fine-tuning and action execution affect a vision-language-action policy. The robot uses camera images, a language instruction, and robot state to pick up a black bowl and place it on a plate in LIBERO Spatial task 0.

## Results

| Policy | Actions per prediction | Successes | Total evaluation time |
|---|---:|---:|---:|
| Published SmolVLA | 1 | 7/10 | 32 min 33 s |
| First adaptation, peak learning rate `1e-4` | 1 | 1/10 | 59 min 45 s |
| Lower-rate adaptation, peak learning rate `1e-5` | 1 | 6/10 | 31 min 20 s |
| Same lower-rate checkpoint | 5 | 2/10 | 21 min 49 s |

Both adaptations used five demonstrations and ten updates. The lower-rate run recovered five successes relative to the first adaptation. For that same checkpoint, executing five actions per prediction reduced total evaluation time by 30% and reduced success from 6/10 to 2/10. In a separate Tesla T4 profile, model calls dropped from 280 to 56 over 280 simulator steps, median chunk latency stayed near 0.77 s, and peak PyTorch allocation was 1,332.5 MiB for both settings.

The results describe one task and one training run per setting. The earlier runs used Colab and the later runs used Kaggle. Total evaluation time includes simulation and varies with episode length.

[Experiment report](docs/experiment-report.md) · [Raw evaluation and profiling JSON](results/) · [Concept notes](docs/concept-revision-notes.md)

[Watch the side-by-side demo](https://github.com/adityajain001/smolvla-libero-adaptation/issues/1) — Episode 7 compares one versus five actions per prediction using the same checkpoint.
## Reproduce the experiment

1. **Baseline.** On Linux with CUDA and Python 3.12, install `requirements.txt` in a virtual environment, then run `bash experiment.sh eval` for one smoke episode. For ten trials, run `EVAL_EPISODES=10 SEED=42 bash experiment.sh eval HuggingFaceVLA/smolvla_libero runs/baseline-10`. If LIBERO asks for a custom dataset folder, answer `N` to accept its default.
2. **Adaptation.** Import [SmolVLA-Kaggle.ipynb](SmolVLA-Kaggle.ipynb), enable an NVIDIA GPU and Internet, and run the cells in order. The notebook checks the five demonstration IDs directly in the four Parquet files because the published metadata points to the wrong file. It trains the lower-rate checkpoint, archives it, and runs evaluation. The verified dataset revision and details of the original adaptation are in the report.
3. **Profiling.** Save the training notebook's output with `smolvla-lr1e-5.tar.gz`, then attach it to [SmolVLA-Kaggle-Profile.ipynb](SmolVLA-Kaggle-Profile.ipynb). Run one rollout per action setting to collect latency, call counts and peak memory. To reproduce the separate ten-trial five-action comparison, use `--policy.n_action_steps=5` and `--eval.n_episodes=10` with the same checkpoint, task and seed.

The raw evaluation JSON preserves original video paths for traceability. Full video archives and model weights are stored separately from the repository.

## Part 2

Evaluate the published and lower-rate checkpoints on matched, held-out starting states, then test a controlled visual disturbance.
