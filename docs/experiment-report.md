# SmolVLA fine tuning on LIBERO

The published SmolVLA checkpoint succeeded in 7 of 10 trials on a simulated bowl-to-plate task. After 10 training updates on five demonstrations, the adapted checkpoint succeeded in 1 of 10. This measures the outcome of one short adaptation run on one task.

## Project progress

| Milestone | Status |
|---|---|
| Run SmolVLA in LIBERO and establish a baseline | Complete. The published checkpoint succeeded in 7 of 10 trials. |
| Locate and verify task demonstrations | Complete. Five selected episodes were found across four Parquet files. |
| Fine-tune and back up the adapted checkpoint | Complete. Ten optimizer updates ran on five demonstrations. |
| Evaluate the adapted checkpoint | Complete. The adapted checkpoint succeeded in 1 of 10 trials. |
| Review rollout videos | Complete. Visual observations and simulator outcomes are recorded for all 10 episodes. |
| Test generalization, robustness, and inference efficiency | Planned. Test new scene conditions and measure model-only latency and GPU memory. |

## Setup

- **Task** — LIBERO Spatial task 0. Pick up the black bowl between the plate and the ramekin and place it on the plate.
- **Runtime** — Google Colab Tesla T4, Python 3.12, LeRobot 0.5.1.
- **Starting model** — [HuggingFaceVLA/smolvla_libero](https://huggingface.co/HuggingFaceVLA/smolvla_libero), already trained on LIBERO.
- **Evaluation** — 10 episodes per policy, seed 42, relative control, one simulator environment at a time.
- **Adaptation** — Five demonstration episodes totaling 483 frames, 10 optimizer steps, batch size 2. The training log recorded 97,451,872 trainable parameters out of 604,934,176.

## Preparing the demonstrations

The [LIBERO dataset](https://huggingface.co/datasets/HuggingFaceVLA/libero) catalog matched 45 demonstrations to the instruction. For the training smoke test, five episodes were selected. LeRobot initially found zero matching rows because the catalog pointed to a Parquet shard that did not contain those episodes. Inspecting the actual episode IDs in the data shards gave these locations. [Dataset indexing issue](https://huggingface.co/datasets/HuggingFaceVLA/libero/discussions/5)

| Episode IDs | Shard under `data/chunk-000/` |
|---|---|
| 1272 | `file-309.parquet` |
| 1273, 1275 | `file-310.parquet` |
| 1282 | `file-311.parquet` |
| 1300 | `file-314.parquet` |

Training used an explicit `--dataset.root` pointing to a local directory containing `meta/` and those four shards, and `--dataset.episodes=[1272,1273,1275,1282,1300]`. This let LeRobot select rows by episode ID. The training log confirmed all five episodes loaded, and the checkpoint was saved after step 10.

## Evaluation results

| Policy | Successes | Success rate | Total evaluation time |
|---|---:|---:|---:|
| Published SmolVLA | 7/10 | 70% | 32 min 33 s |
| Adapted SmolVLA | 1/10 | 10% | 59 min 45 s |

The success rate fell by 60 percentage points. Total evaluation time includes simulation and varies with episode length, so model-only inference latency remains to be measured.

## Rollout observations

Outcome labels come from the saved simulator metrics. Episode indices are zero-based and match the video filenames.

| Episode index | Published policy | Adapted policy |
|---|---|---|
| 0 | Succeeded. The gripper moved the bowl smoothly to the center of the plate in one attempt. The clip ended before release was visible. | Succeeded. The gripper moved the bowl smoothly onto the plate in one attempt. The clip ended before release was visible. |
| 1 | Failed. The gripper showed more visible movement and missed the bowl. | Failed. The gripper went toward the destination plate and attempted to grasp before picking up the bowl. |
| 2 | Succeeded. The gripper secured the bowl and placed it smoothly on the plate. | Failed. The gripper reached the bowl but closed without catching its edges. Motion appeared faster in the video, and the gripper did not retry. |
| 3 | Failed. The gripper missed the bowl on its first grasp, continued toward the plate, and repeated the placement motion. | Failed. The gripper missed the bowl on its first grasp and made several placement motions over the plate with an empty gripper. |
| 4 | Succeeded. The gripper placed the bowl smoothly in one attempt. | Failed. The gripper missed the bowl on its first grasp, continued toward the plate, and made several placement attempts. |
| 5 | Succeeded. The gripper moved the bowl smoothly onto the plate in one attempt. The clip ended before release was visible. | Failed. The gripper missed the bowl, made several placement attempts, and eventually ended away from the plate. |
| 6 | Succeeded. The gripper placed the bowl smoothly in one attempt. | Failed. The gripper missed the bowl. |
| 7 | Succeeded. The gripper moved the bowl smoothly onto the plate in one attempt. The clip ended before release was visible. | Failed. The gripper missed both the bowl and the plate. |
| 8 | Failed. The gripper missed the bowl, continued toward the plate, then retried and missed the bowl again. | Failed. The gripper missed the bowl. |
| 9 | Succeeded. The gripper moved the bowl smoothly onto the plate in one attempt. The clip ended before release was visible. | Scored as a failure. On visual review, the gripper carried the bowl to the edge of the plate, where it appeared unstable. The placement looked close enough to count on visual inspection. |

Missed grasps recur across the adapted rollouts. In several episodes, the arm continued toward the plate after the grasp had already failed. Episode 9 reached the placement stage and highlights a difference between visual judgment and simulator scoring. The recorded score does not establish why that placement failed. The small evaluation and single training run leave the cause of the overall performance drop unresolved.

## Lower learning rate follow-up

The follow-up restarted from the published checkpoint with a peak learning rate of `1e-5`, using the same five recordings, ten updates, batch size of two, and seed 42. The verified dataset revision was `86958911c0f959db2bbbdb107eb3e17c5f9c798e`. The Kaggle T4 evaluation on LIBERO Spatial task 0 succeeded in **6 of 10 trials (60%)**, with successes on episodes 3, 5, 6, 7, 8, and 9. The evaluation took 31 minutes 20 seconds.

The lower-rate run scored 50 percentage points above the first adaptation and 10 points below the published checkpoint. These are descriptive results from one run per setting. The follow-up moved from Colab to Kaggle, and evaluation duration includes simulation, so the timings do not isolate model speed.

### Lower-rate rollout observations

| Episode | Simulator outcome | Visual observation |
|---|---|---|
| 3 | Success | The gripper carried the bowl over the plate while still holding it. The clip ended before release. From the final position, the bowl appeared likely to land on the plate. |

**Episode 0 visual review.** The simulator scored the episode as a failure. The gripper initially placed the bowl on the plate, then picked it up again and moved it to an unstable-looking position. The clip ended with the bowl still in the gripper and the plate tilted upward to one side. From the final position, the bowl appeared unlikely to stay on the plate if released.

**Episode 1 visual review.** The simulator scored the episode as a failure. The gripper missed the bowl and moved close to the plate while still empty. Unlike episode 2, it reached the vicinity of the plate.

**Episode 2 visual review.** The simulator scored the episode as a failure. The gripper missed the bowl and failed to grasp it. It also missed the plate.

**Episode 3 visual review.** The gripper carried the bowl over the plate and was still holding it when the clip ended. From the final position, the bowl appeared likely to land on the plate if released. The simulator scored the episode as a success.

**Episode 4 visual review.** The gripper missed the bowl and hovered over the plate area without reaching the intended placement side. The simulator scored the episode as a failure.

**Episode 5 visual review.** The simulator scored the episode as a success. The rollout looked similar to episode 3, with the gripper carrying the bowl over the plate.

**Episode 6 visual review.** The simulator scored the episode as a success. The gripper secured the bowl, brought it to the side of the plate, and then shifted it to a more stable-looking position. The clip ended before the bowl was fully released. Based on the final position, the bowl appeared likely to remain stable if released.

**Episode 7 visual review.** The simulator scored the episode as a success. The gripper secured the bowl, placed it on the plate, and visibly released it before the clip ended.

**Episode 8 visual review.** The simulator scored the episode as a success. The rollout looked similar to episode 7, with the gripper securing the bowl and placing it on the plate.

**Episode 9 visual review.** The simulator scored the episode as a success. The gripper grasped the bowl easily and placed it on the plate, similar to episode 8.

**Review coverage.** Visual observations and simulator outcomes are recorded for all 10 episodes.

## Actions per prediction

The same `1e-5` checkpoint was evaluated with five actions executed per prediction on Kaggle T4. Both runs used LIBERO Spatial task 0, seed 42, and 10 episodes.

| Actions per prediction | Successes | Success rate | Total evaluation time | Mean time per episode |
|---|---:|---:|---:|---:|
| 1 | 6/10 | 60% | 31 min 20 s | 188.04 s |
| 5 | 2/10 | 20% | 21 min 49 s | 130.88 s |

The five-action run took about 30% less total time and completed four fewer trials successfully. Evaluation time includes the simulator and depends on rollout length. The separate profile below measures action-chunk latency and peak PyTorch allocation.

### Inference profile on Tesla T4

One rollout per setting used the same checkpoint, task, and evaluation seed. Both ran for 280 simulator steps. Latencies exclude the first five chunk calls and use CUDA synchronization.

| Actions per prediction | Model calls | Calls per 100 steps | Timed calls | Median chunk latency | p95 chunk latency | Peak PyTorch allocation |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 280 | 100 | 275 | 759.8 ms | 784.8 ms | 1,332.5 MiB |
| 5 | 56 | 20 | 51 | 780.5 ms | 803.5 ms | 1,332.5 MiB |

Executing five actions reduced prediction calls by 80%. Each call took about the same time, with a slightly higher median in the five-action sample. Peak allocated PyTorch memory was the same. The timing measures action-chunk generation and excludes simulator work and the surrounding evaluation pipeline. This is one profiled rollout per setting. The separate ten-trial evaluation provides the task success comparison.

**Episode 7 visual comparison.** The two rollouts appeared to start in the same configuration, including the gripper position. With one action per prediction, the gripper placed and released the bowl successfully. With five actions per prediction, the gripper initially placed the bowl on the plate, then disturbed it and the bowl fell off. The simulator scored the one-action rollout as a success and the five-action rollout as a failure.

## Next experiments

Verify matching initial states before drawing episode-by-episode conclusions across runs. Repeat promising settings across training seeds and reserve separate initial states for generalization tests. Repeat the latency and memory measurements across multiple rollouts to assess variability.
