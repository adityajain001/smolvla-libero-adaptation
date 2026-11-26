# AI engineering revision notes from the SmolVLA project

## Running code

- **CLI** means command-line interface. `codex` starts an assistant in Terminal. `lerobot-train` and `lerobot-eval` run the robotics experiment. In a notebook, `!` runs a shell command and `%%bash` runs a whole cell through Bash.
- **Dry run** previews the command the script would execute. Our `DRY_RUN=1` prints the LeRobot options and exits before running the simulator.
- **stdout and stderr** are two output streams. Kaggle displayed the metrics on stdout and LeRobot's logs on a pink stderr background. Read the log level and the traceback to determine what happened.
- **Elapsed time** is the wall-clock time spent waiting for a cell or run. A command can also log the duration of one specific stage, such as evaluation.

## Hardware and cloud notebooks

- **CPU** handles general-purpose work such as reading files, preparing batches, and coordinating simulation. **GPU** accelerates parallel math such as SmolVLA's training and action predictions.
- **GPU memory** holds the active model and tensors. **System RAM** holds data and programs in use by the host. **Disk** holds files such as datasets, environments, and checkpoints.
- **NVIDIA T4** is a data-center GPU model. Kaggle assigned two separate T4s. This experiment uses one. A single 0% utilization reading can occur between bursts of GPU work.
- **Runtime** is the remote machine session running the notebook. **Environment** is the starting software image and its libraries. **Persistence** controls what Kaggle can carry between interactive sessions. Save important checkpoints and results as notebook version outputs and verify them in the Output tab.
- **GPU quota** is an access allowance. Kaggle's quota display tracks GPU session time. Colab uses dynamic free-tier access limits and measures paid usage in compute units. These are separate from file storage and GPU utilization.
- **MB and GB** use powers of 1,000. **MiB and GiB** use powers of 1,024. For example, 1 MiB is 1,048,576 bytes.

## Data and training

- **Vision-language-action model (VLA)** takes visual observations, a language instruction, and robot state, and predicts robot actions. **LIBERO** provides the simulated task and checks its success conditions.
- **Task ID** identifies a simulator challenge. **Demonstration episode IDs** identify recordings to learn from. We used recordings 1272, 1273, 1275, 1282, and 1300. The ten evaluation episodes were ten attempts made by the policy in simulation.
- **Parquet shard** is one file containing a portion of the dataset. The metadata catalog gave the wrong shard locations. Reading the actual `episode_index` values located all five recordings across four shards.
- **Fine-tuning** updates weights starting from a pretrained checkpoint. One **optimizer step** uses one batch to compute a weight update. Our batch size was 2, and 10 steps used 20 sample slots across the five recordings. Each recording contains many possible samples.
- **Learning rate** controls the scale of optimizer updates. A **scheduler** changes it over the course of training. We compared peak settings of `1e-4` and `1e-5` using the same five recordings and 10 updates.
- **Checkpoint** is a saved model state. The model archive contains the files needed to load the policy for evaluation. The separate results archive contains metrics and videos. A `.tar.gz` packages and compresses files for storage or transfer.

## Evaluation and inference efficiency

- **Inference** means running the trained model to make predictions with its weights fixed. **Evaluation** runs the policy in the simulator and measures whether its actions complete the task.
- **Smoke test** checks that the model loads and can run an episode. A one-episode outcome is useful for checking integration. Compare task success across the full set of trials.
- **Baseline** is the reference model. Our published checkpoint scored **7/10**, the first adapted checkpoint scored **1/10**, and the `1e-5` checkpoint scored **6/10** on LIBERO Spatial task 0.
- **Controlled comparison** changes one setting while keeping other settings fixed where possible. For rollout comparisons, verify the starting scenes match. Record changes in runtime or hardware when interpreting timing.
- **Simulator score and video observation** answer different questions. The simulator records success or failure. The video can show how a failure happened. For example, the `1e-5` policy placed the bowl in episode 0, then picked it up again and ended with the plate tilted.
- **Inference efficiency** is the time and computing resources a trained model needs to make predictions. Measure latency per action prediction or chunk, peak GPU memory, and task success together. Whole-run evaluation time also includes simulation and can vary with episode length.
- **Actions per prediction** controls how many actions from a predicted sequence the robot executes before requesting a new prediction. Executing five instead of one can reduce model calls, with fewer chances to react to fresh observations. The proposed experiment measures how that affects elapsed runtime and task success.

## Interview questions about the experiment

**What engineering decisions did this project help you make?** I tested a training decision and a deployment decision. On LIBERO Spatial task 0, the published checkpoint scored 7/10. The first adaptation scored 1/10, and a follow-up with a lower peak learning rate scored 6/10. With the lower-rate checkpoint held fixed, executing five actions per prediction shortened total evaluation time by about 30% and reduced success from 6/10 to 2/10. I would use one action per prediction for this task when completing it is the priority.

**Why change the learning rate?** I wanted to see if smaller weight updates on five demonstrations would preserve more of the pretrained behavior. Both runs started from the published checkpoint and used the same demonstrations, batch size, and number of updates. The lower-rate run recovered five successes relative to the first adaptation and finished one success below the published baseline. One training run per setting and a change from Colab to Kaggle limit what I can attribute to learning rate alone.

**Why change the number of actions per prediction?** SmolVLA returns a sequence of actions. Executing five before requesting a new prediction reduces how often the model runs and how often it can react to fresh observations. This tests a deployment trade-off using fixed weights. End-to-end evaluation time includes simulator work and depends on episode length. To isolate inference efficiency, I would time the model calls and measure peak GPU memory separately.

**What do rollout videos add to a success rate?** The aggregate score measures how often the task succeeds. A video can reveal the stage where a particular attempt fails. In episode 7, the five-action policy placed the bowl on the plate, then disturbed it and the bowl fell off. That is evidence about this rollout. A full review with consistent labels would be useful if I wanted to estimate how often that failure occurred.

## Reading the inference profile

- **Simulator step** is one application of a robot action in the virtual scene. In this single-environment evaluation, one action advances the simulator one step.
- **Model call** generates a fresh sequence of actions from the current observation. **Calls per 100 simulator steps** is a normalized rate. Executing one action per prediction gives about 100 calls per 100 steps. Executing five gives about 20 in an uninterrupted rollout.
- **Median prediction latency** is the middle time after sorting measured model calls from fastest to slowest. **P95 prediction latency** is a time threshold that about 95% of calls fall at or below. For example, a median of 100 ms and p95 of 160 ms mean a typical call took about 100 ms and only about 5% took longer than 160 ms. These are example numbers.
- **Peak allocated GPU memory** is the highest memory PyTorch had allocated during the measured part of the rollout, including the loaded model. The profile skips the first five model calls for timing to reduce startup effects.
- The profiling experiment reuses the same weights for both settings. The key question is whether the faster evaluation came from fewer calls, faster calls, or both.

**What did the profile show?** Both rollouts took 280 simulator steps. Executing five actions per prediction reduced model calls from 280 to 56, while median chunk latency stayed near 0.77 seconds and peak PyTorch allocation was unchanged. The measured savings came from needing fewer predictions. The separate ten-trial test showed the cost in success rate.

## Recall questions

1. Why did 10 training updates take much less time than 10 evaluation episodes?
2. How did we prove that the five demonstrations were in different files from the ones the catalog pointed to?
3. Why did we restart from the published checkpoint to test `1e-5`?
4. Which files would you need to rerun an evaluation, and which would you need to review an existing evaluation?
5. Why might fewer model calls speed up the rollout and also change its success rate?
6. What would you measure to distinguish model inference latency from total simulator time?
