"""Wrap LeRobot 0.5.1 evaluation with single-environment CUDA profiling."""

import json
import os
from functools import wraps
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.scripts.lerobot_eval import main

WARMUP_CALLS = 5


def profile_eval():
    if version("lerobot") != "0.5.1":
        raise RuntimeError("This profiler targets LeRobot 0.5.1.")
    output = Path(os.environ["VLA_PROFILE_OUTPUT"])
    device = torch.device("cuda:0")
    latencies_ms = []
    chunk_calls = 0
    action_steps = 0
    horizon = None
    chunk = SmolVLAPolicy._get_action_chunk
    select = SmolVLAPolicy.select_action

    @wraps(select)
    def count_select(policy, *args, **kwargs):
        nonlocal action_steps
        action = select(policy, *args, **kwargs)
        if action.shape[0] != 1:
            raise RuntimeError("Use --eval.batch_size=1.")
        action_steps += 1
        return action

    @wraps(chunk)
    def time_chunk(policy, *args, **kwargs):
        nonlocal chunk_calls, horizon
        horizon = policy.config.n_action_steps
        chunk_calls += 1
        if chunk_calls <= WARMUP_CALLS:
            return chunk(policy, *args, **kwargs)

        torch.cuda.synchronize(device)
        if not latencies_ms:
            torch.cuda.reset_peak_memory_stats(device)
        start = perf_counter()
        actions = chunk(policy, *args, **kwargs)
        torch.cuda.synchronize(device)
        latencies_ms.append((perf_counter() - start) * 1000)
        return actions

    SmolVLAPolicy.select_action = count_select
    SmolVLAPolicy._get_action_chunk = time_chunk
    try:
        main()
    finally:
        SmolVLAPolicy.select_action = select
        SmolVLAPolicy._get_action_chunk = chunk

    if not latencies_ms:
        raise RuntimeError("Rollout ended before any post-warmup chunk could be measured.")

    profile = {
        "gpu": torch.cuda.get_device_name(device),
        "actions_per_prediction": horizon,
        "simulator_steps": action_steps,
        "model_calls": chunk_calls,
        "model_calls_per_100_steps": 100 * chunk_calls / action_steps,
        "warmup_calls": WARMUP_CALLS,
        "timed_calls": len(latencies_ms),
        "median_chunk_latency_ms": float(np.median(latencies_ms)),
        "p95_chunk_latency_ms": float(np.percentile(latencies_ms, 95)),
        "peak_allocated_pytorch_memory_mib": torch.cuda.max_memory_allocated(device) / 1024**2,
        "chunk_latencies_ms": latencies_ms,
    }
    output.write_text(json.dumps(profile, indent=2) + "\n")
    print(f"Profile saved to {output}", flush=True)


if __name__ == "__main__":
    profile_eval()
