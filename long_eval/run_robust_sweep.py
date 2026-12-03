#!/usr/bin/env python
"""Run the four subgoal-perturbation (tube) experiments on four GPUs.

Only these four jobs are launched:
  radius = 0, 2, 4, 8  (raw latent L2)
  GPU    = 0, 1, 2, 3
"""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("/zr/YCB/LEAP")
EXP = ROOT / "long_eval"
PY = "/opt/conda/envs/splitjepa/bin/python"
RADII = [0.0, 2.0, 4.0, 8.0]
GPUS = [0, 1, 2, 3]
NUM_EVAL = 100
THRESHOLD = 8.0
NOISE_SEED = 2026
STARTS = EXP / "starts/cube_n100_val5_max100_mindist08.json"


def tag(r):
    return f"{r:g}"


def main():
    logdir = EXP / "logs" / "robust_sweep"
    resultdir = EXP / "results" / "robust_sweep"
    logdir.mkdir(parents=True, exist_ok=True)
    resultdir.mkdir(parents=True, exist_ok=True)
    if not STARTS.exists():
        raise FileNotFoundError(STARTS)

    base_env = dict(
        os.environ,
        STABLEWM_HOME="/root/.stable-wm",
        MUJOCO_GL="egl",
        PYTHONUNBUFFERED="1",
    )
    procs = []
    for gpu, radius in zip(GPUS, RADII):
        name = f"r{tag(radius)}"
        outdir = resultdir / name
        cmd = [
            PY, str(EXP / "eval.py"),
            "--num-eval", str(NUM_EVAL),
            "--threshold", str(THRESHOLD),
            "--starts-file", str(STARTS),
            "--noise-radius", str(radius),
            "--noise-seed", str(NOISE_SEED),
            "--output-dir", str(outdir),
            "--device", "cuda:0",
        ]
        env = dict(base_env, CUDA_VISIBLE_DEVICES=str(gpu))
        log = open(logdir / f"{name}.log", "w")
        print(f"[gpu{gpu}] {name}: {' '.join(cmd)}", flush=True)
        procs.append((name, outdir, radius, subprocess.Popen(
            cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
        ), log))

    started = time.time()
    rows = []
    for name, outdir, radius, proc, log in procs:
        code = proc.wait()
        log.close()
        status = "ok" if code == 0 else f"fail({code})"
        print(f"[{name}] {status} elapsed={time.time()-started:.1f}s", flush=True)
        metrics_path = outdir / "metrics.json"
        if metrics_path.exists():
            d = json.loads(metrics_path.read_text())
            s = d["summary"]
            rows.append({
                "radius": radius,
                "method": d["method"],
                "success_rate": s["success_rate"],
                "successes": s["successes"],
                "num_eval": s["num_eval"],
                "steps_per_task": s["steps_per_task"],
                "steps_success_only": s["steps_success_only"],
                "subgoal_reach_g1": s["subgoal_reach_rate"][0],
                "subgoal_reach_g2": s["subgoal_reach_rate"][1],
                "subgoal_reach_g3": s["subgoal_reach_rate"][2],
                "plan_time_s": s["plan_time_s"],
                "wall_s": s["wall_s"],
                "status": status,
            })
        else:
            rows.append({
                "radius": radius, "method": name,
                "success_rate": None, "successes": None,
                "num_eval": NUM_EVAL, "steps_per_task": None,
                "steps_success_only": None,
                "subgoal_reach_g1": None, "subgoal_reach_g2": None,
                "subgoal_reach_g3": None, "plan_time_s": None,
                "wall_s": None, "status": status,
            })

    rows.sort(key=lambda x: x["radius"])
    (resultdir / "robust_summary.json").write_text(json.dumps(rows, indent=2))
    fields = list(rows[0].keys()) if rows else []
    with open(resultdir / "robust_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    print("\n=== robust subgoal perturbation sweep ===")
    print(f"{'radius':>8} {'success':>10} {'steps/task':>12} "
          f"{'g1/g2/g3':>18} {'plan_s':>8}")
    for r in rows:
        print(
            f"{r['radius']:>8g} "
            f"{str(r['success_rate']):>10} "
            f"{str(r['steps_per_task']):>12} "
            f"{str((r['subgoal_reach_g1'], r['subgoal_reach_g2'], r['subgoal_reach_g3'])):>18} "
            f"{str(r['plan_time_s']):>8}"
        )
    print(f"\nsaved {resultdir / 'robust_summary.json'}")
    print(f"saved {resultdir / 'robust_summary.csv'}")


if __name__ == "__main__":
    main()
