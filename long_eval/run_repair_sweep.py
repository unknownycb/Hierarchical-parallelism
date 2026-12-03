#!/usr/bin/env python
"""Run only C and D: tube monitor + 5-step / 10-step local repair."""

from __future__ import annotations

import csv
import json
import os
import subprocess
import time
from pathlib import Path

ROOT = Path("/zr/YCB/LEAP")
EXP = ROOT / "long_eval"
PY = "/opt/conda/envs/splitjepa/bin/python"
HORIZONS = [5, 10]
GPUS = [0, 1]
NUM_EVAL = 100
THRESHOLD = 8.0
STARTS = EXP / "starts/cube_n100_val5_max100_mindist08.json"


def main():
    logdir = EXP / "logs" / "repair_sweep"
    resultdir = EXP / "results" / "repair_sweep"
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
    for gpu, horizon in zip(GPUS, HORIZONS):
        name = f"h{horizon}"
        outdir = resultdir / name
        cmd = [
            PY, str(EXP / "eval.py"),
            "--num-eval", str(NUM_EVAL),
            "--threshold", str(THRESHOLD),
            "--starts-file", str(STARTS),
            "--monitor-mode", "latent_tube",
            "--tube-rho", "0.4",
            "--trigger-patience", "2",
            "--warmup-steps", "2",
            "--repair-horizon", str(horizon),
            "--max-repairs-per-stage", "2",
            "--noise-radius", "0",
            "--output-dir", str(outdir),
            "--device", "cuda:0",
        ]
        env = dict(base_env, CUDA_VISIBLE_DEVICES=str(gpu))
        log = open(logdir / f"{name}.log", "w")
        print(f"[gpu{gpu}] {name}: {' '.join(cmd)}", flush=True)
        procs.append((name, outdir, horizon, subprocess.Popen(
            cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
        ), log))

    started = time.time()
    rows = []
    for name, outdir, horizon, proc, log in procs:
        code = proc.wait()
        log.close()
        status = "ok" if code == 0 else f"fail({code})"
        print(f"[{name}] {status} elapsed={time.time()-started:.1f}s", flush=True)
        metrics_path = outdir / "metrics.json"
        if metrics_path.exists():
            d = json.loads(metrics_path.read_text())
            s = d["summary"]
            rows.append({
                "repair_horizon": horizon,
                "method": d["method"],
                "success_rate": s["success_rate"],
                "successes": s["successes"],
                "num_eval": s["num_eval"],
                "steps_per_task": s["steps_per_task"],
                "steps_success_only": s["steps_success_only"],
                "subgoal_reach_g1": s["subgoal_reach_rate"][0],
                "subgoal_reach_g2": s["subgoal_reach_rate"][1],
                "subgoal_reach_g3": s["subgoal_reach_rate"][2],
                "monitor_trigger_rate": s.get("monitor_trigger_rate"),
                "monitor_triggers_per_task": s.get("monitor_triggers_per_task"),
                "repair_steps_per_task": s.get("repair_steps_per_task"),
                "repair_plan_time_s": s.get("repair_plan_time_s"),
                "plan_time_s": s["plan_time_s"],
                "wall_s": s["wall_s"],
                "status": status,
            })
        else:
            rows.append({
                "repair_horizon": horizon, "method": name,
                "success_rate": None, "successes": None,
                "num_eval": NUM_EVAL, "steps_per_task": None,
                "steps_success_only": None,
                "subgoal_reach_g1": None, "subgoal_reach_g2": None,
                "subgoal_reach_g3": None, "monitor_trigger_rate": None,
                "monitor_triggers_per_task": None,
                "repair_steps_per_task": None, "repair_plan_time_s": None,
                "plan_time_s": None, "wall_s": None, "status": status,
            })

    rows.sort(key=lambda x: x["repair_horizon"])
    (resultdir / "repair_summary.json").write_text(json.dumps(rows, indent=2))
    fields = list(rows[0].keys()) if rows else []
    with open(resultdir / "repair_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    print("\n=== local repair sweep ===")
    print(f"{'H':>4} {'success':>10} {'steps/task':>12} {'trigger':>10} "
          f"{'repairs/task':>13} {'g1/g2/g3':>18}")
    for r in rows:
        print(
            f"{r['repair_horizon']:>4} {str(r['success_rate']):>10} "
            f"{str(r['steps_per_task']):>12} "
            f"{str(r['monitor_trigger_rate']):>10} "
            f"{str(r['monitor_triggers_per_task']):>13} "
            f"{str((r['subgoal_reach_g1'], r['subgoal_reach_g2'], r['subgoal_reach_g3'])):>18}"
        )
    print(f"\nsaved {resultdir / 'repair_summary.json'}")
    print(f"saved {resultdir / 'repair_summary.csv'}")


if __name__ == "__main__":
    main()
