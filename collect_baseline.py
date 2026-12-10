"""Repeat baseline timing and collect local msprof op profiles."""

import argparse
import csv
import json
import math
from pathlib import Path
import shutil
import statistics
import subprocess
import sys


PROFILE_CASES = {"static_4096_4096": (4096, 4096), "dynamic_4097_256": (4097, 256)}
PROFILE_SYMBOL = "mha_fp16_profile"
PIPE_COLUMNS = {
    "aic_time(us)", "aiv_time(us)", "aic_total_cycles", "aiv_total_cycles",
    *(f"{pipe}_{suffix}" for pipe in (
        "aic_cube", "aic_mac", "aic_scalar", "aic_fixpipe", "aic_mte1", "aic_mte2",
        "aic_mte3", "aiv_vec", "aiv_scalar", "aiv_mte2", "aiv_mte3",
    ) for suffix in ("time(us)", "ratio")),
}


def distribution(samples):
    return {
        "count": len(samples),
        "min": min(samples),
        "median": statistics.median(samples),
        "max": max(samples),
    }


def summarize_pipe(raw_dir):
    files = list(raw_dir.rglob("PipeUtilization.csv"))
    if len(files) != 1:
        raise ValueError("Expected one PipeUtilization.csv for one matched kernel")
    values = {name: [] for name in sorted(PIPE_COLUMNS)}
    with files[0].open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            for key, value in row.items():
                name = key.strip().lower() if key else ""
                if name not in values or not value:
                    continue
                try:
                    number = float(value.strip())
                except ValueError:
                    continue
                if math.isfinite(number) and number >= 0:
                    values[name].append(number)
    summary = {name: distribution(samples) for name, samples in values.items() if samples}
    if not summary:
        raise ValueError("PipeUtilization.csv contains no recognized numeric metrics")
    return summary


def measure(rounds, warmup, repeat):
    from test_mha_fp16 import DYNAMIC_SHAPES, STATIC_SHAPES, compile_baseline, make_inputs, torch
    from tilelang.profiler import do_bench

    cases = []
    for mode, shapes in (("static", STATIC_SHAPES), ("dynamic", DYNAMIC_SHAPES)):
        kernel = compile_baseline(mode == "dynamic")
        torch.manual_seed(42)
        for q_len, kv_len in shapes:
            inputs = make_inputs(q_len, kv_len)
            kernel(*inputs)
            cases.append((f"{mode}_{q_len}_{kv_len}", kernel, inputs))
    torch.npu.synchronize()

    samples = {case: [] for case, _, _ in cases}
    for round_idx in range(rounds):
        ordered = cases if round_idx % 2 == 0 else reversed(cases)
        for case, kernel, inputs in ordered:
            profile = do_bench(
                lambda: kernel(*inputs), backend="msprof_detail",
                _n_warmup=warmup, _n_repeat=repeat,
            )
            latency = float(profile.dur_us)
            if not math.isfinite(latency) or latency <= 0:
                raise ValueError(f"Invalid baseline latency for {case}")
            samples[case].append(latency)
        print(f"Timing round {round_idx + 1}/{rounds} complete", flush=True)

    return {
        case: {
            **distribution(values),
            "mean": statistics.mean(values),
            "stdev": statistics.stdev(values),
            "cv_pct": 100 * statistics.stdev(values) / statistics.mean(values),
            "round_samples": values,
        }
        for case, values in samples.items()
    }


def profile_worker(case):
    from test_mha_fp16 import compile_baseline, make_inputs, torch

    q_len, kv_len = PROFILE_CASES[case]
    kernel = compile_baseline(case.startswith("dynamic"), symbol=PROFILE_SYMBOL)
    torch.manual_seed(42)
    inputs = make_inputs(q_len, kv_len)
    torch.npu.synchronize()
    kernel(*inputs)
    torch.npu.synchronize()


def collect_pipe(msprof, case, raw_dir):
    raw_dir.mkdir(mode=0o700, parents=True)
    command = [
        msprof, "op", "--aic-metrics=PipeUtilization", f"--kernel-name={PROFILE_SYMBOL}",
        "--launch-count=1", "--replay-mode=kernel", f"--output={raw_dir}",
        sys.executable, str(Path(__file__).resolve()), "--worker", case,
    ]
    with (raw_dir / "msprof.log").open("wb") as log:
        result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False)
    if result.returncode:
        return {"status": "msprof_failed", "exit_code": result.returncode}
    try:
        return {"status": "ok", "per_block_metrics": summarize_pipe(raw_dir)}
    except (OSError, UnicodeError, csv.Error, ValueError):
        return {"status": "missing_or_unsupported_pipe_csv"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("local-profile"))
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--repeat", type=int, default=500)
    parser.add_argument("--worker", choices=PROFILE_CASES, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        profile_worker(args.worker)
        return 0
    if args.rounds < 2 or args.warmup < 0 or args.repeat < 1:
        parser.error("require rounds >= 2, warmup >= 0, repeat >= 1")
    msprof = shutil.which("msprof")
    if msprof is None:
        parser.error("msprof is missing from PATH")

    output = args.output.resolve()
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    summary = {
        "timing": {"backend": "msprof_detail", "warmup": args.warmup, "repeat": args.repeat},
        "baseline_latency_us": measure(args.rounds, args.warmup, args.repeat),
        "pipe_utilization": {},
    }
    summary_file = output / "summary.json"
    summary_file.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for case in PROFILE_CASES:
        summary["pipe_utilization"][case] = collect_pipe(msprof, case, output / "raw" / case)
        summary_file.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(f"{case}: {summary['pipe_utilization'][case]['status']}", flush=True)
    print(f"Summary: {summary_file}")
    return int(any(result["status"] != "ok" for result in summary["pipe_utilization"].values()))


if __name__ == "__main__":
    raise SystemExit(main())
