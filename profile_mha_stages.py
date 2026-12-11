"""Profile per-kernel device times without exporting raw task identities."""

from collections import defaultdict
import csv
import math
import re
from statistics import median


def read_kernel_times(path, variant):
    durations = defaultdict(list)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for raw in csv.DictReader(stream):
            row = {k.strip().lower(): (v or "").strip() for k, v in raw.items() if k is not None}
            task_type = (row.get("task type") or row.get("type") or "").lower()
            if task_type in {"dma", "sdma", "sdma_sqe", "pcie_dma", "pcie_dma_sqe"}:
                continue
            name = row.get("name") or row.get("op name") or row.get("kernel name") or ""
            value = row.get("duration(us)") or row.get("task duration(us)") or row.get("duration")
            if not name or not value:
                continue
            us = float(value)
            if not math.isfinite(us) or us <= 0:
                continue
            if variant == "cann":
                stage = "cann"
            elif re.search(r"(?<![A-Z0-9])main_with_lse(?![A-Z0-9])", name, re.I):
                stage = "forward"
            elif re.search(r"(?<![A-Z0-9])merge(?![A-Z0-9])", name, re.I):
                stage = "merge"
            else:
                stage = "unattributed"
            durations[stage].append(us)
    return durations


def collect_stage_profiles(cann, current, torch, profiler, raw, repeat):
    samples = {"cann": defaultdict(list), "default": defaultdict(list)}
    counts = {"cann": defaultdict(list), "default": defaultdict(list)}
    variants = (("cann", cann), ("default", current))
    for pair in range(4):
        order = variants if pair % 2 == 0 else variants[::-1]
        for variant, run in order:
            dest = raw / str(pair + 1) / variant
            dest.mkdir(mode=0o700, parents=True)
            run()
            torch.npu.synchronize()
            with profiler.profile(
                activities=[profiler.ProfilerActivity.NPU],
                schedule=profiler.schedule(wait=0, warmup=0, active=1, repeat=1),
                on_trace_ready=profiler.tensorboard_trace_handler(str(dest)),
            ) as capture:
                for _ in range(repeat):
                    run()
                torch.npu.synchronize()
                capture.step()
            files = list(dest.rglob("kernel_details.csv"))
            if len(files) != 1:
                raise RuntimeError("Expected one kernel_details.csv per capture")
            stages = read_kernel_times(files[0], variant)
            if not stages:
                raise RuntimeError("No device kernel durations found")
            for stage, values in stages.items():
                counts[variant][stage].append(len(values))
                samples[variant][stage].append(math.fsum(values) / repeat)
    return {
        variant: {
            stage: {
                "tasks_per_capture": counts[variant][stage],
                "capture_count": len(values),
                "median_task_sum_us_per_call": round(median(values), 6),
            }
            for stage, values in stages.items()
        }
        for variant, stages in samples.items()
    }
