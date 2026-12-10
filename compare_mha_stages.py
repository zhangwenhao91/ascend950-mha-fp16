"""Compare three and two pipeline stages on dynamic FP16 MHA, Q=4097 KV=256."""

import argparse
import math
from statistics import median


def compare(baseline, candidate, measure, pairs, *, labels=("baseline_3stage", "candidate_2stage")):
    baseline_samples = []
    candidate_samples = []
    ratios = []
    for index in range(pairs):
        if index % 2 == 0:
            baseline_us = measure(baseline)
            candidate_us = measure(candidate)
            order = "AB"
        else:
            candidate_us = measure(candidate)
            baseline_us = measure(baseline)
            order = "BA"
        if not all(math.isfinite(value) and value > 0 for value in (baseline_us, candidate_us)):
            raise ValueError(f"Invalid latency in pair {index + 1}")
        speedup = baseline_us / candidate_us
        baseline_samples.append(baseline_us)
        candidate_samples.append(candidate_us)
        ratios.append(speedup)
        print(
            f"PAIR {index + 1:02d} {order} {labels[0]}_us={baseline_us:.3f} "
            f"{labels[1]}_us={candidate_us:.3f} speedup={speedup:.4f}x",
            flush=True,
        )

    paired_speedup = median(ratios)
    paired_reduction = 100 * median(1 - 1 / ratio for ratio in ratios)
    print(
        f"SUMMARY pairs={pairs} baseline_median_us={median(baseline_samples):.3f} "
        f"candidate_median_us={median(candidate_samples):.3f} "
        f"paired_median_speedup={paired_speedup:.4f}x "
        f"paired_median_latency_reduction_pct={paired_reduction:.2f}",
        flush=True,
    )
    return paired_reduction


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=int, default=8, help="even number of AB/BA pairs (default: 8)")
    args = parser.parse_args()
    if args.pairs < 2 or args.pairs % 2:
        parser.error("--pairs must be a positive even number (at least 2)")

    from core import FwdTiling
    from test_mha_fp16 import (
        check_output, compile_baseline, compile_mha, make_inputs, reference_output, torch,
    )
    from tilelang.profiler import do_bench

    q_len, kv_len = 4097, 256
    baseline = compile_baseline(dynamic=True)
    candidate = compile_mha(dynamic=True, tiling=FwdTiling(num_stages=2))
    torch.manual_seed(42)
    inputs = make_inputs(q_len, kv_len)
    expected = reference_output(*inputs)
    for label, kernel in (("baseline_3stage", baseline), ("candidate_2stage", candidate)):
        actual = kernel(*inputs)
        torch.npu.synchronize()
        check_output(actual, expected, q_len, f"{label} dynamic q={q_len} kv={kv_len}")

    def measure(kernel):
        profile = do_bench(
            lambda: kernel(*inputs), backend="msprof_detail", _n_warmup=30, _n_repeat=500,
        )
        return float(profile.dur_us)

    print("TIMING dynamic q=4097 kv=256 backend=msprof_detail warmup=30 repeat=500", flush=True)
    compare(baseline, candidate, measure, args.pairs)


if __name__ == "__main__":
    main()
