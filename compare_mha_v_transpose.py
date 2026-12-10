"""Compare baseline and pretransposed-V MHA on static FP16 4096x4096."""

import argparse
from time import perf_counter_ns

from compare_mha_stages import compare


def synchronized_latency_us(run, synchronize, warmup, repeat):
    for _ in range(warmup):
        run()
        synchronize()
    synchronize()
    elapsed_ns = 0
    for _ in range(repeat):
        start = perf_counter_ns()
        run()
        synchronize()
        elapsed_ns += perf_counter_ns() - start
    return elapsed_ns / repeat / 1000


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--repeat", type=int, default=500)
    args = parser.parse_args()
    if args.pairs < 2 or args.pairs % 2 or args.warmup < 0 or args.repeat < 1:
        parser.error("require an even --pairs >= 2, --warmup >= 0 and --repeat >= 1")

    from test_mha_fp16 import check_output, compile_baseline, compile_mha, make_inputs, reference_output, torch
    from tilelang.profiler import do_bench

    q_len = kv_len = 4096
    baseline = compile_baseline(dynamic=False)
    candidate = compile_mha(dynamic=False, pretransposed_v=True)
    torch.manual_seed(42)
    q, k, v = make_inputs(q_len, kv_len)
    expected = reference_output(q, k, v)
    v_transposed = v.transpose(0, 1).contiguous()

    def run_baseline():
        return baseline(q, k, v)

    def run_candidate_kernel():
        return candidate(q, k, v_transposed)

    def run_candidate_end_to_end():
        return candidate(q, k, v.transpose(0, 1).contiguous())

    for label, run in (
        ("baseline", run_baseline),
        ("candidate_pretransposed", run_candidate_kernel),
        ("candidate_with_transpose", run_candidate_end_to_end),
    ):
        actual = run()
        torch.npu.synchronize()
        check_output(actual, expected, q_len, f"{label} static q={q_len} kv={kv_len}")

    def kernel_latency_us(run):
        profile = do_bench(run, backend="msprof_detail", _n_warmup=args.warmup, _n_repeat=args.repeat)
        return float(profile.dur_us)

    def end_to_end_latency_us(run):
        return synchronized_latency_us(run, torch.npu.synchronize, args.warmup, args.repeat)

    print("KERNEL_ONLY static q=4096 kv=4096 backend=msprof_detail", flush=True)
    compare(
        run_baseline, run_candidate_kernel, kernel_latency_us, args.pairs,
        labels=("baseline_kernel", "candidate_kernel"),
    )
    print("END_TO_END static q=4096 kv=4096 backend=synchronized_host_wall", flush=True)
    compare(
        run_baseline, run_candidate_end_to_end, end_to_end_latency_us, args.pairs,
        labels=("baseline_e2e", "candidate_with_transpose_e2e"),
    )


if __name__ == "__main__":
    main()
