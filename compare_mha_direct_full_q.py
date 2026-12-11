"""Compare direct writes for whole Q tiles against the accepted 28-Cube route."""

import argparse

from compare_mha_stages import compare
from compare_mha_v_transpose import synchronized_latency_us
from mha_dispatch import compile_default_mha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=int, default=8)
    args = parser.parse_args()
    if args.pairs < 2 or args.pairs % 2:
        parser.error("--pairs must be an even number of at least 2")

    from test_mha_fp16 import check_output, make_inputs, reference_output, torch

    torch.manual_seed(42)
    inputs = make_inputs(4096, 4096)
    baseline, dispatch = compile_default_mha(dynamic=False, direct_full_q=False)
    if dispatch(*inputs[:2]) != (28, True):
        parser.error("This comparison requires the 28-Cube contiguous route")

    candidate, _ = compile_default_mha(dynamic=False)

    labels = ("accepted_default", "direct_full_q")
    expected = reference_output(*inputs)
    for label, kernel in zip(labels, (baseline, candidate)):
        actual = kernel(*inputs)
        torch.npu.synchronize()
        check_output(actual, expected, 4096, f"{label} static q=4096 kv=4096")

    def latency_us(kernel):
        return synchronized_latency_us(
            lambda: kernel(*inputs), torch.npu.synchronize, warmup=30, repeat=500,
        )

    print("TIMING cube_cores=28 direct_q_tiles=8 merged_q_tiles=24 backend=synchronized_host_wall merge=included")
    reduction = compare(baseline, candidate, latency_us, args.pairs, labels=labels)
    print(f"PERF {'PASS' if reduction >= 2.0 else 'FAIL'} latency_reduction_pct={reduction:.2f} minimum_pct=2.00")


if __name__ == "__main__":
    main()
