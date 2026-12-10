"""Compare P2 and fixed two-way Split-KV with the full NPU merge included."""

import argparse

from compare_mha_stages import compare
from compare_mha_v_transpose import synchronized_latency_us


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=int, default=8)
    args = parser.parse_args()
    if args.pairs < 2 or args.pairs % 2:
        parser.error("--pairs must be an even number of at least 2")

    import tilelang
    from core import flash_attention_fwd
    from test_mha_fp16 import check_output, compile_mha, make_inputs, reference_output, torch

    n, d = 4096, 128
    torch.manual_seed(42)
    inputs = make_inputs(n, n)
    expected = reference_output(*inputs)
    baseline = compile_mha(dynamic=False, keep_q_in_l0=True, p_buffer_versions=2)
    partial = tilelang.compile(
        flash_attention_fwd(
            n, n, d, out_dtype="float32", return_lse=True, keep_q_in_l0=True,
            p_buffer_versions=2, split_kv=True,
        ),
        out_idx=[3, 4],
        pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True},
    )

    def run_baseline():
        return baseline(*inputs)

    def run_split():
        outputs, lse = partial(*inputs)
        weights = torch.softmax(lse.view(2, n, 1), dim=0)
        return (outputs.view(2, n, d) * weights).sum(dim=0)

    labels = ("p2", "p2_split_kv")
    for label, run in zip(labels, (run_baseline, run_split)):
        actual = run()
        torch.npu.synchronize()
        check_output(actual, expected, n, f"{label} static q={n} kv={n}")

    def latency_us(run):
        return synchronized_latency_us(run, torch.npu.synchronize, warmup=30, repeat=500)

    print("TIMING static q=4096 kv=4096 backend=synchronized_host_wall merge=included", flush=True)
    reduction = compare(run_baseline, run_split, latency_us, args.pairs, labels=labels)
    print(f"PERF {'PASS' if reduction >= 2.0 else 'FAIL'} latency_reduction_pct={reduction:.2f} minimum_pct=2.00")


if __name__ == "__main__":
    main()
