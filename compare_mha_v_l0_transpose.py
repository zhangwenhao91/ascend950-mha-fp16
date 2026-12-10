"""Compare GM-to-L1 and L1-to-L0B V transposition on static FP16 MHA with resident Q."""

import argparse
import re

from compare_mha_stages import compare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=int, default=8)
    args = parser.parse_args()
    if args.pairs < 2 or args.pairs % 2:
        parser.error("--pairs must be an even number of at least 2")

    from test_mha_fp16 import check_output, compile_mha, make_inputs, reference_output, torch
    from tilelang.profiler import do_bench

    q_len = kv_len = 4096
    baseline = compile_mha(dynamic=False, keep_q_in_l0=True, p_buffer_versions=2)
    candidate = compile_mha(dynamic=False, keep_q_in_l0=True, p_buffer_versions=2, transpose_v_in_l0=True)
    labels = ("p2", "p2_v_transpose_l0")
    for label, kernel in zip(labels, (baseline, candidate)):
        copies = re.findall(
            r"asc_copy_gm2l1_(\w+)\([^\n]*\bV\s*\[", kernel.get_kernel_source(),
        )
        print(f"V_GM_TO_L1 {label} copy_modes={','.join(sorted(set(copies))) or 'unresolved'}", flush=True)
    torch.manual_seed(42)
    inputs = make_inputs(q_len, kv_len)
    expected = reference_output(*inputs)
    for label, kernel in zip(labels, (baseline, candidate)):
        actual = kernel(*inputs)
        torch.npu.synchronize()
        check_output(actual, expected, q_len, f"{label} static q={q_len} kv={kv_len}")

    def latency_us(kernel):
        profile = do_bench(
            lambda: kernel(*inputs), backend="msprof_detail", _n_warmup=30, _n_repeat=500,
        )
        return float(profile.dur_us)

    print("TIMING static q=4096 kv=4096 backend=msprof_detail warmup=30 repeat=500", flush=True)
    reduction = compare(baseline, candidate, latency_us, args.pairs, labels=labels)
    print(f"PERF {'PASS' if reduction >= 2.0 else 'FAIL'} latency_reduction_pct={reduction:.2f} minimum_pct=2.00")


if __name__ == "__main__":
    main()
