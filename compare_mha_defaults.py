"""Validate and time all four FP16 MHA shapes against the original baseline."""

import argparse

from compare_mha_stages import compare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=int, default=8)
    args = parser.parse_args()
    if args.pairs < 2 or args.pairs % 2:
        parser.error("--pairs must be an even number of at least 2")

    from test_mha_fp16 import (
        DYNAMIC_SHAPES, STATIC_SHAPES, check_output, compile_baseline, compile_mha,
        make_inputs, reference_output, torch,
    )
    from tilelang.profiler import do_bench

    cases = []
    for dynamic, shapes in ((False, STATIC_SHAPES), (True, DYNAMIC_SHAPES)):
        baseline = compile_baseline(dynamic)
        default = compile_mha(dynamic)
        torch.manual_seed(42)
        for q_len, kv_len in shapes:
            mode = "dynamic" if dynamic else "static"
            label = f"{mode} q={q_len} kv={kv_len}"
            inputs = make_inputs(q_len, kv_len)
            expected = reference_output(*inputs)
            for variant, kernel in (("baseline", baseline), ("default", default)):
                actual = kernel(*inputs)
                torch.npu.synchronize()
                check_output(actual, expected, q_len, f"{variant} {label}")
            cases.append((dynamic, label, baseline, default, inputs))

    results = []
    for dynamic, label, baseline, default, inputs in cases:
        def latency_us(kernel):
            profile = do_bench(
                lambda: kernel(*inputs), backend="msprof_detail", _n_warmup=30, _n_repeat=500,
            )
            return float(profile.dur_us)

        print(f"TIMING {label} backend=msprof_detail warmup=30 repeat=500", flush=True)
        reduction = compare(baseline, default, latency_us, args.pairs, labels=("baseline", "default"))
        results.append((dynamic, label, reduction))

    passed = True
    for dynamic, label, reduction in results:
        threshold = -2.0 if dynamic else 2.0
        ok = reduction >= threshold
        passed &= ok
        status = "PASS" if ok else "FAIL"
        print(f"PERF {status} {label} latency_reduction_pct={reduction:.2f} minimum_pct={threshold:.2f}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
