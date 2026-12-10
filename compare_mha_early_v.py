"""Compare V load placement on static FP16 MHA with resident Q."""

import argparse

from compare_mha_stages import compare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=int, default=8)
    parser.add_argument("--aa", action="store_true", help="measure identical resident-Q code on both sides")
    args = parser.parse_args()
    if args.pairs < 2 or args.pairs % 2:
        parser.error("--pairs must be an even number of at least 2")

    from test_mha_fp16 import check_output, compile_mha, make_inputs, reference_output, torch
    from tilelang.profiler import do_bench

    q_len = kv_len = 4096
    baseline = compile_mha(dynamic=False, keep_q_in_l0=True)
    candidate = baseline if args.aa else compile_mha(
        dynamic=False, keep_q_in_l0=True, load_v_before_softmax=True,
    )
    labels = ("resident_q_a", "resident_q_b") if args.aa else ("resident_q", "early_v")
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
    compare(baseline, candidate, latency_us, args.pairs, labels=labels)


if __name__ == "__main__":
    main()
