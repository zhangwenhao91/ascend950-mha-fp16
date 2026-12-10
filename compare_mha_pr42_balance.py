"""Compare PR #42 contiguous KV-task balancing with the FP16 P2 baseline."""

import argparse

from compare_mha_stages import compare
from compare_mha_v_transpose import synchronized_latency_us


from mha_dispatch import merge_partials


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=int, default=8)
    args = parser.parse_args()
    if args.pairs < 2 or args.pairs % 2:
        parser.error("--pairs must be an even number of at least 2")

    import tilelang
    from core import flash_attention_fwd
    from test_mha_fp16 import check_output, compile_mha, make_inputs, reference_output, torch

    torch.manual_seed(42)
    inputs = make_inputs(4096, 4096)
    cores = int(torch.npu.get_device_properties(inputs[0].device.index).cube_core_num)
    baseline = compile_mha(dynamic=False, keep_q_in_l0=True, p_buffer_versions=2)
    candidate = baseline
    route = "whole_q"
    if 1 < cores < 32 and 32 % cores:
        route = "pr42_contiguous"
        configs = {tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True}
        partial = tilelang.compile(
            flash_attention_fwd(
                4096, 4096, out_dtype="float32", return_lse=True, keep_q_in_l0=True,
                p_buffer_versions=2, balanced_cores=cores,
            ),
            out_idx=[3, 4],
            pass_configs=configs,
            compile_flags=["-fno-jump-tables"],
        )
        merge = tilelang.compile(
            merge_partials(4096, 4096, cores), out_idx=-1, pass_configs=configs,
            compile_flags=["-fno-jump-tables"],
        )

        def candidate(q, k, v):
            return merge(*partial(q, k, v), k)

    print(f"DISPATCH cube_cores={cores} route={route}", flush=True)
    expected = reference_output(*inputs)
    labels = ("p2", "pr42_balance")
    for label, kernel in zip(labels, (baseline, candidate)):
        actual = kernel(*inputs)
        torch.npu.synchronize()
        check_output(actual, expected, 4096, label)

    if route == "whole_q":
        return

    def latency_us(kernel):
        return synchronized_latency_us(
            lambda: kernel(*inputs), torch.npu.synchronize, warmup=30, repeat=500,
        )

    print("TIMING backend=synchronized_host_wall merge=included", flush=True)
    reduction = compare(baseline, candidate, latency_us, args.pairs, labels=labels)
    print(f"PERF {'PASS' if reduction >= 2.0 else 'FAIL'} latency_reduction_pct={reduction:.2f} minimum_pct=2.00")


if __name__ == "__main__":
    main()
