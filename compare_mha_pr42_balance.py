"""Compare PR #42 contiguous KV-task balancing with the FP16 P2 baseline."""

import argparse

from compare_mha_stages import compare
from compare_mha_v_transpose import synchronized_latency_us


def merge_partials(cores):
    import tilelang.ascend.language as T
    from tilelang.ascend.language import simd as S

    rows, dim, tile = 64, 128, 128
    workspace_rows = (32 + cores - 1) * tile

    @T.prim_func
    def merge(
        partials: T.Buffer((workspace_rows, dim), "float32"),
        lse: T.Buffer((workspace_rows,), "float32"),
        output: T.Buffer((4096, dim), "float32"),
    ):
        with T.Kernel(64) as block:
            accum = T.alloc_shared((rows, dim), "float32")
            other = T.alloc_shared((rows, dim), "float32")
            lse0 = T.alloc_shared((rows,), "float32")
            lse1 = T.alloc_shared((rows,), "float32")
            q_tile = block // 2
            first = ((q_tile * 32 + 1) * cores - 1) // 1024
            last = ((q_tile + 1) * 32 * cores - 1) // 1024
            start = (q_tile + first) * tile + block % 2 * rows
            T.copy(partials[start : start + rows, 0:dim], accum)
            if first != last:
                second = start + tile
                T.copy(partials[second : second + rows, 0:dim], other)
                T.copy(lse[start : start + rows], lse0)
                T.copy(lse[second : second + rows], lse1)
                with T.SimdVF():
                    mask = S.pset(32)
                    a = S.vld(lse0[0])
                    b = S.vld(lse1[0])
                    common = S.vmax(a, b, mask)
                    wa = S.vexpdif(a, common, mask)
                    wb = S.vexpdif(b, common, mask)
                    S.vsts(lse1[0], S.vdiv(wb, S.vadd(wa, wb, mask), mask), mask)
                    S.mem_bar("VST_VLD")
                    for r in range(rows):
                        weight = S.vld(lse1[r], "BRC_B32")
                        for c in range(0, dim, rows):
                            left = S.vld(accum[r, c])
                            delta = S.vsub(S.vld(other[r, c]), left, mask)
                            S.vsts(accum[r, c], S.vadd(left, S.vmul(weight, delta, mask), mask), mask)
            T.copy(accum, output[block * rows : (block + 1) * rows, 0:dim])

    return merge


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
            merge_partials(cores), out_idx=-1, pass_configs=configs,
            compile_flags=["-fno-jump-tables"],
        )

        def candidate(q, k, v):
            return merge(*partial(q, k, v))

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
