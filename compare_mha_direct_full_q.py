"""Compare direct writes for whole Q tiles against the accepted 28-Cube route."""

import argparse

from compare_mha_stages import compare
from compare_mha_v_transpose import synchronized_latency_us
from mha_dispatch import compile_default_mha


def merge_cross_core_tiles():
    import tilelang.ascend.language as T
    from tilelang.ascend.language import simd as S

    workspace_rows = (32 + 28 - 1) * 128

    @T.prim_func
    def merge(
        storage: T.Buffer((workspace_rows + 4096, 128), "float32"),
        lse: T.Buffer((workspace_rows,), "float32"),
    ):
        with T.Kernel(48) as bx:
            left = T.alloc_shared((64, 128), "float32")
            right = T.alloc_shared((64, 128), "float32")
            lse_left = T.alloc_shared((64,), "float32")
            lse_right = T.alloc_shared((64,), "float32")
            cross_tile = bx // 2
            # Only Q tiles 1–6 in each group of eight cross a core boundary.
            q_tile = cross_tile // 6 * 8 + cross_tile % 6 + 1
            first = ((q_tile * 32 + 1) * 28 - 1) // 1024
            start = (q_tile + first) * 128 + bx % 2 * 64
            second = start + 128
            T.copy(storage[start : start + 64, 0:128], left)
            T.copy(storage[second : second + 64, 0:128], right)
            T.copy(lse[start : start + 64], lse_left)
            T.copy(lse[second : second + 64], lse_right)
            with T.SimdVF():
                mask = S.pset(32)
                a = S.vld(lse_left[0])
                b = S.vld(lse_right[0])
                common = S.vmax(a, b, mask)
                wa = S.vexpdif(a, common, mask)
                wb = S.vexpdif(b, common, mask)
                S.vsts(lse_right[0], S.vdiv(wb, S.vadd(wa, wb, mask), mask), mask)
                S.mem_bar("VST_VLD")
                for r in range(64):
                    weight = S.vld(lse_right[r], "BRC_B32")
                    for c in range(0, 128, 64):
                        value = S.vld(left[r, c])
                        delta = S.vsub(S.vld(right[r, c]), value, mask)
                        S.vsts(left[r, c], S.vadd(value, S.vmul(weight, delta, mask), mask), mask)
            output_row = workspace_rows + q_tile * 128 + bx % 2 * 64
            T.copy(left, storage[output_row : output_row + 64, 0:128])

    return merge


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=int, default=8)
    args = parser.parse_args()
    if args.pairs < 2 or args.pairs % 2:
        parser.error("--pairs must be an even number of at least 2")

    import tilelang
    from core import flash_attention_fwd
    from test_mha_fp16 import check_output, make_inputs, reference_output, torch

    torch.manual_seed(42)
    inputs = make_inputs(4096, 4096)
    baseline, dispatch = compile_default_mha(dynamic=False)
    if dispatch(*inputs[:2]) != (28, True):
        parser.error("This comparison requires the 28-Cube contiguous route")

    configs = {tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True}
    flags = ["-fno-jump-tables"]
    forward = tilelang.compile(
        flash_attention_fwd(
            4096, 4096, out_dtype="float32", return_lse=True, keep_q_in_l0=True,
            p_buffer_versions=2, balanced_cores=28, direct_full_q=True,
        ),
        out_idx=[3, 4],
        pass_configs=configs,
        compile_flags=flags,
    )
    merge = tilelang.compile(
        merge_cross_core_tiles(), out_idx=None, pass_configs=configs, compile_flags=flags,
    )

    def candidate(q, k, v):
        storage, lse = forward(q, k, v)
        merge(storage, lse)
        return storage[-4096:]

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
