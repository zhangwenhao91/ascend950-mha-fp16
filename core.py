"""Shared FlashAttention forward kernel builder for Ascend NPU (Cube + Vector).

Both MHA and GQA reduce to the same per-tile computation::

    Q:   [q_len, D]
    K/V: [kv_len, D]
    O:   [q_len, D]

MHA uses the query and KV lengths directly. GQA flattens the query groups into
``q_len = S1 * G`` while K/V stay ``[S2, D]``. Group structure only affects how
the caller reshapes Q/O — the row-wise online-softmax attention is identical.

The softmax writes probabilities directly in NZ layout so the second GEMM can
consume them without an intermediate ND-to-NZ conversion. That packing path is
hardwired to ``D == 128`` (128-column ``vsstb`` stride, ``uint16x128`` merge),
so the builder pins ``head_dim`` to 128 until the path is generalized.
"""

import math
from dataclasses import dataclass

import tilelang.ascend.language as T
from tilelang.layout import make_ascend_compact_nz_layout
from tilelang.ascend.language import simd as S


@dataclass(frozen=True)
class FwdTiling:
    block_q: int = 128
    block_kv: int = 128
    num_stages: int = 3


def flash_attention_fwd(
    q_len,
    kv_len,
    head_dim=128,
    *,
    out_dtype="bfloat16",
    softmax_scale=None,
    num_blocks=None,
    tiling=None,
    manual_schedule=False,
    return_lse=False,
    pretransposed_v=False,
    keep_q_in_l0=None,
    load_v_before_softmax=False,
    fused_softmax_rows=False,
    double_buffer_p=False,
    p_buffer_versions=None,
    p_ub_versions=2,
    transpose_v_in_l0=False,
    split_kv=False,
    balance_28=False,
    balanced_cores=None,
    direct_full_q=False,
    split_pv_head=False,
):
    tiling = tiling or FwdTiling()
    if split_pv_head:
        assert balanced_cores == 28 and head_dim == 128 and not transpose_v_in_l0

    # Expand config into compile-time local scalars so the hygienic T.macro
    # definitions below capture plain values, not dataclass attribute reads.
    BR = tiling.block_q
    BC = tiling.block_kv
    PIPELINE_STAGES = tiling.num_stages
    ROWS = BR // 2
    row_state_mask = "PAT_VL32" if ROWS == 32 else "PAT_ALL"
    row_state_storage = max(ROWS, 64)
    VL = 64  # Ascend fp32 SIMD lane count
    D = head_dim
    dtype = "float16"
    accum_dtype = "float32"
    scale = softmax_scale if softmax_scale is not None else 1.0 / math.sqrt(head_dim)

    # Implementation constraints of the SIMD softmax-packing path. These are
    # real limits of the current kernel, not tunables — validate explicitly
    # rather than advertise flexibility the code does not have.
    assert head_dim == 128, "The SIMD packing path requires head_dim == 128."
    assert BR % 2 == 0
    assert BC == 2 * VL
    if isinstance(q_len, int):
        assert q_len > 0 and q_len % BR == 0
    if isinstance(kv_len, int):
        assert kv_len > 0 and kv_len % BC == 0
    if pretransposed_v:
        assert isinstance(q_len, int) and isinstance(kv_len, int), "Pretransposed V requires static lengths."
        assert (q_len, kv_len) == (4096, 4096), "Pretransposed V is only enabled for 4096×4096."
        assert not manual_schedule and not return_lse, "Pretransposed V requires the automatic forward schedule."
    v_shape = (D, kv_len) if pretransposed_v else (kv_len, D)
    if keep_q_in_l0 is None:
        keep_q_in_l0 = (
            isinstance(q_len, int)
            and isinstance(kv_len, int)
            and (q_len, kv_len) == (4096, 4096)
            and not (manual_schedule or return_lse or pretransposed_v)
        )
    if keep_q_in_l0:
        if balanced_cores is None:
            assert isinstance(q_len, int) and isinstance(kv_len, int), "Resident Q requires static lengths."
            assert (q_len, kv_len) == (4096, 4096), "Resident Q is only enabled for 4096×4096."
        assert not manual_schedule and (not return_lse or split_kv or balance_28 or balanced_cores is not None), "Unsupported resident Q schedule."
    if fused_softmax_rows:
        assert keep_q_in_l0 and not (pretransposed_v or load_v_before_softmax), (
            "Fused softmax requires the resident-Q baseline schedule."
        )
    if p_buffer_versions is None and double_buffer_p:
        p_buffer_versions = 2
    if p_ub_versions != 2:
        assert p_ub_versions == 3 and p_buffer_versions == 2, (
            "Three UB probability buffers require two L1 probability buffers."
        )
    if transpose_v_in_l0:
        assert p_buffer_versions == 2 and p_ub_versions == 2, "V copy experiment requires P2."
        assert not (pretransposed_v or load_v_before_softmax or fused_softmax_rows)
    v_l1_shape = (BC, D) if transpose_v_in_l0 else (D, BC)
    if split_kv or balance_28 or balanced_cores is not None:
        assert sum((split_kv, balance_28, balanced_cores is not None)) == 1
        if balanced_cores is not None:
            assert balanced_cores > 1
        assert return_lse and keep_q_in_l0 and p_buffer_versions == 2 and p_ub_versions == 2
        assert (BR, BC, PIPELINE_STAGES) == (128, 128, 3) and out_dtype == "float32" and num_blocks is None
        assert not (pretransposed_v or load_v_before_softmax or fused_softmax_rows or transpose_v_in_l0)
    if direct_full_q:
        assert balanced_cores == 28 and isinstance(q_len, int) and isinstance(kv_len, int)
        assert (q_len, kv_len) == (4096, 4096)
    if BR == 64:
        assert p_buffer_versions == 2 and p_ub_versions == 2 and keep_q_in_l0
        assert not (pretransposed_v or load_v_before_softmax or fused_softmax_rows or transpose_v_in_l0)
    if p_buffer_versions is not None:
        assert p_buffer_versions in (2, 3), "Expected two or three probability buffers."
        assert keep_q_in_l0 and not (pretransposed_v or load_v_before_softmax or fused_softmax_rows), (
            "Probability multibuffering requires the resident-Q baseline schedule."
        )
    if load_v_before_softmax:
        assert keep_q_in_l0 and not pretransposed_v, "Early V load requires resident Q and the original V layout."

    # Ascend copies clamp GM tails and zero-pad partial L1 tiles.
    NUM_M_TILES = (q_len + BR - 1) // BR
    NUM_KV_BLOCKS = kv_len // BC
    if num_blocks is None:
        NUM_BLOCKS = NUM_M_TILES
        M_TILES_PER_BLOCK = 1
    else:
        assert isinstance(q_len, int), "Explicit num_blocks requires a static q_len."
        NUM_BLOCKS = num_blocks
        assert NUM_BLOCKS > 0
        assert NUM_M_TILES % NUM_BLOCKS == 0, "M tiles must divide evenly across cores."
        M_TILES_PER_BLOCK = NUM_M_TILES // NUM_BLOCKS

    is_cast_out = out_dtype != accum_dtype
    assert out_dtype in (accum_dtype, "bfloat16", "float16"), (
        f"out_dtype must be {accum_dtype} (no cast) or a 16-bit type (bfloat16/float16); got {out_dtype!r}."
    )

    # -- shared T.macros (capture the compile-time locals above) -------------

    @T.macro
    def qk(kv, K, Q_shared, K_shared, qk_a_l0, qk_b_l0, qk_acc_l0c, S_ub):
        T.copy(K[kv * BC : (kv + 1) * BC, 0:D], K_shared[0:BC, 0:D])
        if not keep_q_in_l0:
            T.copy(Q_shared[0:BR, 0:D], qk_a_l0)
        T.copy(K_shared[0:BC, 0:D], qk_b_l0)
        T.gemm(qk_a_l0, qk_b_l0, qk_acc_l0c, transpose_B=True, clear_accum=True)
        T.dual_copy(qk_acc_l0c, S_ub[0:ROWS, 0:BC])

    @T.macro
    def softmax(S_ub, P_nz_ub, m_ub, l_ub, alpha_ub, old_m_ub, row_sum_ub):
        with T.SimdVF(latency=735):
            softmax_full = S.pset(32, "PAT_ALL")
            softmax_one = S.pset(32, "PAT_VL1")
            softmax_b16 = S.pset(16, "PAT_VL128")
            dst_nz_ptr = S.make_ubuf_ptr(
                T.access_ptr(P_nz_ub[0, 0], "w", ROWS + 1, BC),
                "float16",
            )

            state_mask = S.pset(32, row_state_mask) if ROWS == 32 else softmax_full
            S.vsts(old_m_ub[0], S.vld(m_ub[0], "NORM"), state_mask, "NORM_B32")

            if not fused_softmax_rows:
                for r in range(0, ROWS, 2):
                    s00 = S.vmuls(S.vld(S_ub[r, 0], "NORM"), T.float32(scale), softmax_full)
                    s01 = S.vmuls(S.vld(S_ub[r, VL], "NORM"), T.float32(scale), softmax_full)
                    s10 = S.vmuls(S.vld(S_ub[r + 1, 0], "NORM"), T.float32(scale), softmax_full)
                    s11 = S.vmuls(S.vld(S_ub[r + 1, VL], "NORM"), T.float32(scale), softmax_full)
                    S.vsts(S_ub[r, 0], s00, softmax_full, "NORM_B32")
                    S.vsts(S_ub[r, VL], s01, softmax_full, "NORM_B32")
                    S.vsts(S_ub[r + 1, 0], s10, softmax_full, "NORM_B32")
                    S.vsts(S_ub[r + 1, VL], s11, softmax_full, "NORM_B32")

                    max0 = S.vcmax(S.vmax(s00, s01, softmax_full), softmax_full)
                    max1 = S.vcmax(S.vmax(s10, s11, softmax_full), softmax_full)
                    S.vsts(m_ub[r], max0, softmax_one, "ONEPT_B32")
                    S.vsts(m_ub[r + 1], max1, softmax_one, "ONEPT_B32")

                S.mem_bar("VST_VLD")
                merged_max = S.vmax(S.vld(m_ub[0], "NORM"), S.vld(old_m_ub[0], "NORM"), state_mask)
                S.vsts(m_ub[0], merged_max, state_mask, "NORM_B32")
                S.mem_bar("VST_VLD")

            for r in range(0, ROWS, 2):
                if fused_softmax_rows:
                    raw00, raw01 = S.vld2(S_ub[r, 0], "DINTLV_B32")
                    raw10, raw11 = S.vld2(S_ub[r + 1, 0], "DINTLV_B32")
                    p00 = S.vmuls(raw00, T.float32(scale), softmax_full)
                    p01 = S.vmuls(raw01, T.float32(scale), softmax_full)
                    p10 = S.vmuls(raw10, T.float32(scale), softmax_full)
                    p11 = S.vmuls(raw11, T.float32(scale), softmax_full)
                    tile_max0 = S.vdupv(S.vcmax(S.vmax(p00, p01, softmax_full), softmax_full))
                    tile_max1 = S.vdupv(S.vcmax(S.vmax(p10, p11, softmax_full), softmax_full))
                    max0 = S.vmax(tile_max0, S.vld(m_ub[r], "BRC_B32"), softmax_full)
                    max1 = S.vmax(tile_max1, S.vld(m_ub[r + 1], "BRC_B32"), softmax_full)
                    S.vsts(m_ub[r], max0, softmax_one, "ONEPT_B32")
                    S.vsts(m_ub[r + 1], max1, softmax_one, "ONEPT_B32")
                else:
                    max0 = S.vld(m_ub[r], "BRC_B32")
                    max1 = S.vld(m_ub[r + 1], "BRC_B32")
                    p00, p01 = S.vld2(S_ub[r, 0], "DINTLV_B32")
                    p10, p11 = S.vld2(S_ub[r + 1, 0], "DINTLV_B32")
                e00 = S.vexpdif(p00, max0, softmax_full)
                e10 = S.vexpdif(p10, max1, softmax_full)
                e01 = S.vexpdif(p01, max0, softmax_full)
                e11 = S.vexpdif(p11, max1, softmax_full)
                row_sum0 = S.vcadd(S.vadd(e00, e01, softmax_full), softmax_full)
                row_sum1 = S.vcadd(S.vadd(e10, e11, softmax_full), softmax_full)
                S.vsts(row_sum_ub[r], row_sum0, softmax_one, "ONEPT_B32")
                S.vsts(row_sum_ub[r + 1], row_sum1, softmax_one, "ONEPT_B32")

                even_fp16_0 = S.vcvt(e00, "float16", softmax_full, sat=False, part=0)
                even_fp16_1 = S.vcvt(e10, "float16", softmax_full, sat=False, part=0)
                odd_fp16_0 = S.vcvt(e01, "float16", softmax_full, sat=False, part=1)
                odd_fp16_1 = S.vcvt(e11, "float16", softmax_full, sat=False, part=1)
                merged_bits0 = S.vor(
                    T.reinterpret(even_fp16_0, "uint16x128"),
                    T.reinterpret(odd_fp16_0, "uint16x128"),
                    softmax_b16,
                )
                merged_bits1 = S.vor(
                    T.reinterpret(even_fp16_1, "uint16x128"),
                    T.reinterpret(odd_fp16_1, "uint16x128"),
                    softmax_b16,
                )
                dst_nz_ptr = S.vsstb(
                    T.reinterpret(merged_bits0, "float16x128"),
                    dst_nz_ptr,
                    T.int32(((ROWS + 1) << 16) | 1),
                    softmax_b16,
                    update=True,
                )
                dst_nz_ptr = S.vsstb(
                    T.reinterpret(merged_bits1, "float16x128"),
                    dst_nz_ptr,
                    T.int32(((ROWS + 1) << 16) | 1),
                    softmax_b16,
                    update=True,
                )

            S.mem_bar("VST_VLD")
            alpha_reg = S.vexpdif(S.vld(old_m_ub[0], "NORM"), S.vld(m_ub[0], "NORM"), state_mask)
            S.vsts(alpha_ub[0], alpha_reg, state_mask, "NORM_B32")
            l_scaled = S.vmul(S.vld(l_ub[0], "NORM"), alpha_reg, state_mask)
            l_updated = S.vadd(l_scaled, S.vld(row_sum_ub[0], "NORM"), state_mask)
            S.vsts(l_ub[0], l_updated, state_mask, "NORM_B32")

    @T.macro
    def pack_p(P_nz_ub, P_shared):
        T.dual_copy(P_nz_ub[0:ROWS, 0:BC], P_shared[0:BR, 0:BC])

    @T.macro
    def load_v(kv, V, V_shared):
        if transpose_v_in_l0:
            T.copy(V[kv * BC : (kv + 1) * BC, 0:D], V_shared[0:BC, 0:D])
        elif pretransposed_v:
            T.copy(V[0:D, kv * BC : (kv + 1) * BC], V_shared[0:D, 0:BC])
        else:
            T.copy(V[kv * BC : (kv + 1) * BC, 0:D], V_shared[0:D, 0:BC], transpose=True)

    @T.macro
    def pv(P_shared, V_shared, pv_a_l0, pv_b_l0, pv_acc_l0c, O_tmp_ub):
        T.copy(P_shared[0:BR, 0:BC], pv_a_l0)
        if split_pv_head:
            pv_b_hi_l0 = T.alloc_l0b((64, BC), dtype)
            pv_hi_l0c = T.alloc_l0c((BR, 64), accum_dtype)
            T.copy(V_shared[0:64, 0:BC], pv_b_l0)
            T.gemm(pv_a_l0, pv_b_l0, pv_acc_l0c, transpose_B=True, clear_accum=True)
            T.copy(V_shared[64:128, 0:BC], pv_b_hi_l0)
            T.gemm(pv_a_l0, pv_b_hi_l0, pv_hi_l0c, transpose_B=True, clear_accum=True)
            T.dual_copy(pv_acc_l0c, O_tmp_ub[0:ROWS, 0:64])
            T.dual_copy(pv_hi_l0c, O_tmp_ub[0:ROWS, 64:128])
        else:
            if transpose_v_in_l0:
                T.copy(V_shared[0:BC, 0:D], pv_b_l0, transpose=True)
            else:
                T.copy(V_shared[0:D, 0:BC], pv_b_l0)
            T.gemm(pv_a_l0, pv_b_l0, pv_acc_l0c, transpose_B=True, clear_accum=True)
            T.dual_copy(pv_acc_l0c, O_tmp_ub[0:ROWS, 0:D])

    @T.macro
    def accumulate_output(O_tmp_ub, O_ub, alpha_ub):
        with T.SimdVF(latency=318):
            rescale_mask = S.pset(32, "PAT_ALL")
            for i in range(ROWS):
                alpha = S.vld(alpha_ub[i], "BRC_B32")
                for c in range(0, D, VL):
                    prev = S.vld(O_ub[i, c], "NORM")
                    cur = S.vld(O_tmp_ub[i, c], "NORM")
                    updated = S.vadd(S.vmul(alpha, prev, rescale_mask), cur, rescale_mask)
                    S.vsts(O_ub[i, c], updated, rescale_mask, "NORM_B32")

    @T.macro
    def kv_auto(
        kv,
        K,
        V,
        Q_shared,
        K_shared,
        V_shared,
        P_shared,
        qk_a_l0,
        qk_b_l0,
        pv_a_l0,
        pv_b_l0,
        qk_acc_l0c,
        pv_acc_l0c,
        S_ub,
        P_nz_ub,
        O_tmp_ub,
        O_ub,
        m_ub,
        l_ub,
        alpha_ub,
        old_m_ub,
        row_sum_ub,
    ):
        qk(kv, K, Q_shared, K_shared, qk_a_l0, qk_b_l0, qk_acc_l0c, S_ub)
        if load_v_before_softmax:
            load_v(kv, V, V_shared)
        softmax(S_ub, P_nz_ub, m_ub, l_ub, alpha_ub, old_m_ub, row_sum_ub)
        pack_p(P_nz_ub, P_shared)
        if not load_v_before_softmax:
            load_v(kv, V, V_shared)
        pv(P_shared, V_shared, pv_a_l0, pv_b_l0, pv_acc_l0c, O_tmp_ub)
        accumulate_output(O_tmp_ub, O_ub, alpha_ub)

    @T.macro
    def kv_manual(
        kv,
        K,
        V,
        Q_shared,
        K_shared,
        V_shared,
        P_shared,
        qk_a_l0,
        qk_b_l0,
        pv_a_l0,
        pv_b_l0,
        qk_acc_l0c,
        pv_acc_l0c,
        S_ub,
        P_nz_ub,
        O_tmp_ub,
        O_ub,
        m_ub,
        l_ub,
        alpha_ub,
        old_m_ub,
        row_sum_ub,
    ):
        # Fixed-stage solution under manual per-pipe source ordering. The
        # stage vector in source task order is:
        # [0,1,1,1,3,5,6,3,6,6,6,7,7].
        with T.Stage(0):
            T.copy(K[kv * BC : (kv + 1) * BC, 0:D], K_shared[0:BC, 0:D])
        with T.Stage(1):
            T.copy(Q_shared[0:BR, 0:D], qk_a_l0)
            T.copy(K_shared[0:BC, 0:D], qk_b_l0)
            T.gemm(qk_a_l0, qk_b_l0, qk_acc_l0c, transpose_B=True, clear_accum=True)
        with T.Stage(3):
            T.dual_copy(qk_acc_l0c, S_ub[0:ROWS, 0:BC])
        with T.Stage(5):
            softmax(S_ub, P_nz_ub, m_ub, l_ub, alpha_ub, old_m_ub, row_sum_ub)
        with T.Stage(6):
            pack_p(P_nz_ub, P_shared)
        with T.Stage(3):
            T.copy(V[kv * BC : (kv + 1) * BC, 0:D], V_shared[0:D, 0:BC], transpose=True)
        with T.Stage(6):
            T.copy(P_shared[0:BR, 0:BC], pv_a_l0)
            T.copy(V_shared[0:D, 0:BC], pv_b_l0)
            T.gemm(pv_a_l0, pv_b_l0, pv_acc_l0c, transpose_B=True, clear_accum=True)
        with T.Stage(7):
            T.dual_copy(pv_acc_l0c, O_tmp_ub[0:ROWS, 0:D])
            accumulate_output(O_tmp_ub, O_ub, alpha_ub)

    @T.macro
    def init_m_l(m_ub, l_ub):
        with T.SimdVF(latency=400):
            init_mask = S.pset(32, "PAT_ALL")
            zero = S.vdup(T.float32(0.0), accum_dtype, init_mask)
            initial_m = S.vdup(-T.infinity(accum_dtype), accum_dtype, init_mask)
            S.vsts(l_ub[0], zero, init_mask, "NORM_B32")
            S.vsts(m_ub[0], initial_m, init_mask, "NORM_B32")

    @T.macro
    def clear_O_ub(O_ub):
        with T.SimdVF(latency=142):
            clear_mask = S.pset(32, "PAT_ALL")
            output_zero = S.vdup(T.float32(0.0), accum_dtype, clear_mask)
            for i in range(ROWS):
                for c in range(0, D, VL):
                    S.vsts(O_ub[i, c], output_zero, clear_mask, "NORM_B32")

    @T.macro
    def finalize_fp32(mt, O, O_ub, l_ub):
        with T.SimdVF(latency=1780):
            normalize_mask = S.pset(32, "PAT_ALL")
            for i in range(ROWS):
                denominator = S.vld(l_ub[i], "BRC_B32")
                for c in range(0, D, VL):
                    normalized = S.vdiv(S.vld(O_ub[i, c], "NORM"), denominator, normalize_mask)
                    S.vsts(O_ub[i, c], normalized, normalize_mask, "NORM_B32")
        T.dual_copy(O_ub[0:ROWS, 0:D], O[mt * BR : (mt + 1) * BR, 0:D])

    @T.macro
    def finalize_cast(mt, O, O_ub, O_cast_ub, l_ub):
        with T.SimdVF(latency=1780):
            normalize_mask = S.pset(32, "PAT_ALL")
            for i in range(ROWS):
                denominator = S.vld(l_ub[i], "BRC_B32")
                for c in range(0, D, VL):
                    normalized = S.vdiv(S.vld(O_ub[i, c], "NORM"), denominator, normalize_mask)
                    S.vsts(O_ub[i, c], normalized, normalize_mask, "NORM_B32")
        with T.SimdVF(latency=193):
            cast_full = S.pset(32, "PAT_ALL")
            for r in range(ROWS):
                for c in range(0, D, VL):
                    ob = S.vcvt(S.vld(O_ub[r, c], "NORM"), out_dtype, cast_full)
                    S.vsts(O_cast_ub[r, c], ob, cast_full, "PK_B32")
        T.dual_copy(O_cast_ub[0:ROWS, 0:D], O[mt * BR : (mt + 1) * BR, 0:D])

    @T.macro
    def store_lse(mt, LSE, m_ub, l_ub, lse_ub):
        with T.SimdVF(latency=256):
            lse_mask = S.pset(32, "PAT_ALL")
            lse = S.vadd(S.vln(S.vld(l_ub[0], "NORM"), lse_mask), S.vld(m_ub[0], "NORM"), lse_mask)
            S.vsts(lse_ub[0], lse, lse_mask, "NORM_B32")
        T.dual_copy(lse_ub[0:ROWS], LSE[mt * BR : (mt + 1) * BR])

    kv_step = kv_manual if manual_schedule else kv_auto

    if not return_lse:

        @T.prim_func
        def main(
            Q: T.Buffer((q_len, D), dtype),
            K: T.Buffer((kv_len, D), dtype),
            V: T.Buffer(v_shape, dtype),
            O: T.Buffer((q_len, D), out_dtype),
        ):
            with T.Kernel(NUM_BLOCKS) as bx:
                Q_shared = T.alloc_l1((BR, D), dtype)
                K_shared = T.alloc_l1((BC, D), dtype)
                V_shared = T.alloc_l1(v_l1_shape, dtype)
                P_shared = T.alloc_l1((BR, BC), dtype)

                qk_a_l0 = T.alloc_l0a((BR, D), dtype)
                qk_b_l0 = T.alloc_l0b((BC, D), dtype)
                pv_a_l0 = T.alloc_l0a((BR, BC), dtype)
                pv_b_l0 = T.alloc_l0b((D, BC), dtype)
                qk_acc_l0c = T.alloc_l0c((BR, BC), accum_dtype)
                pv_acc_l0c = T.alloc_l0c((BR, D), accum_dtype)

                S_ub = T.alloc_shared((ROWS, BC), accum_dtype)
                P_nz_ub = T.alloc_shared((ROWS + 1, BC), dtype)
                T.annotate_layout({P_nz_ub: make_ascend_compact_nz_layout(P_nz_ub)})
                O_tmp_ub = T.alloc_shared((ROWS, D), accum_dtype)
                O_ub = T.alloc_shared((ROWS, D), accum_dtype)
                m_ub = T.alloc_shared((row_state_storage,), accum_dtype)
                l_ub = T.alloc_shared((row_state_storage,), accum_dtype)
                alpha_ub = T.alloc_shared((row_state_storage,), accum_dtype)
                old_m_ub = T.alloc_shared((row_state_storage,), accum_dtype)
                row_sum_ub = T.alloc_shared((row_state_storage,), accum_dtype)
                if p_buffer_versions is not None:
                    T.annotate_buffer_versions(
                        {
                            K_shared: 3,
                            V_shared: 3,
                            P_shared: p_buffer_versions,
                            qk_acc_l0c: 2,
                            pv_acc_l0c: 2,
                            S_ub: 3,
                            P_nz_ub: p_ub_versions,
                            alpha_ub: 3,
                            O_tmp_ub: 2,
                        }
                    )
                else:
                    T.annotate_buffer_versions(
                        {
                            K_shared: 3,
                            V_shared: 3,
                            qk_acc_l0c: 2,
                            pv_acc_l0c: 2,
                            S_ub: 3,
                            P_nz_ub: 2,
                            alpha_ub: 3,
                            O_tmp_ub: 2,
                        }
                    )

                for local_mt in T.serial(M_TILES_PER_BLOCK):
                    mt = bx * M_TILES_PER_BLOCK + local_mt
                    T.copy(Q[mt * BR : (mt + 1) * BR, 0:D], Q_shared[0:BR, 0:D])

                    init_m_l(m_ub, l_ub)
                    clear_O_ub(O_ub)

                    if keep_q_in_l0:
                        T.copy(Q_shared[0:BR, 0:D], qk_a_l0)

                    for kv in T.Pipelined(
                        NUM_KV_BLOCKS,
                        num_stages=PIPELINE_STAGES,
                        annotations={"enable_offset": True},
                    ):
                        kv_step(
                            kv,
                            K,
                            V,
                            Q_shared,
                            K_shared,
                            V_shared,
                            P_shared,
                            qk_a_l0,
                            qk_b_l0,
                            pv_a_l0,
                            pv_b_l0,
                            qk_acc_l0c,
                            pv_acc_l0c,
                            S_ub,
                            P_nz_ub,
                            O_tmp_ub,
                            O_ub,
                            m_ub,
                            l_ub,
                            alpha_ub,
                            old_m_ub,
                            row_sum_ub,
                        )

                    if is_cast_out:
                        # Byte reinterpretation only: aliases O_ub, consumes no extra
                        # UB capacity or buffer versions.
                        O_cast_ub = T.view(O_ub, (ROWS * 2, D), dtype=out_dtype)
                        finalize_cast(mt, O, O_ub, O_cast_ub, l_ub)
                    else:
                        finalize_fp32(mt, O, O_ub, l_ub)

        return main

    splits = 2 if split_kv else 1
    kv_tiles_per_split = NUM_KV_BLOCKS // splits
    launch_blocks = 28 if balance_28 else NUM_BLOCKS * splits
    local_tasks = 2 if balance_28 else M_TILES_PER_BLOCK
    partial_rows = 56 * BR if balance_28 else (q_len * splits if split_kv else q_len)

    if balanced_cores is not None:
        launch_blocks = balanced_cores
        local_tasks = T.ceildiv(NUM_M_TILES, balanced_cores) + 1
        partial_rows = (
            (NUM_M_TILES + balanced_cores - 1) * BR
            if isinstance(q_len, int)
            else T.dynamic("partial_rows")
        )
    total_tasks = NUM_M_TILES * NUM_KV_BLOCKS
    output_rows = partial_rows + q_len if direct_full_q else partial_rows
    output_base_tile = partial_rows // BR if direct_full_q else 0

    @T.prim_func
    def main_with_lse(
        Q: T.Buffer((q_len, D), dtype),
        K: T.Buffer((kv_len, D), dtype),
        V: T.Buffer((kv_len, D), dtype),
        O: T.Buffer((output_rows, D), out_dtype),
        LSE: T.Buffer((partial_rows,), accum_dtype),
    ):
        with T.Kernel(launch_blocks) as bx:
            Q_shared = T.alloc_l1((BR, D), dtype)
            K_shared = T.alloc_l1((BC, D), dtype)
            V_shared = T.alloc_l1((D, BC), dtype)
            P_shared = T.alloc_l1((BR, BC), dtype)

            qk_a_l0 = T.alloc_l0a((BR, D), dtype)
            qk_b_l0 = T.alloc_l0b((BC, D), dtype)
            pv_a_l0 = T.alloc_l0a((BR, BC), dtype)
            pv_b_l0 = T.alloc_l0b((64 if split_pv_head else D, BC), dtype)
            qk_acc_l0c = T.alloc_l0c((BR, BC), accum_dtype)
            pv_acc_l0c = T.alloc_l0c((BR, 64 if split_pv_head else D), accum_dtype)

            S_ub = T.alloc_shared((ROWS, BC), accum_dtype)
            P_nz_ub = T.alloc_shared((ROWS + 1, BC), dtype)
            T.annotate_layout({P_nz_ub: make_ascend_compact_nz_layout(P_nz_ub)})
            O_tmp_ub = T.alloc_shared((ROWS, D), accum_dtype)
            O_ub = T.alloc_shared((ROWS, D), accum_dtype)
            m_ub = T.alloc_shared((ROWS,), accum_dtype)
            l_ub = T.alloc_shared((ROWS,), accum_dtype)
            alpha_ub = T.alloc_shared((ROWS,), accum_dtype)
            old_m_ub = T.alloc_shared((ROWS,), accum_dtype)
            row_sum_ub = T.alloc_shared((ROWS,), accum_dtype)
            if split_kv or balance_28 or balanced_cores is not None:
                T.annotate_buffer_versions(
                    {
                        K_shared: 3, V_shared: 3, P_shared: 2,
                        qk_acc_l0c: 2, pv_acc_l0c: 2, S_ub: 3,
                        P_nz_ub: 2, alpha_ub: 3, O_tmp_ub: 2,
                    }
                )
            else:
                T.annotate_buffer_versions(
                    {
                        K_shared: 3,
                        V_shared: 3,
                        qk_acc_l0c: 2,
                        pv_acc_l0c: 2,
                        S_ub: 3,
                        P_nz_ub: 2,
                        alpha_ub: 3,
                        O_tmp_ub: 2,
                    }
                )

            if balanced_cores is not None:
                flat_begin = bx * total_tasks // launch_blocks
                flat_end = (bx + 1) * total_tasks // launch_blocks
            for local_mt in T.serial(local_tasks):
                if balanced_cores is not None:
                    mt = flat_begin // NUM_KV_BLOCKS + local_mt
                    kv_offset = T.max(flat_begin - mt * NUM_KV_BLOCKS, 0)
                    kv_count = T.min(flat_end - mt * NUM_KV_BLOCKS, NUM_KV_BLOCKS) - kv_offset
                    out_mt = mt + bx
                elif balance_28:
                    segment = bx % 7
                    # Seven segments per tail Q block: 5+5+5+5+4+4+4 KV tiles.
                    mt = T.if_then_else(local_mt == 0, bx, 28 + bx // 7)
                    kv_offset = T.if_then_else(
                        local_mt == 0, 0, segment * 4 + T.min(segment, 4)
                    )
                    kv_count = T.if_then_else(local_mt == 0, 32, T.if_then_else(segment < 4, 5, 4))
                    out_mt = bx + local_mt * 28
                elif split_kv:
                    mt = bx % NUM_BLOCKS
                    kv_offset = bx // NUM_BLOCKS * kv_tiles_per_split
                    kv_count = kv_tiles_per_split
                    out_mt = bx
                else:
                    mt = bx * M_TILES_PER_BLOCK + local_mt
                    kv_offset = 0
                    kv_count = kv_tiles_per_split
                    out_mt = mt
                if balanced_cores is None or kv_count > 0:
                    T.copy(Q[mt * BR : (mt + 1) * BR, 0:D], Q_shared[0:BR, 0:D])

                    init_m_l(m_ub, l_ub)
                    clear_O_ub(O_ub)

                    if split_kv or balance_28 or balanced_cores is not None:
                        T.copy(Q_shared[0:BR, 0:D], qk_a_l0)

                    for kv in T.Pipelined(
                        kv_count,
                        num_stages=PIPELINE_STAGES,
                        annotations={"enable_offset": True},
                    ):
                        kv_step(
                            kv + kv_offset,
                            K,
                            V,
                            Q_shared,
                            K_shared,
                            V_shared,
                            P_shared,
                            qk_a_l0,
                            qk_b_l0,
                            pv_a_l0,
                            pv_b_l0,
                            qk_acc_l0c,
                            pv_acc_l0c,
                            S_ub,
                            P_nz_ub,
                            O_tmp_ub,
                            O_ub,
                            m_ub,
                            l_ub,
                            alpha_ub,
                            old_m_ub,
                            row_sum_ub,
                        )

                    if direct_full_q and kv_count == NUM_KV_BLOCKS:
                        finalize_fp32(output_base_tile + mt, O, O_ub, l_ub)
                    else:
                        store_lse(out_mt, LSE, m_ub, l_ub, row_sum_ub)
                        if is_cast_out:
                            O_cast_ub = T.view(O_ub, (ROWS * 2, D), dtype=out_dtype)
                            finalize_cast(out_mt, O, O_ub, O_cast_ub, l_ub)
                        else:
                            finalize_fp32(out_mt, O, O_ub, l_ub)

    return main_with_lse
