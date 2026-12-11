"""Default FP16 MHA launcher with PR #42 contiguous task partitioning."""

from functools import lru_cache

SHORT_KV_LIMIT = 256


def merge_partials(q_len, kv_len, cores):
    import tilelang.ascend.language as T
    from tilelang.ascend.language import simd as S

    rows, dim, tile = 64, 128, 128
    q_tiles = T.ceildiv(q_len, tile)
    kv_tiles = kv_len // tile
    tasks = q_tiles * kv_tiles
    workspace_rows = (
        (q_tiles + cores - 1) * tile if isinstance(q_len, int) else T.dynamic("merge_workspace_rows")
    )

    @T.prim_func
    def merge(
        partials: T.Buffer((workspace_rows, dim), "float32"),
        lse: T.Buffer((workspace_rows,), "float32"),
        K: T.Buffer((kv_len, dim), "float16"),
        output: T.Buffer((q_len, dim), "float32"),
    ):
        with T.Kernel(T.ceildiv(q_len, rows)) as block:
            accum = T.alloc_shared((rows, dim), "float32")
            other = T.alloc_shared((rows, dim), "float32")
            lse0 = T.alloc_shared((rows,), "float32")
            lse1 = T.alloc_shared((rows,), "float32")
            q_tile = block // 2
            first = ((q_tile * kv_tiles + 1) * cores - 1) // tasks
            last = ((q_tile + 1) * kv_tiles * cores - 1) // tasks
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


def should_partition(q_len, kv_len, cores):
    q_tiles = (q_len + 127) // 128
    return kv_len > SHORT_KV_LIMIT and 1 < cores < q_tiles and q_tiles % cores != 0


def compile_default_mha(dynamic, *, direct_full_q=True, split_pv_head=False):
    import tilelang
    import tilelang.ascend.language as T
    import torch

    from core import flash_attention_fwd

    q_dim = T.dynamic("q_len") if dynamic else 4096
    kv_dim = T.dynamic("kv_len") if dynamic else 4096
    configs = {tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True}

    @lru_cache(maxsize=None)
    def compile_route(index, partition_cores):
        with torch.npu.device(index):
            if not partition_cores:
                return tilelang.compile(
                    flash_attention_fwd(
                        q_dim, kv_dim, out_dtype="float32",
                        p_buffer_versions=None if dynamic else 2,
                    ),
                    out_idx=-1,
                    pass_configs=configs,
                ), None
            direct = direct_full_q and not dynamic and partition_cores == 28
            forward = tilelang.compile(
                flash_attention_fwd(
                    q_dim, kv_dim, out_dtype="float32", return_lse=True, keep_q_in_l0=True,
                    p_buffer_versions=2, balanced_cores=partition_cores,
                    direct_full_q=direct,
                    split_pv_head=split_pv_head and dynamic and partition_cores == 28,
                ),
                out_idx=None if dynamic else [3, 4],
                pass_configs=configs,
                compile_flags=["-fno-jump-tables"],
            )
            merge = tilelang.compile(
                merge_cross_core_tiles() if direct else merge_partials(q_dim, kv_dim, partition_cores),
                out_idx=None if dynamic or direct else -1,
                pass_configs=configs,
                compile_flags=["-fno-jump-tables"],
            )
            return forward, merge

    @lru_cache(maxsize=None)
    def cube_cores(index):
        return int(torch.npu.get_device_properties(index).cube_core_num)

    def dispatch(q, k):
        cores = cube_cores(q.device.index)
        return cores, should_partition(q.shape[0], k.shape[0], cores)

    def run(q, k, v):
        if k.shape[0] <= SHORT_KV_LIMIT:
            forward, _ = compile_route(q.device.index, 0)
            return forward(q, k, v)

        cores, partition = dispatch(q, k)
        forward, merge = compile_route(q.device.index, cores if partition else 0)
        if merge is None:
            return forward(q, k, v)
        if not dynamic:
            if direct_full_q and cores == 28:
                storage, lse = forward(q, k, v)
                merge(storage, lse)
                return storage[-4096:]
            return merge(*forward(q, k, v), k)

        q_tiles = (q.shape[0] + 127) // 128
        workspace_rows = (q_tiles + cores - 1) * 128
        partials = torch.empty((workspace_rows, 128), dtype=torch.float32, device=q.device)
        lse = torch.empty((workspace_rows,), dtype=torch.float32, device=q.device)
        output = torch.empty(q.shape, dtype=torch.float32, device=q.device)
        forward(q, k, v, partials, lse)
        merge(partials, lse, k, output)
        return output

    return run, dispatch
