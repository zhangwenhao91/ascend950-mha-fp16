"""FP16 correctness and optional baseline timing on an Ascend NPU."""

import argparse

import pytest
import tilelang
import tilelang.ascend.language as T
import torch
import torch_npu  # noqa: F401 - register the NPU device with PyTorch

from core import flash_attention_fwd

HEAD_DIM = 128
STATIC_SHAPES = ((4096, 4096),)
DYNAMIC_SHAPES = ((4096, 128), (4097, 128), (4097, 256))
ERROR_LIMIT = 0.05


def compile_baseline(dynamic, symbol=None):
    if dynamic:
        q_len, kv_len = T.dynamic("q_len"), T.dynamic("kv_len")
    else:
        q_len, kv_len = STATIC_SHAPES[0]
    program = flash_attention_fwd(q_len, kv_len, HEAD_DIM, out_dtype="float32")
    if symbol is not None:
        program = program.with_attr("global_symbol", symbol)
    return tilelang.compile(
        program,
        out_idx=-1,
        pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True},
    )


def make_inputs(q_len, kv_len):
    return tuple(
        torch.randn(length, HEAD_DIM, dtype=torch.float16, device="npu")
        for length in (q_len, kv_len, kv_len)
    )


def run_cases(dynamic, benchmark=False):
    mode = "dynamic" if dynamic else "static"
    shapes = DYNAMIC_SHAPES if dynamic else STATIC_SHAPES
    kernel = compile_baseline(dynamic)
    torch.manual_seed(42)
    for q_len, kv_len in shapes:
        q, k, v = make_inputs(q_len, kv_len)
        actual = kernel(q, k, v)
        torch.npu.synchronize()
        # Upstream test oracle: PyTorch SDPA on the same input tensors.
        expected = torch.nn.functional.scaled_dot_product_attention(
            q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0)
        ).squeeze(0).float().cpu()
        assert actual.dtype == torch.float32
        assert actual.shape == expected.shape == (q_len, HEAD_DIM)
        max_ref = expected.abs().max().item()
        max_diff = (actual.cpu() - expected).abs().max().item()
        rel = max_diff / max_ref
        case = f"{mode} q={q_len} kv={kv_len}"
        summary = f"{case} max_abs={max_diff:.6g} rel={rel:.6g} limit={ERROR_LIMIT}"
        assert rel < ERROR_LIMIT, summary
        print(f"PASS {summary}", flush=True)

        if benchmark:
            from tilelang.profiler import do_bench

            profile = do_bench(
                lambda: kernel(q, k, v),
                backend="msprof_detail",
                _n_warmup=30,
                _n_repeat=500,
            )
            print(f"BASELINE {case} latency_us={profile.dur_us:.3f}", flush=True)


@pytest.mark.parametrize("dynamic", [False, True], ids=["static", "dynamic"])
def test_mha_fp16(dynamic):
    run_cases(dynamic)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", action="store_true", help="time each case after its correctness check")
    args = parser.parse_args()
    run_cases(dynamic=False, benchmark=args.benchmark)
    run_cases(dynamic=True, benchmark=args.benchmark)
