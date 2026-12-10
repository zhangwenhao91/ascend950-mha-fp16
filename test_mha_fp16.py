"""FP16 correctness and optional baseline timing on an Ascend NPU."""

import argparse

import pytest
import tilelang
import tilelang.ascend.language as T
import torch
import torch_npu  # noqa: F401 - register the NPU device with PyTorch

from core import FwdTiling, flash_attention_fwd

HEAD_DIM = 128
STATIC_SHAPES = ((4096, 4096),)
DYNAMIC_SHAPES = ((4096, 128), (4097, 128), (4097, 256))
ERROR_LIMIT = 0.05


def compile_baseline(dynamic, symbol=None):
    return compile_mha(dynamic, symbol=symbol, keep_q_in_l0=False)


def compile_mha(
    dynamic, *, tiling: FwdTiling | None = None, symbol=None, compile_flags=None,
    pretransposed_v=False, keep_q_in_l0=None, load_v_before_softmax=False, fused_softmax_rows=False,
    double_buffer_p=False, p_buffer_versions=None, p_ub_versions=2, transpose_v_in_l0=False,
):
    if dynamic:
        q_len, kv_len = T.dynamic("q_len"), T.dynamic("kv_len")
    else:
        q_len, kv_len = STATIC_SHAPES[0]
    program = flash_attention_fwd(
        q_len, kv_len, HEAD_DIM, out_dtype="float32", tiling=tiling, pretransposed_v=pretransposed_v,
        keep_q_in_l0=keep_q_in_l0,
        load_v_before_softmax=load_v_before_softmax,
        fused_softmax_rows=fused_softmax_rows,
        double_buffer_p=double_buffer_p,
        p_buffer_versions=p_buffer_versions,
        p_ub_versions=p_ub_versions,
        transpose_v_in_l0=transpose_v_in_l0,
    )
    if symbol is not None:
        program = program.with_attr("global_symbol", symbol)
    return tilelang.compile(
        program,
        out_idx=-1,
        pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True},
        **({"compile_flags": compile_flags} if compile_flags else {}),
    )


def make_inputs(q_len, kv_len):
    return tuple(
        torch.randn(length, HEAD_DIM, dtype=torch.float16, device="npu")
        for length in (q_len, kv_len, kv_len)
    )


def reference_output(q, k, v):
    # Upstream test oracle: PyTorch SDPA on the same input tensors.
    return torch.nn.functional.scaled_dot_product_attention(
        q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0)
    ).squeeze(0).float().cpu()


def check_output(actual, expected, q_len, label):
    if actual.dtype != torch.float32 or actual.shape != expected.shape or actual.shape != (q_len, HEAD_DIM):
        raise AssertionError(f"{label}: unexpected output shape or dtype")
    max_ref = expected.abs().max().item()
    max_diff = (actual.cpu() - expected).abs().max().item()
    rel = max_diff / max_ref
    summary = f"{label} max_abs={max_diff:.6g} rel={rel:.6g} limit={ERROR_LIMIT}"
    if not rel < ERROR_LIMIT:
        raise AssertionError(summary)
    print(f"PASS {summary}", flush=True)


def run_cases(dynamic, benchmark=False, *, baseline=False):
    mode = "dynamic" if dynamic else "static"
    shapes = DYNAMIC_SHAPES if dynamic else STATIC_SHAPES
    from mha_dispatch import compile_default_mha

    kernel = compile_baseline(dynamic) if baseline else compile_default_mha(dynamic)[0]
    torch.manual_seed(42)
    for q_len, kv_len in shapes:
        q, k, v = make_inputs(q_len, kv_len)
        actual = kernel(q, k, v)
        torch.npu.synchronize()
        case = f"{mode} q={q_len} kv={kv_len}"
        check_output(actual, reference_output(q, k, v), q_len, case)

        if benchmark:
            from compare_mha_v_transpose import synchronized_latency_us

            latency = synchronized_latency_us(
                lambda: kernel(q, k, v), torch.npu.synchronize, warmup=30, repeat=500,
            )
            label = "BASELINE" if baseline else "DEFAULT"
            print(f"{label} {case} latency_us={latency:.3f}", flush=True)


@pytest.mark.parametrize("dynamic", [False, True], ids=["static", "dynamic"])
def test_mha_fp16(dynamic):
    run_cases(dynamic)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", action="store_true", help="time each case after its correctness check")
    parser.add_argument("--baseline", action="store_true", help="use the original three-stage path")
    args = parser.parse_args()
    run_cases(dynamic=False, benchmark=args.benchmark, baseline=args.baseline)
    run_cases(dynamic=True, benchmark=args.benchmark, baseline=args.baseline)
