"""Select a static P2 schedule from the current Ascend device's Cube count."""

import argparse

from compare_mha_stages import compare
from compare_mha_v_transpose import synchronized_latency_us


def compile_auto_mha(device):
    import tilelang
    from core import flash_attention_fwd
    from test_mha_fp16 import compile_mha, torch

    device = torch.device(device)
    index = torch.npu.current_device() if device.index is None else device.index
    cores = int(torch.npu.get_device_properties(index).cube_core_num)
    if cores != 28:
        return compile_mha(dynamic=False, keep_q_in_l0=True, p_buffer_versions=2), cores, "whole_q"

    partial = tilelang.compile(
        flash_attention_fwd(
            4096, 4096, 128, out_dtype="float32", return_lse=True,
            keep_q_in_l0=True, p_buffer_versions=2, balance_28=True,
        ),
        out_idx=[3, 4],
        pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True},
    )

    def run(q, k, v):
        outputs, lse = partial(q, k, v)
        whole_rows = 28 * 128
        weights = torch.softmax(lse[whole_rows:].view(4, 7, 128, 1), dim=1)
        tail = (outputs[whole_rows:].view(4, 7, 128, 128) * weights).sum(dim=1)
        return torch.cat((outputs[:whole_rows], tail.view(4 * 128, 128)), dim=0)

    return run, cores, "selective_tail_split"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=int, default=8)
    args = parser.parse_args()
    if args.pairs < 2 or args.pairs % 2:
        parser.error("--pairs must be an even number of at least 2")

    from test_mha_fp16 import check_output, compile_mha, make_inputs, reference_output, torch

    torch.manual_seed(42)
    inputs = make_inputs(4096, 4096)
    baseline = compile_mha(dynamic=False, keep_q_in_l0=True, p_buffer_versions=2)
    candidate, cores, route = compile_auto_mha(inputs[0].device)
    print(f"DISPATCH cube_cores={cores} route={route}", flush=True)
    expected = reference_output(*inputs)
    for label, kernel in (("p2", baseline), ("auto", candidate)):
        actual = kernel(*inputs)
        torch.npu.synchronize()
        check_output(actual, expected, 4096, label)

    def latency_us(kernel):
        return synchronized_latency_us(
            lambda: kernel(*inputs), torch.npu.synchronize, warmup=30, repeat=500,
        )

    print("TIMING static q=4096 kv=4096 backend=synchronized_host_wall merge=included", flush=True)
    reduction = compare(baseline, candidate, latency_us, args.pairs, labels=("p2", "auto"))
    print(f"PERF {'PASS' if reduction >= 2.0 else 'FAIL'} latency_reduction_pct={reduction:.2f} minimum_pct=2.00")


if __name__ == "__main__":
    main()
