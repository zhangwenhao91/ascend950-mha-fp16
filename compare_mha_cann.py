"""Compare the default FP16 MHA path with CANN fused attention."""

import argparse
import json
import math
from pathlib import Path
from statistics import median

from compare_mha_stages import compare
from compare_mha_v_transpose import synchronized_latency_us
from mha_dispatch import compile_default_mha


LONG_LENGTHS = (8192, 16384, 32768, 65536)
PIPE_FIELDS = (
    "aic_mad", "aic_scalar", "aic_mte1", "aic_mte2", "aic_fixpipe",
    "aiv_vec", "aiv_scalar", "aiv_mte2", "aiv_mte3",
)


def profile_long_case(cann, current, q_len, kv_len, repeat):
    from tilelang.profiler import do_bench

    samples = {"cann": [], "default": []}
    variants = (("cann", cann), ("default", current))
    for order in (variants, variants[::-1], variants, variants[::-1]):
        for name, run in order:
            result = do_bench(run, backend="msprof_detail", _n_warmup=5, _n_repeat=repeat)
            samples[name].append(result)
    summary = {"q": q_len, "kv": kv_len, "repeat": repeat}
    for variant, profiles in samples.items():
        item = {"device_task_sum_median_us": median(p.dur_us for p in profiles)}
        item["pipe_ratio_medians"] = {
            field: median(getattr(p, field) for p in profiles)
            for field in PIPE_FIELDS if all(hasattr(p, field) for p in profiles)
        }
        summary[variant] = item
    print("DEVICE_PROFILE " + json.dumps(summary, allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeat", type=int, default=50)
    parser.add_argument(
        "--profile-long", action="store_true",
        help="run only 16K/32K/64K and add device task timing and pipe utilization",
    )
    parser.add_argument("--profile-stages", action="store_true", help="capture separate 64K forward/merge device times")
    parser.add_argument("--profile-output", type=Path, default=Path("local-profile-cann-stages"))
    args = parser.parse_args()
    if args.pairs < 2 or args.pairs % 2 or args.warmup < 0 or args.repeat < 1:
        parser.error("require even --pairs >= 2, --warmup >= 0 and --repeat >= 1")

    import torch_npu
    from test_mha_fp16 import DYNAMIC_SHAPES, HEAD_DIM, STATIC_SHAPES, check_output, make_inputs, torch

    static, static_dispatch = compile_default_mha(False)
    dynamic, dynamic_dispatch = compile_default_mha(True)
    scale = 1.0 / math.sqrt(HEAD_DIM)
    if args.profile_stages:
        cases = [(65536, 65536, dynamic, dynamic_dispatch)]
    elif args.profile_long:
        cases = [(n, n, dynamic, dynamic_dispatch) for n in LONG_LENGTHS if n >= 16384]
    else:
        cases = [(q, k, static, static_dispatch) for q, k in STATIC_SHAPES]
        cases += [(q, k, dynamic, dynamic_dispatch) for q, k in DYNAMIC_SHAPES]
        cases += [(n, n, dynamic, dynamic_dispatch) for n in LONG_LENGTHS]
    failed = False

    for q_len, kv_len, kernel, dispatch in cases:
        label = f"q={q_len} kv={kv_len}"
        torch.manual_seed(42)
        try:
            q, k, v = make_inputs(q_len, kv_len)
            cores, partition = dispatch(q, k)
            route = "pr42_contiguous" if partition else "whole_q"
            if partition and kernel is static and cores == 28:
                route = "pr42_direct_full_q"
            print(f"CASE {label} cube_cores={cores} route={route}", flush=True)
            q4, k4, v4 = (x.view(1, 1, -1, HEAD_DIM) for x in (q, k, v))

            def cann():
                return torch_npu.npu_fusion_attention(
                    q4, k4, v4, head_num=1, input_layout="BNSD",
                    scale=scale, keep_prob=1.0, sparse_mode=0,
                )[0]

            def current():
                return kernel(q, k, v)

            cann_output = cann().reshape(q_len, HEAD_DIM).float()
            current_output = current()
            torch.npu.synchronize()
            check_output(current_output, cann_output.cpu(), q_len, f"CANN match {label}")
            # A few evenly spaced rows cover head/tail and avoid a dense 64K² reference.
            indices = sorted({i * (q_len - 1) // 7 for i in range(8)})
            reference = torch.nn.functional.scaled_dot_product_attention(
                q4[:, :, indices].cpu().float(), k4.cpu().float(), v4.cpu().float(),
            ).reshape(len(indices), HEAD_DIM)
            check_output(cann_output[indices], reference, len(indices), f"CANN sampled SDPA {label}")
            check_output(current_output[indices], reference, len(indices), f"default sampled SDPA {label}")
            del cann_output, current_output, reference

            def latency_us(run):
                return synchronized_latency_us(run, torch.npu.synchronize, args.warmup, args.repeat)

            print(
                f"TIMING {label} backend=synchronized_host_wall merge=included "
                f"warmup={args.warmup} repeat={args.repeat}",
                flush=True,
            )
            compare(cann, current, latency_us, args.pairs, labels=("cann", "default"))
            if args.profile_long:
                profile_long_case(cann, current, q_len, kv_len, min(args.repeat, 10))
            if args.profile_stages:
                from profile_mha_stages import collect_stage_profiles

                args.profile_output.mkdir(mode=0o700, parents=True, exist_ok=False)
                stages = collect_stage_profiles(
                    cann, current, torch, torch_npu.profiler, args.profile_output / "raw", min(args.repeat, 10),
                )
                complete = all(
                    stages["default"].get(stage, {}).get("tasks_per_capture") == [min(args.repeat, 10)] * 4
                    for stage in ("forward", "merge")
                )
                summary = {
                    "q": q_len, "kv": kv_len,
                    "status": "ok" if complete and "unattributed" not in stages["default"] else "incomplete_attribution",
                    "stages": stages,
                }
                serialized = json.dumps(summary, allow_nan=False)
                (args.profile_output / "summary.json").write_text(serialized + "\n", encoding="utf-8")
                print("DEVICE_STAGES " + serialized, flush=True)
                failed |= summary["status"] != "ok"
        except (OSError, RuntimeError, AssertionError, ValueError) as error:
            failed = True
            print(f"CASE FAILED {label} {error}", flush=True)

    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
