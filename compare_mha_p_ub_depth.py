"""Compare two and three UB probability buffers on static FP16 MHA with resident Q."""

import argparse
import json
from pathlib import Path
import re
from tempfile import mkdtemp

from analyze_cube_waits import operands
from compare_mha_stages import compare
from diagnose_cube_stages import KV_TILES, logical_loop_window


def audit_handoff(source, expected_ub):
    lines = source.splitlines()
    handoffs = []
    for index, line in enumerate(lines):
        if not line.strip().startswith("asc_copy_ub2l1("):
            continue
        l1, ub, *_ = operands(line)
        if "buf_dyn_shmem" not in ub or "buf_dyn_l1" not in l1:
            raise ValueError("Unexpected UB-to-L1 probability copy operands")
        for address, expected, storage in ((ub, expected_ub, "UB"), (l1, 2, "L1")):
            moduli = {int(value) for value in re.findall(r"%(\d+)", address)}
            moduli.update(int(value) + 1 for value in re.findall(r"&(\d+)", address))
            if moduli != {expected}:
                raise ValueError(f"Could not verify {expected} {storage} slots in generated copy")
        before, after = [], []
        for statement in reversed(lines[:index]):
            if not statement.strip().startswith(("asc_sync_wait(", "asc_sync_intra_wait(")):
                break
            before.insert(0, statement.strip())
        for statement in lines[index + 1:]:
            if not statement.strip().startswith(("asc_sync_notify(", "asc_sync_intra_arrive(")):
                break
            after.append(statement.strip())
        if not before or not after:
            raise ValueError("Could not verify synchronization around the probability handoff")
        handoffs.append({
            "schedule_window": logical_loop_window(lines, index + 1, 0, KV_TILES),
            "waits": before,
            "signals": after,
        })
    if not handoffs:
        raise ValueError("No generated UB-to-L1 probability handoff was found")
    return handoffs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=int, default=8)
    args = parser.parse_args()
    if args.pairs < 2 or args.pairs % 2:
        parser.error("--pairs must be an even number of at least 2")

    from test_mha_fp16 import check_output, compile_mha, make_inputs, reference_output, torch
    from tilelang.profiler import do_bench

    q_len = kv_len = 4096
    baseline = compile_mha(dynamic=False, keep_q_in_l0=True, p_buffer_versions=2)
    candidate = compile_mha(dynamic=False, keep_q_in_l0=True, p_buffer_versions=2, p_ub_versions=3)
    labels = ("ub2_l1_2", "ub3_l1_2")
    audit_dir = Path(mkdtemp(prefix="local-profile-p-ub-audit-", dir="."))
    sources = [kernel.get_kernel_source() for kernel in (baseline, candidate)]
    for label, source in zip(labels, sources):
        (audit_dir / f"{label}.asc").write_text(source, encoding="utf-8")
    print(f"Generated code audit files: {audit_dir}", flush=True)
    baseline_handoff, candidate_handoff = (
        audit_handoff(source, expected) for source, expected in zip(sources, (2, 3))
    )
    (audit_dir / "handoffs.json").write_text(
        json.dumps(dict(zip(labels, (baseline_handoff, candidate_handoff))), indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        "AUDIT PASS ub_slots=2,3 l1_slots=2,2 "
        f"handoff_schedule_or_sync_changed={baseline_handoff != candidate_handoff}",
        flush=True,
    )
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
    reduction = compare(baseline, candidate, latency_us, args.pairs, labels=labels)
    print(f"PERF {'PASS' if reduction >= 2.0 else 'FAIL'} latency_reduction_pct={reduction:.2f} minimum_pct=2.00")


if __name__ == "__main__":
    main()
