"""Check sampled SDPA and compare 64K PV head splitting end to end."""

import argparse
import re

from analyze_cube_waits import operands
from compare_mha_stages import compare
from compare_mha_v_transpose import synchronized_latency_us
from mha_dispatch import compile_default_mha


def audit_source(source):
    """Require the verified three-slot layout and overlap-capable wait order."""
    lines = source.splitlines()
    copies = {}
    mmads = {}
    for index, line in enumerate(lines, 1):
        statement = line.strip()
        for prefix, slots, operand_index in (
            ("asc_copy_l12l0b(", copies, 0), ("asc_mmad(", mmads, 2),
        ):
            if statement.startswith(prefix):
                operand = operands(statement)[operand_index]
                match = re.fullmatch(r"\(\(__cb__half\*\)buf_dyn_l0b(?:\+(\d+))?\)", operand)
                if not match:
                    raise ValueError("Unrecognized L0B operand")
                slot = int(match[1] or 0)
                if slot in slots:
                    raise ValueError("Unexpected duplicate L0B site")
                slots[slot] = index
    low, high = 16384, 24576
    if set(copies) != {0, low, high} or set(mmads) != set(copies):
        raise ValueError("Expected one K slot and two disjoint V half slots")
    if not copies[high] < mmads[high] < copies[low] < mmads[low]:
        raise ValueError("Expected the high-half copy before the current tick's low-half work")
    stages = {}
    for slot, event in ((high, 0), (low, 1)):
        copy, mma = copies[slot], mmads[slot]
        stage_bounds = []
        for site in (copy, mma):
            indent = len(lines[site - 1]) - len(lines[site - 1].lstrip())
            guard = next(
                (line.strip() for line in reversed(lines[:site - 1])
                 if line.strip() and len(line) - len(line.lstrip()) < indent),
                "",
            )
            bound = re.search(r"\(\s*(\d+)\s*<=\s*kv\s*\)|\(\s*kv\s*>=\s*(\d+)\s*\)", guard)
            if not guard.startswith("if ") or not bound:
                raise ValueError(f"Missing PV half pipeline lower bound for L0B slot {slot}")
            stage_bounds.append(int(bound[1] or bound[2]))
        if stage_bounds[0] != stage_bounds[1]:
            raise ValueError(f"PV half copy and MMAD use different stages for L0B slot {slot}")
        stages[slot] = stage_bounds[0]
        expected_width = operands(lines[mma - 1])[5]
        if expected_width != "64":
            raise ValueError("Expected a 64-column PV MMAD for each half")
        forward = f"PIPE_MTE1, PIPE_M, static_cast<event_t>({event})"
        reverse = f"PIPE_M, PIPE_MTE1, static_cast<event_t>({event})"
        if lines[copy].strip() != f"asc_sync_notify({forward});":
            raise ValueError("Missing V half-copy completion signal")
        if not any(line.strip() == f"asc_sync_wait({forward});" for line in lines[copy:mma]):
            raise ValueError("PV MMAD does not wait for its V half-copy")
        release_block = lines[mmads[high]:mmads[high] + 4]
        before_copy = lines[(mmads[high] if slot == low else 0):copy - 1]
        if not any(line.strip() == f"asc_sync_notify({reverse});" for line in release_block):
            raise ValueError("Missing Cube release signal for the V half-slot")
        if not any(line.strip() == f"asc_sync_wait({reverse});" for line in before_copy):
            raise ValueError("Missing MTE1 reuse wait for the V half-slot")
    if stages[high] != stages[low] + 1:
        raise ValueError(f"PV half stages are not consecutive: low={stages[low]} high={stages[high]}")
    return {mmads[0]: "QK", mmads[low]: "PV", mmads[high]: "PV_high"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeat", type=int, default=30)
    args = parser.parse_args()
    if args.pairs < 2 or args.pairs % 2 or args.warmup < 1 or args.repeat < 1:
        parser.error("use an even pair count of at least 2 and positive warmup/repeat counts")

    from test_mha_fp16 import check_output, make_inputs, torch
    import tilelang
    from tilelang.ascend.callback import register_ascend_postproc

    length = 65536
    torch.manual_seed(42)
    q, k, v = make_inputs(length, length)
    baseline, dispatch = compile_default_mha(dynamic=True)
    candidate, _ = compile_default_mha(dynamic=True, split_pv_head=True)
    if dispatch(q, k) != (28, True):
        parser.error("requires the 28-Cube contiguous route")
    rows = [i * (length - 1) // 31 for i in range(32)]
    reference = torch.nn.functional.scaled_dot_product_attention(
        q[rows].cpu().float()[None, None], k.cpu().float()[None, None], v.cpu().float()[None, None],
    ).reshape(len(rows), q.shape[-1])
    labels = ("baseline", "split_pv_head")
    check_output(baseline(q, k, v)[rows], reference, len(rows), "baseline sampled SDPA")
    tilelang.disable_cache()
    audited = False

    def verify_generated_source(source, target):
        nonlocal audited
        if "asc_mmad(" in source:
            audit_source(source)
            audited = True
        return source

    register_ascend_postproc(verify_generated_source)
    output = candidate(q, k, v)
    if not audited:
        raise RuntimeError("Candidate code generation did not run the L0B audit")
    check_output(output[rows], reference, len(rows), "split_pv_head sampled SDPA")
    print("AUDIT PASS K=32KiB V_low=16KiB V_high=16KiB")

    def latency_us(kernel):
        return synchronized_latency_us(lambda: kernel(q, k, v), torch.npu.synchronize, args.warmup, args.repeat)

    print("TIMING q=65536 kv=65536 backend=synchronized_host_wall merge=included")
    compare(baseline, candidate, latency_us, args.pairs, labels=labels)


if __name__ == "__main__":
    main()
