"""Check sampled SDPA and compare 64K PV head splitting end to end."""

import argparse
import re

from analyze_cube_waits import operands
from compare_mha_stages import compare
from compare_mha_v_transpose import synchronized_latency_us
from mha_dispatch import compile_default_mha


def audit_source(source, independent_low_reuse=False):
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
        reuse_event = 7 if independent_low_reuse and slot == low else event
        reverse = f"PIPE_M, PIPE_MTE1, static_cast<event_t>({reuse_event})"
        if lines[copy].strip() != f"asc_sync_notify({forward});":
            raise ValueError("Missing V half-copy completion signal")
        if not any(line.strip() == f"asc_sync_wait({forward});" for line in lines[copy:mma]):
            raise ValueError("PV MMAD does not wait for its V half-copy")
        release_site = mma if independent_low_reuse and slot == low else mmads[high]
        release_block = lines[release_site:release_site + 4]
        before_copy = lines[(mmads[high] if slot == low else 0):copy - 1]
        if not any(line.strip() == f"asc_sync_notify({reverse});" for line in release_block):
            raise ValueError("Missing Cube release signal for the V half-slot")
        if not any(line.strip() == f"asc_sync_wait({reverse});" for line in before_copy):
            raise ValueError("Missing MTE1 reuse wait for the V half-slot")
    if independent_low_reuse:
        p_release = "asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>(1));"
        p_wait = "asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(1));"
        if p_release not in [line.strip() for line in lines[mmads[high]:mmads[high] + 4]]:
            raise ValueError("Missing P release after high PV")
        if p_wait not in [line.strip() for line in lines[copies[low]:mmads[low]]]:
            raise ValueError("Expected low V copy before the P reuse wait")
        p_ready = "PIPE_MTE1, PIPE_M, static_cast<event_t>(7)"
        p_copy = [index for index in range(copies[low], mmads[low] - 1)
                  if lines[index].strip().startswith("asc_copy_l12l0a(")]
        if len(p_copy) != 1 or lines[p_copy[0] + 1].strip() != f"asc_sync_notify({p_ready});":
            raise ValueError("Missing P completion signal after its L0A copy")
        v_wait = "asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>(1));"
        if not any(lines[index].strip() == v_wait and lines[index + 1].strip() == f"asc_sync_wait({p_ready});"
                   for index in range(p_copy[0] + 1, mmads[low] - 2)):
            raise ValueError("Low PV must wait for both V and P before MMAD")
    if stages[high] != stages[low] + 1:
        raise ValueError(f"PV half stages are not consecutive: low={stages[low]} high={stages[high]}")
    return {mmads[0]: "QK", mmads[low]: "PV", mmads[high]: "PV_high"}


def separate_low_reuse(source):
    """Rewrite audited AscendC only when the low V and P guards are equivalent."""
    sites = audit_source(source)
    lines = source.splitlines()
    low = next(index for index, phase in sites.items() if phase == "PV") - 1
    high = next(index for index, phase in sites.items() if phase == "PV_high") - 1
    slot = operands(lines[low])[2]
    copy = next(index for index, line in enumerate(lines[:low])
                if line.strip().startswith("asc_copy_l12l0b(") and operands(line)[0] == slot)
    old_pair = "PIPE_M, PIPE_MTE1, static_cast<event_t>(1)"
    new_pair = "PIPE_M, PIPE_MTE1, static_cast<event_t>(7)"
    if any(re.search(r"asc_sync_(?:notify|wait)\((?:PIPE_M, PIPE_MTE1|PIPE_MTE1, PIPE_M),", line)
           and not re.search(r"static_cast<event_t>\([0-6]\)\);$", line.strip()) for line in lines):
        raise ValueError("Cannot reserve a free PIPE_M to PIPE_MTE1 event")
    waits = [index for index, line in enumerate(lines) if line.strip() == f"asc_sync_wait({old_pair});"]
    signals = [index for index, line in enumerate(lines) if line.strip() == f"asc_sync_notify({old_pair});"]
    if len(waits) != 2 or len(signals) != 2 or not signals[0] < high < signals[1] < waits[0] < copy < low < waits[1]:
        raise ValueError("Unexpected shared P/V reuse event lifecycle")
    p_wait, drain = waits
    init = signals[0]
    indentation = lines[copy][:len(lines[copy]) - len(lines[copy].lstrip())]

    def enclosing_guard(index):
        return next(i for i in range(index - 1, -1, -1)
                    if lines[i].strip() and not lines[i].startswith(indentation))

    p_guard, v_guard = enclosing_guard(p_wait), enclosing_guard(copy)
    scalar = re.compile(r"int(?:32|64)_t (r(?:mod|div)_\d+) = ([^;{}]+);")
    scalars = {}
    for line in lines[:v_guard]:
        match = scalar.fullmatch(line.strip())
        if match:
            scalars[match[1]] = match[2]

    def expanded_guard(index):
        guard = lines[index].strip()
        for _ in range(8):
            expanded = re.sub(r"\br(?:mod|div)_\d+\b", lambda match: f"({scalars[match[0]]})", guard)
            if expanded == guard:
                return guard
            guard = expanded
        raise ValueError("Could not resolve generated stage guard temporaries")

    if expanded_guard(p_guard) != expanded_guard(v_guard):
        raise ValueError("P and low V stages have different guards")
    p_end = next(i for i in range(p_wait + 1, v_guard) if lines[i].strip() == "}")
    p_copies = [i for i in range(p_wait + 1, p_end) if lines[i].strip().startswith("asc_copy_l12l0a(")]
    if len(p_copies) != 1 or operands(lines[p_copies[0]])[0] != operands(lines[low])[1]:
        raise ValueError("Could not identify the P copy feeding low PV")
    p_ready_pair = "PIPE_MTE1, PIPE_M, static_cast<event_t>(7)"
    v_ready_wait = [i for i in range(copy + 2, low)
                    if lines[i].strip() == "asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>(1));"]
    if len(v_ready_wait) != 1:
        raise ValueError("Could not identify the low PV V completion wait")
    moved = lines[v_guard + 1:copy + 2]
    definitions = set()
    available = {match[1] for line in lines[:p_wait] if (match := scalar.fullmatch(line.strip()))}
    readiness_count = 0
    for line in moved:
        statement = line.strip()
        match = scalar.fullmatch(statement)
        expression = match[2] if match else statement
        if set(re.findall(r"\br(?:mod|div)_\d+\b", expression)) - available:
            raise ValueError("Low V copy depends on a temporary unavailable before P")
        if match:
            definitions.add(match[1])
            available.add(match[1])
        elif statement.startswith("asc_sync_wait(PIPE_MTE2, PIPE_MTE1,"):
            readiness_count += 1
        elif not statement.startswith(("asc_copy_l12l0b(", "asc_sync_notify(PIPE_MTE1, PIPE_M,")):
            raise ValueError("Unexpected operation before low V copy")
    if readiness_count != 1 or definitions.intersection(re.findall(r"\br(?:mod|div)_\d+\b", "\n".join(lines[copy + 2:]))):
        raise ValueError("Low V copy temporaries escape the relocated block")
    insertions = {
        init + 1: [lines[init].replace(old_pair, new_pair)],
        drain + 1: [lines[drain].replace(old_pair, new_pair)],
        p_wait: [lines[p_wait].replace(old_pair, new_pair), *moved],
        p_copies[0] + 1: [f"{indentation}asc_sync_notify({p_ready_pair});"],
        v_ready_wait[0] + 1: [f"{indentation}asc_sync_wait({p_ready_pair});"],
        low + 1: [f"{indentation}asc_sync_notify({new_pair});"],
    }
    result = []
    for index, line in enumerate(lines):
        result.extend(insertions.get(index, []))
        if not v_guard < index <= copy + 1:
            result.append(line)
    candidate = "\n".join(result) + "\n"
    audit_source(candidate, independent_low_reuse=True)
    return candidate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeat", type=int, default=30)
    parser.add_argument("--independent-low-reuse", action="store_true")
    parser.add_argument("--sdpa-only", action="store_true", help="run one checked invocation per route")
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
    candidate_label = "independent_low_reuse" if args.independent_low_reuse else "split_pv_head"
    labels = ("baseline", candidate_label)
    check_output(baseline(q, k, v)[rows], reference, len(rows), "baseline sampled SDPA")
    tilelang.disable_cache()
    audited = False

    def verify_generated_source(source, target):
        nonlocal audited
        if "asc_mmad(" in source:
            if args.independent_low_reuse:
                source = separate_low_reuse(source)
            else:
                audit_source(source)
            audited = True
        return source

    register_ascend_postproc(verify_generated_source)
    output = candidate(q, k, v)
    if not audited:
        raise RuntimeError("Candidate code generation did not run the L0B audit")
    check_output(output[rows], reference, len(rows), f"{candidate_label} sampled SDPA")
    print("AUDIT PASS K=32KiB V_low=16KiB V_high=16KiB")
    if args.independent_low_reuse:
        print("AUDIT PASS low V release follows low MMAD, low V copy precedes P reuse wait")
    if args.sdpa_only:
        return

    def latency_us(kernel):
        return synchronized_latency_us(lambda: kernel(q, k, v), torch.npu.synchronize, args.warmup, args.repeat)

    print("TIMING q=65536 kv=65536 backend=synchronized_host_wall merge=included")
    compare(baseline, candidate, latency_us, args.pairs, labels=labels)


if __name__ == "__main__":
    main()
