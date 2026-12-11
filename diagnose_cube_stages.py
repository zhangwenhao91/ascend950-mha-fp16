"""Measure tagged Cube dependency-wait and MMAD windows for P2 and P3."""

import argparse
import ast
from collections import Counter, defaultdict
import json
import math
import operator
from pathlib import Path
import re
import shutil
from statistics import median
import subprocess
import sys

from analyze_cube_waits import CUBE_TRACK, CUBE_WAIT, inspect_source, operands
from diagnose_static_overlap import trace_events


SYMBOL = "mha_cube_stages"
REGIONS = {
    11: ("QK", "dependency_wait"),
    12: ("QK", "mmad"),
    21: ("PV", "dependency_wait"),
    22: ("PV", "mmad"),
}
KV_TILES = 32
LONG_FORWARD_REGIONS = {
    11: REGIONS[11],
    12: REGIONS[12],
    22: REGIONS[22],
    23: ("PV", "fix_to_cube_wait"),
    24: ("PV", "mte1_to_cube_wait"),
}
SPLIT_PV_REGIONS = {
    **LONG_FORWARD_REGIONS,
    25: ("PV_high", "mmad"),
    26: ("PV_high", "fix_to_cube_wait"),
    27: ("PV_high", "mte1_to_cube_wait"),
}
INDEPENDENT_PV_REGIONS = {**SPLIT_PV_REGIONS, 28: ("PV", "p_to_cube_wait")}
READY_REGIONS = {31: ("P", "readiness_wait"), 32: ("V", "readiness_wait")}
LONG_READY_REGIONS = {**READY_REGIONS, 33: ("P", "l1_to_l0"), 34: ("V", "l1_to_l0")}
SPLIT_LOW_READY_REGIONS = {
    35: ("V_low", "l0b_reuse_wait"),
    36: ("V_low", "upstream_readiness_wait"),
    37: ("V_low", "l1_to_l0b"),
}
P_HANDOFF_REGIONS = {
    38: ("P", "l0a_reuse_wait"),
    39: ("P", "ub_to_l1_ready_wait"),
    40: ("P", "l1_to_l0a"),
}
P_SOFTMAX_TAG = 41
P_TRANSFER_TAG = 42
MTE1_TRACK = re.compile(r"(?<![A-Z0-9])MTE1(?![A-Z0-9])")


def event_slots(expression):
    """Evaluate generated ping-pong flag expressions over a full tile loop."""
    operators = {
        ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Mod: operator.mod, ast.BitAnd: operator.and_, ast.BitOr: operator.or_,
        ast.RShift: operator.rshift,
    }

    def evaluate(node, tick):
        if isinstance(node, ast.Constant) and type(node.value) is int:
            return node.value
        if isinstance(node, ast.Name):
            return tick
        if isinstance(node, ast.BinOp) and type(node.op) in operators:
            return operators[type(node.op)](evaluate(node.left, tick), evaluate(node.right, tick))
        raise ValueError("Unsupported generated synchronization flag expression")

    try:
        tree = ast.parse(expression, mode="eval")
        if len({node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}) > 1:
            return None
        return frozenset(evaluate(tree.body, tick) for tick in range(KV_TILES))
    except (SyntaxError, ValueError, ZeroDivisionError):
        return None


def probability_ready_slots(lines):
    slots = set()
    for index, line in enumerate(lines):
        if not line.strip().startswith("asc_copy_ub2l1("):
            continue
        for following in lines[index + 1:]:
            statement = following.strip()
            if not statement.startswith(("asc_sync_notify(", "asc_sync_intra_arrive(")):
                break
            if statement.startswith("asc_sync_intra_arrive("):
                pipe, flag = operands(statement)
                if pipe == "PIPE_MTE3":
                    flags = event_slots(flag)
                    if flags:
                        slots.add(flags)
    return slots


def instrument_split_low_ready(source, start, count, independent_low_reuse=False):
    from compare_mha_split_pv_head import audit_source

    sites = audit_source(source, independent_low_reuse)
    lines = source.splitlines()
    mma = next(index for index, phase in sites.items() if phase == "PV") - 1
    slot = operands(lines[mma])[2]
    copy = next(
        index for index, line in enumerate(lines[:mma])
        if line.strip().startswith("asc_copy_l12l0b(") and operands(line)[0] == slot
    )
    indent = lines[copy][:len(lines[copy]) - len(lines[copy].lstrip())]
    guard = next(
        index for index in range(copy - 1, -1, -1)
        if lines[index].strip() and not lines[index].startswith(indent)
    )
    complete = operands(lines[copy + 1])
    reuse_event = "static_cast<event_t>(7)" if independent_low_reuse else complete[2]
    reverse = ["PIPE_M", "PIPE_MTE1", reuse_event]
    previous_high = next(index for index, phase in sites.items() if phase == "PV_high")
    waits = {
        index: operands(lines[index])
        for index in range(previous_high, copy)
        if lines[index].strip().startswith("asc_sync_wait(")
    }
    reuse = [index for index, args in waits.items() if args == reverse]
    ready = [
        index for index, args in waits.items()
        if index > guard and args[:2] == ["PIPE_MTE2", "PIPE_MTE1"]
    ]
    if len(reuse) != 1 or len(ready) != 1 or not reuse[0] < ready[0] < copy:
        raise ValueError("Could not verify low V reuse and upstream waits before the copy")

    aic = next(index for index, line in enumerate(lines) if line.strip().startswith("if ASC_IS_AIC"))
    before, after = defaultdict(list), defaultdict(list)
    after[aic].extend(("    int mha_v_low_reuse = 0;", "    int mha_v_low_copy = 0;"))
    for index, tag in zip((reuse[0], ready[0], copy), SPLIT_LOW_READY_REGIONS):
        prefix = lines[index][:len(lines[index]) - len(lines[index].lstrip())]
        counter = "mha_v_low_reuse" if index == reuse[0] else "mha_v_low_copy"
        condition = f"({start} <= {counter} && {counter} < {start + count})"
        before[index].append(f"{prefix}if {condition} {{ bisheng::cce::mark_stamp<PIPE_MTE1>({tag | 0x400}); }}")
        after[index].append(f"{prefix}if {condition} {{ bisheng::cce::mark_stamp<PIPE_MTE1>({tag | 0xC00}); }}")
    after[reuse[0]].append(" " * (len(lines[reuse[0]]) - len(lines[reuse[0]].lstrip())) + "++mha_v_low_reuse;")
    after[copy + 1].append(f"{indent}++mha_v_low_copy;")
    result = []
    for index, line in enumerate(lines):
        result.extend(before[index])
        result.append(line)
        result.extend(after[index])
    return "\n".join(result) + "\n"


def instrument_p_handoff(source, start, count):
    from compare_mha_split_pv_head import audit_source

    lines = source.splitlines()
    sites = audit_source(source, independent_low_reuse=True)
    pv = next(index for index, phase in sites.items() if phase == "PV") - 1
    high = next(index for index, phase in sites.items() if phase == "PV_high") - 1
    p_slot = operands(lines[pv])[1]
    copies = [
        index for index in range(high + 1, pv)
        if lines[index].strip().startswith("asc_copy_l12l0a(") and operands(lines[index])[0] == p_slot
    ]
    if len(copies) != 1:
        raise ValueError("Expected one P copy feeding low PV")
    copy = copies[0]
    producer_slots = probability_ready_slots(lines)
    first_ready = copy
    ready_slots = set()
    while first_ready > high + 1 and lines[first_ready - 1].strip().startswith("asc_sync_intra_wait("):
        pipe, flags = operands(lines[first_ready - 1])
        slots = event_slots(flags)
        if pipe != "PIPE_MTE1" or slots is None:
            raise ValueError("Could not resolve a P readiness flag")
        ready_slots.add(slots)
        first_ready -= 1
    # The two vector subblocks signal the same base flag in separate banks.
    if not any({base, frozenset(flag + 16 for flag in base)} == ready_slots for base in producer_slots):
        raise ValueError("P waits do not match the UB-to-L1 producer and its second flag bank")
    reuse = first_ready - 1
    if copy - first_ready != 2 or lines[reuse].strip() != "asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(1));":
        raise ValueError("Expected P L0A reuse wait followed by two P readiness waits")

    aic = next(index for index, line in enumerate(lines) if line.strip().startswith("if ASC_IS_AIC"))
    indent = lines[copy][:len(lines[copy]) - len(lines[copy].lstrip())]
    condition = f"({start} <= mha_p_handoff && mha_p_handoff < {start + count})"
    before, after = defaultdict(list), defaultdict(list)
    after[aic].append("    int mha_p_handoff = 0;")
    for tag, (first, last) in zip(P_HANDOFF_REGIONS, ((reuse, reuse), (first_ready, copy - 1), (copy, copy))):
        before[first].append(f"{indent}if {condition} {{ bisheng::cce::mark_stamp<PIPE_MTE1>({tag | 0x400}); }}")
        after[last].append(f"{indent}if {condition} {{ bisheng::cce::mark_stamp<PIPE_MTE1>({tag | 0xC00}); }}")
    after[copy + 1].append(f"{indent}++mha_p_handoff;")
    result = []
    for index, line in enumerate(lines):
        result.extend(before[index])
        result.append(line)
        result.extend(after[index])
    return "\n".join(result) + "\n"


def instrument_p_producer(source, start, count):
    from compare_mha_split_pv_head import audit_source

    sites = audit_source(source, independent_low_reuse=True)
    lines = source.splitlines()
    aiv = next(index for index, line in enumerate(lines) if line.strip().startswith("if ASC_IS_AIV"))
    pv = next(index for index, phase in sites.items() if phase == "PV") - 1
    high = next(index for index, phase in sites.items() if phase == "PV_high") - 1
    p_slot = operands(lines[pv])[1]
    p_copies = [
        i for i in range(high + 1, pv)
        if lines[i].strip().startswith("asc_copy_l12l0a(") and operands(lines[i])[0] == p_slot
    ]
    if len(p_copies) != 1:
        raise ValueError("Could not identify P's L1-to-L0A consumer")
    p_copy = p_copies[0]
    consumer_flags = set()
    for line in reversed(lines[high + 1:p_copy]):
        if not line.strip().startswith("asc_sync_intra_wait(PIPE_MTE1,"):
            break
        slots = event_slots(operands(line)[1])
        if slots:
            consumer_flags.add(slots)
    scalar = re.compile(r"int(?:32|64)_t r(?:mod|div)_\d+ = [^;{}]+;")
    def p_ring_address(operand):
        if "buf_dyn_l1" not in operand:
            return None
        offset = operand.split("buf_dyn_l1", 1)[1]
        # UB-to-L1 writes one vector subblock within the same P ring slot.
        offset = re.sub(r"\+\(sid\*\d+\)|\+\(\d+\*sid\)", "", offset)
        return offset.replace("(", "").replace(")", "")

    p_address = p_ring_address(operands(lines[p_copy])[1])
    if p_address is None:
        raise ValueError("Could not resolve the P consumer's L1 ring address")
    producers = {}
    matching_flags = 0
    for signal in range(aiv + 1, len(lines)):
        statement = lines[signal].strip()
        if not statement.startswith("asc_sync_intra_arrive(PIPE_MTE3,"):
            continue
        slots = event_slots(operands(statement)[1])
        if not slots or {slots, frozenset(flag + 16 for flag in slots)} != consumer_flags:
            continue
        matching_flags += 1
        indent = re.match(r"\s*", lines[signal]).group()
        for i in range(signal - 1, aiv, -1):
            if not lines[i].startswith(indent):
                break
            preceding = lines[i].strip()
            if preceding.startswith("asc_copy_ub2l1("):
                if p_ring_address(operands(preceding)[0]) == p_address:
                    # Time the first notification that makes this copy visible.
                    producers.setdefault(i, signal)
                break
            if not (scalar.fullmatch(preceding) or preceding.startswith(("asc_sync_notify(", "asc_sync_intra_arrive("))):
                break
    if len(producers) != 1:
        raise ValueError(
            f"Expected one P UB-to-L1 copy matched by flags and L1 ring address, "
            f"found {len(producers)} copies from {matching_flags} matching notifications"
        )
    copy, ready_signal = next(iter(producers.items()))
    qk_ready_flags = {
        event_slots(operands(line)[1])
        for line in lines[:aiv]
        if line.strip().startswith("asc_sync_intra_arrive(PIPE_FIX,")
    }
    softmax_sites = []
    for index in range(aiv + 1, len(lines) - 1):
        line = lines[index].strip()
        if not re.match(r"\w+_simd_vf_\d+\(", line):
            continue
        wait = lines[index - 1].strip()
        if wait.startswith("asc_sync_intra_wait(PIPE_V,"):
            flags = event_slots(operands(wait)[1])
            indent = re.match(r"\s*", lines[index]).group()
            following = []
            for statement in lines[index + 1:]:
                if not statement.startswith(indent):
                    break
                following.append(statement.strip())
            if flags is not None and flags in qk_ready_flags and any(
                statement.startswith("asc_sync_notify(PIPE_V, PIPE_MTE3,") for statement in following
            ):
                softmax_sites.append(index)
    if len(softmax_sites) != 1:
        raise ValueError("Could not identify the softmax consumer of the QK result")
    softmax = softmax_sites[0]

    def block(index):
        indent = len(lines[index]) - len(lines[index].lstrip())
        first = next(i for i in range(index - 1, aiv, -1)
                     if lines[i].strip() and len(lines[i]) - len(lines[i].lstrip()) < indent)
        last = next(i for i in range(index + 1, len(lines))
                    if lines[i].strip() and len(lines[i]) - len(lines[i].lstrip()) < indent)
        if not lines[first].strip().startswith("if ") or lines[last].strip() != "}":
            raise ValueError("Could not verify P producer stage scope")
        return first, last

    _, softmax_end = block(softmax)
    copy_start, _ = block(copy)
    if sum(line.strip().startswith("asc_sync_notify(PIPE_V, PIPE_MTE3,")
           for line in lines[softmax + 1:softmax_end]) != 1 or sum(
        line.strip().startswith("asc_sync_wait(PIPE_V, PIPE_MTE3,")
        for line in lines[copy_start + 1:copy]
    ) != 1:
        raise ValueError("Could not verify V-to-MTE3 softmax handoff")

    before, after = defaultdict(list), defaultdict(list)
    after[aiv].extend(("    int mha_softmax_visit = 0;", "    int mha_p_store_visit = 0;"))
    for first, last, pipe, tag, counter in (
        (softmax, softmax, "PIPE_V", P_SOFTMAX_TAG, "mha_softmax_visit"),
        (copy, ready_signal, "PIPE_MTE3", P_TRANSFER_TAG, "mha_p_store_visit"),
    ):
        indent = re.match(r"\s*", lines[first]).group()
        condition = f"({start} <= {counter} && {counter} < {start + count})"
        before[first].append(f"{indent}if {condition} {{ bisheng::cce::mark_stamp<{pipe}>({tag | 0x400}); }}")
        after[last].append(f"{indent}if {condition} {{ bisheng::cce::mark_stamp<{pipe}>({tag | 0xC00}); }}")
        after[last].append(f"{indent}++{counter};")
    output = []
    for index, line in enumerate(lines):
        output.extend(before[index])
        output.append(line)
        output.extend(after[index])
    return "\n".join(output) + "\n"


def instrument_pv_ready(source, occurrence_window=None):
    lines = source.splitlines()
    _, sites, _ = inspect_source(lines, set(), set())
    pv = [line for line, phase in sites.items() if phase == "PV"]
    if len(pv) != 1:
        raise ValueError("Expected one identifiable PV MMAD")
    _, p_operand, v_operand, *_ = operands(lines[pv[0] - 1])
    p_ready_slots = probability_ready_slots(lines)
    tagged = defaultdict(list)
    if occurrence_window:
        aic = next(i for i, line in enumerate(lines, 1) if line.strip().startswith("if ASC_IS_AIC"))
        tagged[aic + 1].extend(("    int mha_p_copy = 0;", "    int mha_v_copy = 0;"))
        signals = [
            operands(line) for line in lines[:pv[0] - 1]
            if line.strip().startswith("asc_sync_wait(PIPE_MTE1, PIPE_M,")
            and len(line) - len(line.lstrip()) == len(lines[pv[0] - 1]) - len(lines[pv[0] - 1].lstrip())
        ]
        if not signals:
            raise ValueError("Could not locate the PV Cube operand wait")
        pv_signal = signals[-1]
    for name, opcode, dst, tag in (
        ("P", "asc_copy_l12l0a(", p_operand, 31),
        ("V", "asc_copy_l12l0b(", v_operand, 32),
    ):
        copies = [
            i for i, line in enumerate(lines, 1)
            if line.strip().startswith(opcode) and operands(line)[0] == dst
        ]
        if len(copies) != 1:
            raise ValueError(f"Expected one L1-to-L0 copy writing PV operand {name}")
        copy = copies[0]
        if occurrence_window and name == "V":
            notify = lines[copy].strip()
            if not notify.startswith("asc_sync_notify(") or operands(notify) != [
                "PIPE_MTE1", "PIPE_M", pv_signal[2],
            ]:
                raise ValueError("PV Cube signal does not match the V copy notification")
        wait_end = copy
        if occurrence_window:
            while re.fullmatch(r"int(?:32|64)_t r(?:mod|div)_\d+ = [^;{}]+;", lines[wait_end - 2].strip()):
                wait_end -= 1
        first = wait_end
        for i in range(wait_end - 1, 0, -1):
            line = lines[i - 1].strip()
            if not line.startswith(("asc_sync_wait(", "asc_sync_intra_wait(")):
                break
            args = operands(line)
            if name == "P" and line.startswith("asc_sync_intra_wait(") and args[0] == "PIPE_MTE1":
                if event_slots(args[1]) not in p_ready_slots:
                    break
            elif name == "V" and line.startswith("asc_sync_wait(") and args[:2] == ["PIPE_MTE2", "PIPE_MTE1"]:
                if not occurrence_window and not any(
                    lines[j].strip().startswith("asc_sync_notify(")
                    and operands(lines[j]) == args
                    and lines[j - 1].strip().startswith("asc_copy_gm2l1_")
                    and re.search(r"\bV\s*\[", lines[j - 1])
                    for j in range(1, len(lines))
                ):
                    break
            else:
                break
            first = i
        if first == wait_end:
            raise ValueError(f"Could not identify the MTE1 readiness wait for {name}")
        markers = [(first, tag, 0x400), (wait_end, tag, 0xC00)]
        if occurrence_window:
            start, count = occurrence_window
            counter = f"mha_{name.lower()}_copy"
            condition = f"({start} <= {counter} && {counter} < {start + count})"
            markers.extend(((copy, tag + 2, 0x400), (copy + 1, tag + 2, 0xC00)))
        else:
            condition = logical_loop_window(lines, copy, 12, 8)
        for line, region, bits in markers:
            indent = re.match(r"\s*", lines[line - 1]).group()
            tagged[line].append(f"{indent}if {condition} {{ bisheng::cce::mark_stamp<PIPE_MTE1>({region | bits}); }}")
        if occurrence_window:
            tagged[copy + 1].append(f"{indent}++{counter};")
    result = []
    for index, line in enumerate(lines, 1):
        if index in tagged:
            result.extend(tagged[index])
        result.append(line)
    return "\n".join(result) + "\n"


def logical_loop_window(lines, line, start, count):
    # The pipelined QK/PV guards each cover 32 consecutive schedule ticks.
    # Their different lower bounds shift the same logical KV tile in time.
    indent = len(lines[line - 1]) - len(lines[line - 1].lstrip())
    guards = []
    for text in reversed(lines[:line - 1]):
        header = text.strip()
        width = len(text) - len(text.lstrip())
        if not header or width >= indent:
            continue
        indent = width
        loop = re.fullmatch(
            r"for\s*\(\s*\w+\s+(\w+)\s*=\s*(\d+)\s*;\s*\1\s*<\s*(\d+)\s*;"
            r"\s*(?:\+\+\1|\1\+\+)\s*\)\s*\{", header,
        )
        if loop:
            break
        if not header.startswith("if ") or not header.endswith("{"):
            break
        guards.append(header[3:-1])
    else:
        loop = None
    if loop is None:
        raise ValueError("Could not verify a 32-tile schedule guard around MMAD")
    var, origin, end = loop[1], int(loop[2]), int(loop[3])
    for guard in guards:
        if "||" in guard:
            raise ValueError("Unsupported disjunction in MMAD schedule guard")
        for atom in guard.replace("(", "").replace(")", "").split("&&"):
            match = re.fullmatch(r"\s*(\w+)\s*(<=|>=|<|>)\s*(\w+)\s*", atom)
            if not match:
                raise ValueError("Unsupported comparison in MMAD schedule guard")
            left, op, right = match.groups()
            if right == var:
                left, right = right, left
                op = {"<": ">", "<=": ">=", ">": "<", ">=": "<="}[op]
            if left != var or not right.isdecimal():
                raise ValueError("Unsupported operand in MMAD schedule guard")
            bound = int(right)
            if op in (">", ">="):
                origin = max(origin, bound + (op == ">"))
            else:
                end = min(end, bound + (op == "<="))
    if end - origin != KV_TILES:
        raise ValueError("Could not verify a 32-tile schedule guard around MMAD")
    return f"({origin + start} <= {var} && {var} < {origin + start + count})"


def instrument(source, window_start, window_tiles, occurrence_window=False, split_pv_head=False, independent_low_reuse=False):
    lines = source.splitlines()
    mma, sites, waits = inspect_source(lines, set(), set())
    if split_pv_head:
        from compare_mha_split_pv_head import audit_source
        sites = audit_source(source, independent_low_reuse)
    elif len(mma) != 2 or set(sites.values()) != {"QK", "PV"}:
        raise ValueError("Expected exactly one identifiable QK and PV asc_mmad site")
    before, after = defaultdict(list), defaultdict(list)
    aic_open = next((i for i, line in enumerate(lines, 1) if line.strip().startswith("if ASC_IS_AIC")), None)
    aiv_open = next((i for i, line in enumerate(lines, 1) if line.strip().startswith("if ASC_IS_AIV")), None)
    if aic_open is None or aiv_open is None or not all(aic_open < line < aiv_open for line in sites):
        raise ValueError("Expected both MMAD sites in the generated AIC section")

    def marker(line, tag, condition, stop=False):
        indent = re.match(r"\s*", lines[line - 1]).group()
        value = tag | (0xC00 if stop else 0x400)
        return f"{indent}if {condition} {{ bisheng::cce::mark_stamp<PIPE_M>({value}); }}"

    if occurrence_window:
        after[aic_open].extend(("    int mha_qk_visit = 0;", "    int mha_pv_visit = 0;"))
        if split_pv_head:
            after[aic_open].append("    int mha_pv_high_visit = 0;")
    for line, phase in sites.items():
        first_wait = line
        wait_end = line
        if occurrence_window:
            # Dynamic lowering emits pure quotient/remainder temporaries between
            # the Cube waits and MMAD. Stay in the same block and bracket only waits.
            while first_wait > aic_open + 1 and re.fullmatch(
                r"int(?:32|64)_t r(?:mod|div)_\d+ = [^;{}]+;",
                lines[first_wait - 2].strip(),
            ):
                first_wait -= 1
            wait_end = first_wait
            while first_wait > aic_open + 1 and CUBE_WAIT.match(lines[first_wait - 2].strip()):
                first_wait -= 1
        else:
            while waits.get(first_wait - 1) == phase:
                first_wait -= 1
        has_wait = aic_open < first_wait < wait_end
        if not has_wait and not occurrence_window:
            raise ValueError(f"No contiguous Cube dependency waits found for {phase}")
        if occurrence_window:
            counter = f"mha_{phase.lower()}_visit"
            condition = f"({window_start} <= {counter} && {counter} < {window_start + window_tiles})"
        else:
            condition = logical_loop_window(lines, line, window_start, window_tiles)
        wait_tag, mma_tag = (11, 12) if phase == "QK" else (21, 22)
        if phase == "PV_high":
            mma_tag = 25
        if has_wait and occurrence_window and phase != "QK":
            waits_by_source = defaultdict(list)
            for index in range(first_wait, wait_end):
                statement = lines[index - 1].strip()
                args = operands(statement)
                if statement.startswith("asc_sync_wait(") and args[:2] == ["PIPE_MTE1", "PIPE_M"]:
                    producer = "P" if independent_low_reuse and args[2] == "static_cast<event_t>(7)" else "PIPE_MTE1"
                    waits_by_source[producer].append(index)
                elif statement.startswith("asc_sync_wait(") and args[:2] == ["PIPE_FIX", "PIPE_M"]:
                    waits_by_source["PIPE_FIX"].append(index)
            regions = {"PIPE_FIX": 26, "PIPE_MTE1": 27} if phase == "PV_high" else {"PIPE_FIX": 23, "PIPE_MTE1": 24}
            if independent_low_reuse and phase == "PV":
                regions["P"] = 28
            for producer, tag in regions.items():
                matches = waits_by_source[producer]
                if len(matches) == 1:
                    wait_line = matches[0]
                    before[wait_line].append(marker(wait_line, tag, condition))
                    after[wait_line].append(marker(wait_line, tag, condition, stop=True))
        elif has_wait:
            before[first_wait].append(marker(first_wait, wait_tag, condition))
            before[wait_end].append(marker(wait_end, wait_tag, condition, stop=True))
        before[line].append(marker(line, mma_tag, condition))
        after[line].append(marker(line, mma_tag, condition, stop=True))
        if occurrence_window:
            after[line].append(f"        ++{counter};")

    injected = []
    for index, line in enumerate(lines, 1):
        injected.extend(before[index])
        injected.append(line)
        injected.extend(after[index])
    return "\n".join(injected) + "\n"


def worker(raw, buffers, window_start, window_tiles, pv_ready=False, long_forward=False, split_pv_head=False, independent_low_reuse=False, p_handoff=False, p_producer=False):
    import tilelang
    from tilelang.ascend.callback import register_ascend_postproc
    from test_mha_fp16 import compile_mha, make_inputs, torch

    # Register only in the separate profiler worker process.
    tilelang.disable_cache()

    def postprocess(source, target):
        if SYMBOL not in source:
            return source
        try:
            if independent_low_reuse:
                from compare_mha_split_pv_head import separate_low_reuse
                source = separate_low_reuse(source)
            if p_producer:
                marked = instrument_p_producer(source, window_start, window_tiles)
            elif p_handoff:
                marked = instrument_p_handoff(source, window_start, window_tiles)
            elif pv_ready and split_pv_head:
                marked = instrument_split_low_ready(source, window_start, window_tiles, independent_low_reuse)
            elif pv_ready:
                marked = instrument_pv_ready(source, (window_start, window_tiles) if long_forward else None)
            else:
                marked = instrument(
                    source, window_start, window_tiles, occurrence_window=long_forward,
                    split_pv_head=split_pv_head, independent_low_reuse=independent_low_reuse,
                )
        except ValueError:
            (raw / "unparsed_kernel.asc").write_text(source, encoding="utf-8")
            raise
        (raw / "marked_kernel.asc").write_text(marked, encoding="utf-8")
        return marked

    register_ascend_postproc(postprocess)
    if long_forward:
        import tilelang.ascend.language as T
        from core import flash_attention_fwd

        if int(torch.npu.get_device_properties(torch.npu.current_device()).cube_core_num) != 28:
            raise RuntimeError("64K profiling requires 28 Cube cores")
        program = flash_attention_fwd(
            T.dynamic("q_len"), T.dynamic("kv_len"), out_dtype="float32",
            return_lse=True, keep_q_in_l0=True, p_buffer_versions=2, balanced_cores=28,
            split_pv_head=split_pv_head,
        ).with_attr("global_symbol", SYMBOL)
        kernel = tilelang.compile(
            program, out_idx=None,
            pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True},
            compile_flags=["-fno-jump-tables"],
        )
    else:
        kernel = compile_mha(
            dynamic=False, symbol=SYMBOL, keep_q_in_l0=True, p_buffer_versions=buffers,
        )
    if not (raw / "marked_kernel.asc").is_file():
        raise RuntimeError("Device source callback did not emit marked Cube code")
    torch.manual_seed(42)
    length = 65536 if long_forward else 4096
    inputs = make_inputs(length, length)
    if long_forward:
        rows = (length // 128 + 28 - 1) * 128
        out = torch.empty((rows, 128), dtype=torch.float32, device=inputs[0].device)
        lse = torch.empty((rows,), dtype=torch.float32, device=inputs[0].device)
        inputs = (*inputs, out, lse)
    torch.npu.synchronize()
    kernel(*inputs)
    torch.npu.synchronize()


def summarize(trace, window_tiles, pv_ready=False, marked_tags=None, long_forward=False, split_pv_head=False, independent_low_reuse=False, p_handoff=False):
    if p_handoff:
        regions = P_HANDOFF_REGIONS
    elif pv_ready and split_pv_head:
        regions = SPLIT_LOW_READY_REGIONS
    elif pv_ready:
        regions = LONG_READY_REGIONS if long_forward else READY_REGIONS
    elif independent_low_reuse:
        regions = INDEPENDENT_PV_REGIONS
    else:
        regions = SPLIT_PV_REGIONS if split_pv_head else LONG_FORWARD_REGIONS if long_forward else REGIONS
    if marked_tags is None:
        marked_tags = set(regions)
    track_pattern = MTE1_TRACK if pv_ready else CUBE_TRACK
    events = trace_events(trace)
    names = {
        (event.get("pid"), event.get("tid")): event.get("args", {}).get("name", "")
        for event in events
        if event.get("ph") == "M" and event.get("name") == "thread_name"
    }
    per_track = defaultdict(lambda: defaultdict(list))
    all_track_counts = Counter()
    for event in events:
        if event.get("ph") != "X":
            continue
        region = re.fullmatch(r"Region(\d+)", str(event.get("name", "")))
        if region is None or int(region[1]) not in regions:
            continue
        track = (event.get("pid"), event.get("tid"))
        if not track_pattern.search(f"{track[1]} {names.get(track, '')}".upper()):
            continue
        tag = int(region[1])
        all_track_counts[tag] += 1
        value = float(event["dur"])
        if math.isfinite(value) and value > 0:
            per_track[track][tag].append(value)

    complete = [
        values for values in per_track.values()
        if all(len(values[tag]) == window_tiles for tag in marked_tags)
    ]
    metrics = defaultdict(dict)
    for tag, (phase, kind) in regions.items():
        totals = [math.fsum(values[tag]) for values in complete] if tag in marked_tags else []
        metrics[phase][kind] = {
            "regions_seen": all_track_counts[tag],
            "median_total_us_per_complete_track": round(median(totals), 6) if totals else None,
            "max_total_us_per_complete_track": round(max(totals), 6) if totals else None,
        }
    if pv_ready:
        return {
            "status": "ok" if complete else "no_complete_mte1_tracks",
            "mte1_tracks_with_regions": len(per_track),
            "complete_mte1_tracks": len(complete),
            "phases": metrics,
        }
    status = "ok" if complete else "no_complete_cube_tracks"
    if complete and marked_tags != set(regions):
        status = "partial_dependency_attribution"
    return {
        "status": status,
        "cube_tracks_with_regions": len(per_track),
        "complete_cube_tracks": len(complete),
        "expected_regions_per_phase_window_per_track": window_tiles,
        "phases": metrics,
    }


def summarize_p_producer(trace, count):
    by_process = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    events = trace_events(trace)
    names = {
        (event.get("pid"), event.get("tid")): str(event.get("args", {}).get("name", ""))
        for event in events
        if event.get("ph") == "M" and event.get("name") == "thread_name"
    }
    for event in events:
        if event.get("ph") != "X" or event.get("name") not in (f"Region{P_SOFTMAX_TAG}", f"Region{P_TRANSFER_TAG}"):
            continue
        tag = int(event["name"][6:])
        begin, duration = float(event["ts"]), float(event["dur"])
        if math.isfinite(begin) and math.isfinite(duration) and duration > 0:
            by_process[event["pid"]][tag][event["tid"]].append((begin, begin + duration))

    def lane_label(pid, tid):
        name = names.get((pid, tid), "").upper()
        label = re.sub(r"\b(?:PIPE_V|PIPE_MTE3|VECTOR|MTE3|VEC)\b", "", name)
        return re.sub(r"[^A-Z0-9]+", "", label)

    totals = defaultdict(list)
    process_totals = defaultdict(list)
    matched = 0
    ambiguous = 0
    for pid, regions in by_process.items():
        softmax_tracks = regions[P_SOFTMAX_TAG]
        transfer_tracks = regions[P_TRANSFER_TAG]
        for tracks, metric in (
            (softmax_tracks, "qk_ready_to_softmax_done"),
            (transfer_tracks, "ub_to_l1_start_to_ready"),
        ):
            totals[metric].extend(
                math.fsum(end - start for start, end in intervals)
                for intervals in tracks.values() if len(intervals) == count
            )

        # A complete process-wide sum is invariant to swapping the two lanes.
        # Require at least one chronological bijection before reporting it.
        if len(softmax_tracks) == len(transfer_tracks) == 2 and all(
            len(intervals) == count for tracks in (softmax_tracks, transfer_tracks) for intervals in tracks.values()
        ):
            vector_lanes = [sorted(intervals) for intervals in softmax_tracks.values()]
            mte3_lanes = [sorted(intervals) for intervals in transfer_tracks.values()]
            for ordered_mte3 in (mte3_lanes, list(reversed(mte3_lanes))):
                pairs = [
                    (softmax_end, copy_start, ready)
                    for vector_lane, mte3_lane in zip(vector_lanes, ordered_mte3)
                    for (_, softmax_end), (copy_start, ready) in zip(vector_lane, mte3_lane)
                ]
                if all(softmax_end <= copy_start for softmax_end, copy_start, _ in pairs):
                    process_totals["softmax_done_to_ub_to_l1_start"].append(
                        math.fsum(copy_start - softmax_end for softmax_end, copy_start, _ in pairs) / 2
                    )
                    process_totals["softmax_done_to_ready"].append(
                        math.fsum(ready - softmax_end for softmax_end, _, ready in pairs) / 2
                    )
                    break

        for tid, softmax_intervals in softmax_tracks.items():
            if len(softmax_intervals) != count:
                continue
            label = lane_label(pid, tid)
            if len(softmax_tracks) == len(transfer_tracks) == 1:
                candidates = list(transfer_tracks.values())
            elif label and sum(lane_label(pid, other) == label for other in softmax_tracks) == 1:
                candidates = [intervals for other, intervals in transfer_tracks.items() if lane_label(pid, other) == label]
            else:
                candidates = []
            if len(candidates) != 1 or len(candidates[0]) != count:
                ambiguous += 1
                continue
            softmax = sorted(softmax_intervals)
            transfer = sorted(candidates[0])
            if any(end > start for (_, end), (start, _) in zip(softmax, transfer)):
                ambiguous += 1
                continue
            matched += 1
            totals["softmax_done_to_ub_to_l1_start"].append(
                math.fsum(start - end for (_, end), (start, _) in zip(softmax, transfer))
            )
            totals["softmax_done_to_ready"].append(
                math.fsum(end - softmax_end for (_, softmax_end), (_, end) in zip(softmax, transfer))
            )
    return {
        "status": "ok" if matched or process_totals else "no_complete_p_producer_pairs",
        "processes_with_regions": len(by_process),
        "complete_producer_pairs": matched,
        "unmatched_complete_softmax_tracks": ambiguous,
        "track_layouts": dict(Counter(
            f"{len(regions[P_SOFTMAX_TAG])} Vector, {len(regions[P_TRANSFER_TAG])} MTE3"
            for regions in by_process.values()
        )),
        "regions_per_track": {
            name: dict(Counter(
                len(intervals) for regions in by_process.values() for intervals in regions[tag].values()
            ))
            for name, tag in (("softmax", P_SOFTMAX_TAG), ("ub_to_l1", P_TRANSFER_TAG))
        },
        "regions_seen": {
            name: sum(len(events) for regions in by_process.values() for events in regions[tag].values())
            for name, tag in (("softmax", P_SOFTMAX_TAG), ("ub_to_l1", P_TRANSFER_TAG))
        },
        "phases": {
            name: {
                "samples": len(values),
                "median_total_us": round(median(values), 6),
                "max_total_us": round(max(values), 6),
            }
            for name, values in totals.items() if values
        },
        "process_averaged_handoff": {
            name: {
                "samples": len(values),
                "median_total_us_per_subblock": round(median(values), 6),
                "max_total_us_per_subblock": round(max(values), 6),
            }
            for name, values in process_totals.items()
        },
    }


def capture(msprof, raw, buffers, window_start, window_tiles, pv_ready=False, long_forward=False, split_pv_head=False, independent_low_reuse=False, p_handoff=False, p_producer=False):
    raw.mkdir(mode=0o700, parents=True)
    command = [
        msprof, "op", "--aic-metrics=Default,PipeTimeline", f"--kernel-name={SYMBOL}",
        "--launch-count=1", "--replay-mode=kernel", f"--output={raw}",
        sys.executable, str(Path(__file__).resolve()), "--worker", str(raw), "--buffers", str(buffers),
        "--window-start", str(window_start), "--window-tiles", str(window_tiles),
    ]
    if pv_ready:
        command.append("--pv-ready")
    if long_forward:
        command.append("--long-forward")
    if split_pv_head:
        command.append("--split-pv-head")
    if independent_low_reuse:
        command.append("--independent-low-reuse")
    if p_handoff:
        command.append("--p-handoff")
    if p_producer:
        command.append("--p-producer")
    with (raw / "msprof.log").open("wb") as log:
        run = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False)
    if (raw / "unparsed_kernel.asc").is_file():
        return {"status": "unsupported_generated_schedule"}
    log_text = (raw / "msprof.log").read_text(encoding="utf-8", errors="replace").lower()
    if "rtstreamsynchronize execution failed" in log_text and "aicore exception" in log_text:
        return {"status": "device_execution_failed", "reason": "aicore_exception"}
    child_failure = re.search(r"child process exited with return value ([1-9]\d*)", log_text)
    if child_failure:
        return {"status": "msprof_or_worker_failed", "exit_code": int(child_failure[1])}
    if run.returncode:
        return {"status": "msprof_or_worker_failed", "exit_code": run.returncode}
    traces = list(raw.rglob("trace.json")) + list(raw.rglob("trace.json.gz"))
    if len(traces) != 1:
        return {"status": "missing_or_ambiguous_trace"}
    try:
        if p_producer:
            return summarize_p_producer(traces[0], window_tiles)
        marked_tags = None
        if long_forward and not pv_ready:
            source = (raw / "marked_kernel.asc").read_text(encoding="utf-8")
            regions = INDEPENDENT_PV_REGIONS if independent_low_reuse else SPLIT_PV_REGIONS if split_pv_head else LONG_FORWARD_REGIONS
            marked_tags = {tag for tag in regions if f"mark_stamp<PIPE_M>({tag | 0x400});" in source}
            required = {12, 22, 25} if split_pv_head else {12, 22}
            if not required <= marked_tags:
                return {"status": "missing_mmad_markers"}
        return summarize(traces[0], window_tiles, pv_ready, marked_tags, long_forward, split_pv_head, independent_low_reuse, p_handoff)
    except (OSError, TypeError, KeyError, ValueError):
        return {"status": "invalid_trace"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("local-profile-cube-stages"))
    parser.add_argument("--window-start", type=int, default=12, help="first logical KV tile, zero-based")
    parser.add_argument("--window-tiles", type=int, default=8, help="number of logical KV tiles to mark")
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--buffers", type=int, choices=(2, 3), help=argparse.SUPPRESS)
    parser.add_argument("--pv-ready", action="store_true", help="capture P2 PV operand waits on MTE1")
    parser.add_argument("--long-forward", action="store_true", help="capture a bounded QK/PV window on 64K forward")
    parser.add_argument("--split-pv-head", action="store_true", help="profile the split PV candidate")
    parser.add_argument("--independent-low-reuse", action="store_true", help="separate the low V and P reuse events")
    parser.add_argument("--p-handoff", action="store_true", help="measure P reuse, readiness, and copy on MTE1")
    parser.add_argument("--p-producer", action="store_true", help="measure P softmax and UB-to-L1 producer timing")
    parser.add_argument("--summarize-p-producer", type=Path, help="summarize an existing capture directory without running msprof")
    args = parser.parse_args()
    if args.summarize_p_producer:
        original = json.loads((args.summarize_p_producer / "summary.json").read_text(encoding="utf-8"))
        if original.get("measurement") != "forward_p_producer_occurrence_window":
            parser.error("expected a P producer capture directory")
        raw = args.summarize_p_producer / "raw"
        traces = sorted(raw.rglob("trace.json")) + sorted(raw.rglob("trace.json.gz"))
        if len(traces) != 1:
            parser.error(f"expected one trace in the capture directory, found {len(traces)}")
        result = summarize_p_producer(traces[0], original["occurrence_count"])
        print(json.dumps({**original, **result}, indent=2, allow_nan=False))
        return int(result["status"] != "ok")
    if args.p_producer and (not args.independent_low_reuse or args.pv_ready):
        parser.error("--p-producer requires --independent-low-reuse and its own capture")
    if args.p_handoff and not (args.pv_ready and args.independent_low_reuse):
        parser.error("--p-handoff requires --pv-ready and --independent-low-reuse")
    if args.independent_low_reuse and not args.split_pv_head:
        parser.error("--independent-low-reuse requires --split-pv-head")
    if args.split_pv_head and not args.long_forward:
        parser.error("--split-pv-head requires --long-forward")
    if args.window_start < 0 or args.window_tiles < 1 or args.window_start + args.window_tiles > KV_TILES:
        parser.error("the diagnostic window must be within logical KV tiles 0 through 31")
    if args.pv_ready and not args.split_pv_head and (args.window_start, args.window_tiles) != (12, 8):
        parser.error("--pv-ready requires logical tiles 12–19")
    if args.worker:
        if args.buffers is None:
            parser.error("worker requires --buffers")
        worker(
            args.worker, args.buffers, args.window_start, args.window_tiles, args.pv_ready,
            args.long_forward, args.split_pv_head, args.independent_low_reuse, args.p_handoff, args.p_producer,
        )
        return 0

    msprof = shutil.which("msprof")
    if msprof is None:
        parser.error("msprof is missing from PATH")
    output = args.output.resolve()
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    if args.long_forward:
        result = capture(
            msprof, output / "raw" / "forward", 2, args.window_start, args.window_tiles,
            pv_ready=args.pv_ready, long_forward=True, split_pv_head=args.split_pv_head,
            independent_low_reuse=args.independent_low_reuse,
            p_handoff=args.p_handoff,
            p_producer=args.p_producer,
        )
        summary = {
            "case": "dynamic_65536_65536_fp16",
            "measurement": "forward_pv_mte1_occurrence_window" if args.pv_ready else "forward_cube_occurrence_window",
            "first_occurrence": args.window_start,
            "occurrence_count": args.window_tiles,
            **result,
        }
        if args.independent_low_reuse:
            summary["independent_low_reuse"] = True
        if args.p_producer:
            summary["measurement"] = "forward_p_producer_occurrence_window"
        elif args.p_handoff:
            summary["measurement"] = "forward_p_mte1_handoff_occurrence_window"
            summary["pv_cube_signal_producer"] = "P"
        elif args.pv_ready and "phases" in result:
            summary["pv_cube_signal_producer"] = "V_low" if args.split_pv_head else "V"
        (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(result["status"])
        return int(result["status"] != "ok")
    if args.pv_ready:
        result = capture(msprof, output / "raw" / "p2", 2, 12, 8, pv_ready=True)
        summary = {
            "variant": "p2",
            "logical_kv_window": {"first_tile": 12, "tile_count": 8},
            "measurement": "instrumented_mte1_wait_regions",
            **result,
        }
        (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(result["status"])
        return int(result["status"] != "ok")
    summary = {
        "case": "static_4096_4096_fp16",
        "measurement": "instrumented_cube_regions",
        "logical_kv_window": {"first_tile": args.window_start, "tile_count": args.window_tiles},
        "variants": {},
    }
    for buffers in (2, 3):
        variant = f"p{buffers}"
        result = capture(msprof, output / "raw" / variant, buffers, args.window_start, args.window_tiles)
        summary["variants"][variant] = result
        print(f"{variant}: {result['status']}", flush=True)
    p2, p3 = (summary["variants"][variant] for variant in ("p2", "p3"))
    if p2["status"] == p3["status"] == "ok":
        summary["p3_minus_p2_median_us_per_complete_track"] = {
            phase: {
                kind: round(
                    p3["phases"][phase][kind]["median_total_us_per_complete_track"]
                    - p2["phases"][phase][kind]["median_total_us_per_complete_track"], 6,
                )
                for kind in ("dependency_wait", "mmad")
            }
            for phase in ("QK", "PV")
        }
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return int(p2["status"] != "ok" or p3["status"] != "ok")


if __name__ == "__main__":
    raise SystemExit(main())
