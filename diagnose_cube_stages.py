"""Measure tagged Cube dependency-wait and MMAD windows for P2 and P3."""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import re
import shutil
from statistics import median
import subprocess
import sys

from analyze_cube_waits import CUBE_TRACK, inspect_source
from diagnose_static_overlap import trace_events


SYMBOL = "mha_cube_stages"
REGIONS = {
    11: ("QK", "dependency_wait"),
    12: ("QK", "mmad"),
    21: ("PV", "dependency_wait"),
    22: ("PV", "mmad"),
}
KV_TILES = 32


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


def instrument(source, window_start, window_tiles):
    lines = source.splitlines()
    mma, sites, waits = inspect_source(lines, set(), set())
    if len(mma) != 2 or set(sites.values()) != {"QK", "PV"}:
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

    for line, phase in sites.items():
        first_wait = line
        while waits.get(first_wait - 1) == phase:
            first_wait -= 1
        if first_wait == line or first_wait <= aic_open:
            raise ValueError(f"No contiguous Cube dependency waits found for {phase}")
        condition = logical_loop_window(lines, line, window_start, window_tiles)
        wait_tag, mma_tag = (11, 12) if phase == "QK" else (21, 22)
        before[first_wait].append(marker(first_wait, wait_tag, condition))
        before[line].extend((marker(line, wait_tag, condition, stop=True), marker(line, mma_tag, condition)))
        after[line].append(marker(line, mma_tag, condition, stop=True))

    injected = []
    for index, line in enumerate(lines, 1):
        injected.extend(before[index])
        injected.append(line)
        injected.extend(after[index])
    return "\n".join(injected) + "\n"


def worker(raw, buffers, window_start, window_tiles):
    import tilelang
    from tilelang.ascend.callback import register_ascend_postproc
    from test_mha_fp16 import compile_mha, make_inputs, torch

    # Register only in the separate profiler worker process.
    tilelang.disable_cache()

    def postprocess(source, target):
        if SYMBOL not in source:
            return source
        try:
            marked = instrument(source, window_start, window_tiles)
        except ValueError:
            (raw / "unparsed_kernel.asc").write_text(source, encoding="utf-8")
            raise
        (raw / "marked_kernel.asc").write_text(marked, encoding="utf-8")
        return marked

    register_ascend_postproc(postprocess)
    kernel = compile_mha(
        dynamic=False, symbol=SYMBOL, keep_q_in_l0=True, p_buffer_versions=buffers,
    )
    if not (raw / "marked_kernel.asc").is_file():
        raise RuntimeError("Device source callback did not emit marked Cube code")
    torch.manual_seed(42)
    inputs = make_inputs(4096, 4096)
    torch.npu.synchronize()
    kernel(*inputs)
    torch.npu.synchronize()


def summarize(trace, window_tiles):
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
        if region is None or int(region[1]) not in REGIONS:
            continue
        track = (event.get("pid"), event.get("tid"))
        if not CUBE_TRACK.search(f"{track[1]} {names.get(track, '')}".upper()):
            continue
        tag = int(region[1])
        all_track_counts[tag] += 1
        value = float(event["dur"])
        if math.isfinite(value) and value > 0:
            per_track[track][tag].append(value)

    complete = [
        values for values in per_track.values()
        if all(len(values[tag]) == window_tiles for tag in REGIONS)
    ]
    metrics = {"QK": {}, "PV": {}}
    for tag, (phase, kind) in REGIONS.items():
        totals = [math.fsum(values[tag]) for values in complete]
        metrics[phase][kind] = {
            "regions_seen": all_track_counts[tag],
            "median_total_us_per_complete_track": round(median(totals), 6) if totals else None,
            "max_total_us_per_complete_track": round(max(totals), 6) if totals else None,
        }
    return {
        "status": "ok" if complete else "no_complete_cube_tracks",
        "cube_tracks_with_regions": len(per_track),
        "complete_cube_tracks": len(complete),
        "expected_regions_per_phase_window_per_track": window_tiles,
        "phases": metrics,
    }


def capture(msprof, raw, buffers, window_start, window_tiles):
    raw.mkdir(mode=0o700, parents=True)
    command = [
        msprof, "op", "--aic-metrics=Default,PipeTimeline", f"--kernel-name={SYMBOL}",
        "--launch-count=1", "--replay-mode=kernel", f"--output={raw}",
        sys.executable, str(Path(__file__).resolve()), "--worker", str(raw), "--buffers", str(buffers),
        "--window-start", str(window_start), "--window-tiles", str(window_tiles),
    ]
    with (raw / "msprof.log").open("wb") as log:
        run = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False)
    if (raw / "unparsed_kernel.asc").is_file():
        return {"status": "unsupported_generated_schedule"}
    if run.returncode:
        return {"status": "msprof_or_worker_failed", "exit_code": run.returncode}
    traces = list(raw.rglob("trace.json")) + list(raw.rglob("trace.json.gz"))
    if len(traces) != 1:
        return {"status": "missing_or_ambiguous_trace"}
    try:
        return summarize(traces[0], window_tiles)
    except (OSError, TypeError, KeyError, ValueError):
        return {"status": "invalid_trace"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("local-profile-cube-stages"))
    parser.add_argument("--window-start", type=int, default=12, help="first logical KV tile, zero-based")
    parser.add_argument("--window-tiles", type=int, default=8, help="number of logical KV tiles to mark")
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--buffers", type=int, choices=(2, 3), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.window_start < 0 or args.window_tiles < 1 or args.window_start + args.window_tiles > KV_TILES:
        parser.error("the diagnostic window must be within logical KV tiles 0 through 31")
    if args.worker:
        if args.buffers is None:
            parser.error("worker requires --buffers")
        worker(args.worker, args.buffers, args.window_start, args.window_tiles)
        return 0

    msprof = shutil.which("msprof")
    if msprof is None:
        parser.error("msprof is missing from PATH")
    output = args.output.resolve()
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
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
