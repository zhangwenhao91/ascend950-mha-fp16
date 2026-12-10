"""Capture and summarize static 4096x4096 MHA instruction overlap."""

import argparse
from collections import Counter
import gzip
import json
import math
from pathlib import Path
import re
import shutil
from statistics import median
import subprocess
import sys


SYMBOL = "mha_static_overlap"
PIPES = ("MTE2", "CUBE", "VECTOR")
SYNC = re.compile(r"WAIT|BARRIER|^SET_|^SYNC|NOP|DFX_REGION")
FRAME = re.compile(r"^(.+?):(\d+)(?::\d+)?$")


def union(intervals):
    merged = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return merged


def duration(intervals):
    return math.fsum(end - start for start, end in intervals)


def intersection_duration(left, right):
    i = j = 0
    total = 0.0
    while i < len(left) and j < len(right):
        a, b = left[i]
        c, d = right[j]
        total += max(0.0, min(b, d) - max(a, c))
        if b <= d:
            i += 1
        else:
            j += 1
    return total


def overlap(transfer, cube, vector):
    moves = union(transfer)
    active = duration(moves)
    covered = intersection_duration(moves, union(cube + vector))
    return {
        "transfer_active_us": round(active, 6),
        "overlap_cube_us": round(intersection_duration(moves, cube), 6),
        "overlap_vector_us": round(intersection_duration(moves, vector), 6),
        "overlap_either_compute_us": round(covered, 6),
        "uncovered_transfer_us": round(max(0.0, active - covered), 6),
    }


def source_lines(spec):
    result = set()
    for value in spec.split(",") if spec else ():
        start, sep, end = value.partition("-")
        lo, hi = int(start), int(end) if sep else int(start)
        if not 1 <= lo <= hi <= 1_000_000:
            raise ValueError("Use positive source line numbers or ascending ranges")
        result.update(range(lo, hi + 1))
    return result


def debug_frames(event):
    code = event.get("args", {}).get("code") or ""
    for line in str(code).splitlines():
        match = FRAME.fullmatch(line.strip())
        if match:
            yield re.split(r"[/\\]", match[1])[-1], int(match[2])


def trace_events(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        data = json.load(stream)
    events = data.get("traceEvents") if isinstance(data, dict) else data
    if not isinstance(events, list):
        raise ValueError("No Chrome trace event array")
    return events


def analyze(trace, raw, k_lines, v_lines):
    events = trace_events(trace)
    track_names = {
        (event.get("pid"), event.get("tid")): str(event.get("args", {}).get("name", "")).upper()
        for event in events
        if event.get("ph") == "M" and event.get("name") == "thread_name"
    }
    groups = {pipe: [] for pipe in PIPES}
    groups.update({name: [] for name in ("K", "V", "unattributed")})
    per_pid = {}
    track_counts = Counter()
    wait_intervals = {}
    locations = Counter()
    asc_sources = {}
    for path in raw.glob("*.asc"):
        asc_sources[path.name] = path.read_text(encoding="utf-8", errors="replace").splitlines()
    core = Path(__file__).with_name("core.py").read_text(encoding="utf-8").splitlines()
    python_copy_lines = {
        index: "K" if line.strip().startswith("T.copy(K") else "V"
        for index, line in enumerate(core, 1)
        if line.strip().startswith(("T.copy(K[kv * BC", "T.copy(V[kv * BC"))
    }
    for event in events:
        if event.get("ph") != "X":
            continue
        track = (event.get("pid"), event.get("tid"))
        label = f"{track[1]} {track_names.get(track, '')}".upper()
        matches = [pipe for pipe in PIPES if re.search(rf"(?<![A-Z0-9]){pipe}(?![A-Z0-9])", label)]
        if len(matches) != 1:
            continue
        pipe = matches[0]
        track_counts[(pipe, track)] += 1
        name = str(event.get("name", "")).upper()
        if "WAIT" in name:
            start, length = float(event["ts"]), float(event["dur"])
            end = start + length
            if math.isfinite(start) and math.isfinite(end) and end > start:
                wait_intervals.setdefault((pipe, track), []).append((start, end))
        if SYNC.search(name):
            continue
        if pipe == "CUBE" and not name.startswith(("MMAD", "MMA", "MAD")):
            continue
        if pipe == "VECTOR" and not name.startswith("V"):
            continue
        start, length = float(event["ts"]), float(event["dur"])
        end = start + length
        if not (math.isfinite(start) and math.isfinite(end) and end > start):
            continue
        interval = (start, end)
        groups[pipe].append(interval)
        if pipe in ("MTE2", "CUBE"):
            per_pid.setdefault(track[0], {"MTE2": [], "CUBE": []})[pipe].append(interval)
        if pipe != "MTE2":
            continue
        frames = list(debug_frames(event))
        locations[(name, tuple(frames))] += 1
        operands = set()
        for filename, line in frames:
            if filename == "core.py" and line in python_copy_lines:
                operands.add(python_copy_lines[line])
            if filename in ("tl_kernel.asc", "kernel.asc"):
                if line in k_lines:
                    operands.add("K")
                if line in v_lines:
                    operands.add("V")
        operand = operands.pop() if len(operands) == 1 else "unattributed"
        groups[operand].append(interval)

    # Source names, line numbers and opcode details are written only under raw/.
    local_rows = []
    for (opcode, frames), count in locations.most_common():
        local_rows.append({
            "count": count,
            "opcode": opcode,
            "frames": [
                {
                    "file": name, "line": line,
                    "source": asc_sources[name][line - 1] if name in asc_sources and 0 < line <= len(asc_sources[name]) else None,
                }
                for name, line in frames
            ],
        })
    (raw / "mte2_source_locations.json").write_text(json.dumps(local_rows, indent=2) + "\n", encoding="utf-8")

    log = (raw / "msprof.log").read_text(encoding="utf-8", errors="replace")
    incomplete = bool(re.search(r"instrtimeline.*(?:incomplete|truncat)|(?:exceed|reach).*1024", log, re.I))
    incomplete |= any(count >= 1024 for count in track_counts.values())
    summary = {
        "case": "static_4096_4096_fp16_3stage",
        "scope": "sampled_tracks_global_time_union",
        "possible_truncation": incomplete,
        "instruction_counts": {name: len(items) for name, items in groups.items()},
        "tracks_seen": {
            pipe: sum(track_pipe == pipe for track_pipe, _ in track_counts)
            for pipe in PIPES
        },
    }
    wait_stats = {}
    for pipe in PIPES:
        samples = [
            duration(union(intervals))
            for (wait_pipe, _), intervals in wait_intervals.items()
            if wait_pipe == pipe
        ]
        wait_stats[pipe] = {
            "tracks_with_wait_events": len(samples),
            "median_us": round(median(samples), 6) if samples else None,
            "max_us": round(max(samples), 6) if samples else None,
        }
    summary["observed_wait_instruction_intervals"] = wait_stats
    if not all(groups[pipe] for pipe in PIPES):
        return {**summary, "status": "missing_pipeline_events"}
    cube, vector = union(groups["CUBE"]), union(groups["VECTOR"])
    summary["all_mte2_observed"] = overlap(groups["MTE2"], cube, vector)
    # A shared trace process identifies a narrower observation than the global
    # union. Do not infer Vector pairing or export process identifiers.
    same_process = [
        overlap(pipes["MTE2"], union(pipes["CUBE"]), [])
        for pid, pipes in per_pid.items()
        if pid is not None and pipes["MTE2"] and pipes["CUBE"]
    ]
    if same_process:
        uncovered = [item["uncovered_transfer_us"] for item in same_process]
        summary["mte2_outside_cube_per_trace_process_us"] = {
            "count": len(uncovered), "median": median(uncovered), "max": max(uncovered),
        }
    if groups["K"] and groups["V"]:
        summary["source_attributed_kv_observed"] = overlap(groups["K"] + groups["V"], cube, vector)
        summary["status"] = "partial_trace" if incomplete else "kv_observed"
    else:
        summary["status"] = "kv_source_mapping_required"
    return summary


def worker(raw, resident_q, p_buffers):
    from test_mha_fp16 import compile_mha, make_inputs, torch

    kernel = compile_mha(
        dynamic=False, symbol=SYMBOL, compile_flags=["-g"],
        keep_q_in_l0=resident_q or p_buffers is not None, p_buffer_versions=p_buffers,
    )
    (raw / "tl_kernel.asc").write_text(kernel.get_kernel_source(), encoding="utf-8")
    torch.manual_seed(42)
    inputs = make_inputs(4096, 4096)
    torch.npu.synchronize()
    kernel(*inputs)
    torch.npu.synchronize()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("local-profile-overlap"))
    parser.add_argument("--analyze-only", action="store_true", help="reuse the local raw capture")
    parser.add_argument("--resident-q", action="store_true", help="profile the current resident-Q implementation")
    parser.add_argument("--p-buffers", type=int, choices=(2, 3), help="profile resident Q with this many probability buffers")
    parser.add_argument("--k-lines", default="", help="reviewed generated source lines for K, e.g. 100,104-106")
    parser.add_argument("--v-lines", default="", help="reviewed generated source lines for V")
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(args.worker, args.resident_q, args.p_buffers)
        return 0
    try:
        k_lines, v_lines = source_lines(args.k_lines), source_lines(args.v_lines)
    except ValueError as error:
        parser.error(str(error))
    if k_lines & v_lines:
        parser.error("K and V source line selections must be disjoint")

    output = args.output.resolve()
    raw = output / "raw"
    if not args.analyze_only:
        msprof = shutil.which("msprof")
        if not msprof:
            parser.error("msprof is missing from PATH")
        output.mkdir(mode=0o700, parents=True, exist_ok=False)
        raw.mkdir(mode=0o700)
        variant = "resident_q" if args.resident_q else "original"
        if args.p_buffers is not None:
            variant = f"resident_q_p{args.p_buffers}"
        (raw / "variant.txt").write_text(variant, encoding="utf-8")
        command = [
            msprof, "op", "--aic-metrics=InstrTimeline", "--instr-timeline-pipe=mte2|cube|vector",
            f"--kernel-name={SYMBOL}", "--launch-count=1", "--replay-mode=kernel",
            f"--output={raw}", sys.executable, str(Path(__file__).resolve()), "--worker", str(raw),
        ]
        if args.resident_q:
            command.append("--resident-q")
        if args.p_buffers is not None:
            command.extend(("--p-buffers", str(args.p_buffers)))
        with (raw / "msprof.log").open("wb") as log:
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False)
        if result.returncode:
            print("msprof failed. See raw/msprof.log locally.", file=sys.stderr)
            return 1

    traces = sorted(set(raw.rglob("trace.json")) | set(raw.rglob("trace.json.gz")))
    if len(traces) != 1:
        parser.error("expected one trace.json(.gz) under the local raw directory")
    summary = analyze(traces[0], raw, k_lines, v_lines)
    variant_file = raw / "variant.txt"
    if variant_file.is_file():
        variant = variant_file.read_text(encoding="utf-8").strip()
        if variant in ("resident_q", "original", "resident_q_p2", "resident_q_p3"):
            summary["variant"] = variant
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"{summary['status']}: summary.json written in the output directory")
    return int(summary["status"] != "kv_observed")


if __name__ == "__main__":
    raise SystemExit(main())
