"""Compare source-attributed Cube waits from two existing msprof captures."""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import re
from statistics import median

from diagnose_static_overlap import debug_frames, duration, source_lines, trace_events, union


VARIANTS = ("resident_q_p2", "resident_q_p3")
PHASES = ("QK", "PV", "unattributed")
CUBE_TRACK = re.compile(r"(?<![A-Z0-9])CUBE(?![A-Z0-9])")
CUBE_WAIT = re.compile(
    r"asc_sync_(?:wait\s*\(\s*[^,]+,\s*PIPE_M\s*,|(?:intra|inter)_wait\s*\(\s*PIPE_M\s*,)"
)


def operands(line):
    """Split one generated call at its outer argument commas."""
    words = line.strip().split("(", 1)[1].removesuffix(";").removesuffix(")")
    args = []
    depth = offset = 0
    for index, char in enumerate(words):
        if char in "([":
            depth += 1
        elif char in ")]":
            depth -= 1
        elif char == "," and depth == 0:
            args.append("".join(words[offset:index].split()))
            offset = index + 1
    args.append("".join(words[offset:].split()))
    return args


def inspect_source(lines, qk_override, pv_override):
    q_l1 = {
        operands(line)[0]
        for line in lines
        if line.strip().startswith("asc_copy_gm2l1_") and re.search(r"\bQ\s*\[", line)
    }
    q_l0a = {
        operands(line)[0]
        for line in lines
        if line.strip().startswith("asc_copy_l12l0a(") and operands(line)[1] in q_l1
    }
    mma = {
        index: operands(line)[1]
        for index, line in enumerate(lines, 1)
        if line.strip().startswith("asc_mmad(")
    }
    sites = {}
    if qk_override or pv_override:
        if not qk_override or not pv_override or qk_override & pv_override or (qk_override | pv_override) != set(mma):
            raise ValueError("QK and PV overrides must classify every asc_mmad site exactly once")
        sites = {line: "QK" if line in qk_override else "PV" for line in mma}
    elif len(mma) == 2 and len(q_l0a) == 1:
        qk_sites = [line for line, a in mma.items() if a in q_l0a]
        if len(qk_sites) == 1:
            sites = {line: "QK" if line in qk_sites else "PV" for line in mma}

    # The generated Cube waits directly above an MMAD call are its preconditions.
    # Stop at the first other statement so waits in preceding blocks stay unassigned.
    waits = {}
    for line, phase in sites.items():
        for index in range(line - 1, 0, -1):
            if not CUBE_WAIT.match(lines[index - 1].strip()):
                break
            waits[index] = phase
    return mma, sites, waits


def normalize_pc(value):
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = int(value, 16 if value.lower().startswith("0x") else 10) if isinstance(value, str) else int(value)
    except (ValueError, TypeError, OverflowError):
        return None
    return hex(number) if number >= 0 else None


def summarize_capture(directory, variant, pc_map_path, qk_lines, pv_lines):
    raw = directory / "raw"
    if (raw / "variant.txt").read_text(encoding="utf-8").strip() != variant:
        raise ValueError(f"Expected a {variant} capture")
    source = raw / "tl_kernel.asc"
    lines = source.read_text(encoding="utf-8").splitlines()
    mma, sites, waits = inspect_source(lines, qk_lines, pv_lines)
    traces = list(raw.rglob("trace.json")) + list(raw.rglob("trace.json.gz"))
    if len(traces) != 1:
        raise ValueError("Expected exactly one trace.json or trace.json.gz per capture")
    pc_map = {}
    if pc_map_path:
        supplied = json.loads(pc_map_path.read_text(encoding="utf-8"))
        if not isinstance(supplied, dict):
            raise ValueError("A PC map must be a JSON object")
        for key, line in supplied.items():
            pc = normalize_pc(key)
            if pc is None or type(line) is not int or not 1 <= line <= len(lines):
                raise ValueError("Each PC-map entry must have a valid address and source line")
            if pc in pc_map and pc_map[pc] != line:
                raise ValueError("A PC maps to multiple source lines")
            pc_map[pc] = line

    events = trace_events(traces[0])
    names = {
        (event.get("pid"), event.get("tid")): event.get("args", {}).get("name", "")
        for event in events
        if event.get("ph") == "M" and event.get("name") == "thread_name"
    }
    tracks = set()
    track_events = Counter()
    intervals = defaultdict(list)
    inventory = Counter()
    methods = Counter()
    for event in events:
        track = (event.get("pid"), event.get("tid"))
        if event.get("ph") != "X" or not CUBE_TRACK.search(f"{track[1]} {names.get(track, '')}".upper()):
            continue
        tracks.add(track)
        track_events[track] += 1
        opcode = str(event.get("name", "")).upper()
        if "WAIT" not in opcode:
            continue
        start, length = float(event["ts"]), float(event["dur"])
        if length <= 0 or not math.isfinite(start) or not math.isfinite(start + length):
            continue
        pc = normalize_pc(event.get("args", {}).get("pc_addr"))
        frames = {line for name, line in debug_frames(event) if name == source.name}
        by_frame = {waits[line] for line in frames if line in waits}
        by_pc = waits.get(pc_map.get(pc))
        evidence = by_frame | ({by_pc} if by_pc else set())
        phase = next(iter(evidence)) if len(evidence) == 1 else "unattributed"
        method = "source_frame" if by_frame else "reviewed_pc_map"
        methods[method if phase != "unattributed" else phase] += 1
        intervals[track, phase].append((start, start + length))
        inventory[(opcode, pc, tuple(sorted(frames)))] += 1

    local_index = {
        "mmad_sites": [{"line": line, "phase": sites.get(line), "source": lines[line - 1]} for line in mma],
        "wait_sites": [{"line": line, "phase": phase, "source": lines[line - 1]} for line, phase in sorted(waits.items())],
        "trace_waits": [
            {"opcode": opcode, "pc": pc, "source_lines": frames, "count": count}
            for (opcode, pc, frames), count in inventory.most_common()
        ],
    }
    (raw / "cube_wait_mapping.json").write_text(json.dumps(local_index, indent=2) + "\n", encoding="utf-8")
    results = {}
    for phase in PHASES:
        samples = [intervals.get((track, phase), []) for track in tracks]
        observed = [duration(union(sample)) for sample in samples if sample]
        results[phase] = {
            "event_count": sum(map(len, samples)),
            "tracks_with_events": len(observed),
            "median_observed_us": round(median(observed), 6) if observed else None,
            "max_observed_us": round(max(observed), 6) if observed else None,
        }
    log = (raw / "msprof.log").read_text(encoding="utf-8", errors="replace")
    incomplete = any(count >= 1024 for count in track_events.values()) or bool(
        re.search(r"instrtimeline.*(?:incomplete|truncat)|(?:exceed|reach).*1024", log, re.I)
    )
    if not inventory:
        status = "no_sampled_cube_waits"
    elif not methods["source_frame"] and not methods["reviewed_pc_map"]:
        status = "source_or_pc_mapping_required"
    else:
        status = "attributed_waits_available"
    return {
        "variant": variant,
        "status": status,
        "source_mmad_sites": {phase: sum(value == phase for value in sites.values()) for phase in PHASES[:2]},
        "possible_truncation": incomplete,
        "cube_tracks": len(tracks),
        "attribution_counts": {key: methods[key] for key in ("source_frame", "reviewed_pc_map", "unattributed")},
        "wait_intervals_by_phase": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("p2", "p3"):
        parser.add_argument(f"--{name}", type=Path, default=Path(f"local-profile-{name}"))
        parser.add_argument(f"--{name}-pc-map", type=Path, help="local reviewed JSON map of trace PC to generated line")
        for phase in ("qk", "pv"):
            parser.add_argument(f"--{name}-{phase}-lines", default="", help="reviewed asc_mmad source lines")
    parser.add_argument("--output", type=Path, default=Path("local-profile-cube-waits/summary.json"))
    args = parser.parse_args()
    try:
        results = [
            summarize_capture(
                getattr(args, name), variant, getattr(args, f"{name}_pc_map"),
                source_lines(getattr(args, f"{name}_qk_lines")), source_lines(getattr(args, f"{name}_pv_lines")),
            )
            for name, variant in zip(("p2", "p3"), VARIANTS)
        ]
    except (OSError, ValueError) as error:
        parser.error(str(error))
    args.output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as stream:
        json.dump({"case": "static_4096_4096", "captures": results}, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print("summary.json written. Local source and PC inventories are under each raw directory.")


if __name__ == "__main__":
    main()
