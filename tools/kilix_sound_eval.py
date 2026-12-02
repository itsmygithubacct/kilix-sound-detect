"""Timestamped sound evaluation with explicit annotation coverage and groups."""
import argparse
import copy
import hashlib
import heapq
import importlib.metadata
import json
import math
import os
import tempfile
from pathlib import Path
import runpy
import subprocess
import sys

from kilix_sound_common import CLASSES, threshold
from kilix_sound_runtime import digest, model_identity, require_content_authority

SCHEMA = "kilix.sound-evaluation/1"
CONTROLS = ("deployed", "overlap", "linear", "mean-group")
IDENTITY_FIELDS = ("model", "packages", "classifier_sha256", "evaluator_sha256", "ffmpeg", "threads")


def scorer_identity(scores):
    return copy.deepcopy({name: scores[name] for name in IDENTITY_FIELDS})


def json_snapshot(path):
    def unique(pairs):
        out = {}
        for key, value in pairs:
            if key in out:
                raise ValueError("duplicate JSON key")
            out[key] = value
        return out
    raw = Path(path).read_bytes()
    value = json.loads(raw.decode("utf-8"), object_pairs_hook=unique,
                       parse_constant=lambda token: (_ for _ in ()).throw(ValueError(token)))
    return value, hashlib.sha256(raw).hexdigest()


def write_json(path, value):
    # A frozen result cannot be silently replaced by another look at confirmation.
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def interval(value, duration):
    if (len(value) != 2 or any(not isinstance(x, (float, int)) or not math.isfinite(x) for x in value)
            or not 0 <= value[0] < value[1] <= duration):
        raise ValueError("invalid time interval")
    return list(value)


def covered(start, end, coverage):
    return any(lo <= start and end <= hi for lo, hi in coverage)


def manifest(path):
    return manifest_snapshot(path)[0]


def manifest_snapshot(path):
    data, identity = json_snapshot(path)
    if data["schema"] != SCHEMA or data["classes"] != CLASSES:
        raise ValueError("unsupported manifest schema or ontology")
    if not data.get("annotation_protocol") or not data.get("domain"):
        raise ValueError("annotation protocol and domain must be explicit")
    ids, groups, audio_splits = set(), {}, {}
    for row in data["recordings"]:
        if row["id"] in ids or not row["id"] or not row["group"]:
            raise ValueError("duplicate or empty recording identity")
        ids.add(row["id"])
        split = row["split"]
        if split not in ("development", "confirmation") or groups.setdefault(row["group"], split) != split:
            raise ValueError("recording group leaks across splits")
        duration = row["duration_s"]
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError("invalid recording duration")
        if len(row["sha256"]) != 64 or any(c not in "0123456789abcdef" for c in row["sha256"]):
            raise ValueError("invalid audio identity")
        if audio_splits.setdefault(row["sha256"], split) != split:
            raise ValueError("identical audio occurs across splits")
        audio = Path(row["audio"])
        if audio.is_absolute() or ".." in audio.parts:
            raise ValueError("audio paths must be relative to the manifest")
        if set(row.get("coverage", {})) - set(CLASSES) or set(row.get("weak_positive", [])) - set(CLASSES):
            raise ValueError("unknown annotation class")
        for name, spans in row.get("coverage", {}).items():
            previous = -1
            for span in spans:
                start, end = interval(span, duration)
                if start < previous:
                    raise ValueError("coverage must be sorted and disjoint")
                previous = end
        previous = dict.fromkeys(CLASSES, -1)
        for event in sorted(row.get("events", []), key=lambda item: item["start"]):
            name = event["class"]
            if name not in CLASSES or not event.get("annotation_source"):
                raise ValueError("independent annotation source required")
            start, end = interval([event["start"], event["end"]], duration)
            if start < previous[name] or not covered(start, end, row.get("coverage", {}).get(name, [])):
                raise ValueError("events must be disjoint within a class and wholly reviewed")
            previous[name] = end
    plan = data["calibration"]
    for key in ("far_per_hour_max", "minimum_positive_events", "minimum_background_hours", "episode_gap_s"):
        if not math.isfinite(plan[key]) or plan[key] < 0:
            raise ValueError("invalid calibration constraint")
    if plan["minimum_positive_events"] < 1 or plan["minimum_background_hours"] <= 0:
        raise ValueError("calibration needs positive events and background exposure")
    if not plan["candidates"]:
        raise ValueError("calibration candidate grid is empty")
    for value in plan["candidates"]:
        threshold(value)
    return data, identity


def score(path, model, split, control, output_path=None):
    if output_path is None:
        with tempfile.TemporaryFile(mode="w+", encoding="utf-8") as stream:
            score_to(stream, path, model, split, control)
            stream.seek(0)
            return json.load(stream)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8",
                                     dir=Path(output_path).parent) as stream:
        score_to(stream, path, model, split, control)
        stream.flush()
        os.link(stream.name, output_path)


def score_to(stream, path, model, split, control):
    data, manifest_sha = manifest_snapshot(path)
    identity = model_identity(model)
    require_content_authority()
    tool = Path(__file__).with_name("kilix-listen-classify")
    classifier = runpy.run_path(str(tool))
    engine = classifier["Model"](str(model))
    # Evaluation binds the verified embedded ontology; optional audition
    # sidecar labels must never silently replace these indices.
    mapping = {i: identity["groups"][name] for i, name in enumerate(CLASSES)}
    if engine.samples != 15600:
        raise ValueError("unexpected model mapping or input")
    metadata = {"schema": "kilix.sound-scores/1", "manifest_sha256": manifest_sha, "split": split,
            "control": control, "model": identity, "threads": 1,
            "classifier_sha256": digest(tool), "evaluator_sha256": digest(__file__),
            "packages": {name: importlib.metadata.version(name) for name in ("numpy", "ai-edge-litert")},
            "ffmpeg": subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[0]}

    stream.write(json.dumps(metadata, allow_nan=False)[:-1] + ', "records": [')
    seen = False
    for row in data["recordings"]:
        if row["split"] != split:
            continue
        audio = Path(path).resolve().parent / row["audio"]
        if digest(audio) != row["sha256"]:
            raise ValueError("audio hash mismatch")
        if seen:
            stream.write(",")
        seen = True
        stream.write('{"id":' + json.dumps(row["id"]) + ',"frames":[')
        hop = 8000 if control == "overlap" else 16000
        resampler = "linear" if control == "linear" else "ffmpeg"
        last_end = total = 0
        for start, window in classifier["audio_windows"](audio, resampler, hop):
            total = start + len(window)
            if len(window) < 16000:
                break
            raw = engine.scores(window)
            if len(raw) != 521 or not all(math.isfinite(float(x)) and 0 <= x <= 1 for x in raw):
                raise ValueError("invalid model scores")
            values = {}
            for class_id, indices in mapping.items():
                values[CLASSES[class_id]] = (sum(float(raw[i]) for i in indices) / len(indices)
                                            if control == "mean-group" else max(float(raw[i]) for i in indices))
            if last_end:
                stream.write(",")
            last_end = start + 16000
            frame = {"start": (start + 400) / 16000, "end": last_end / 16000,
                     "decision_time": last_end / 16000, "scores": values,
                     "audioset": [float(value) for value in raw]}
            stream.write(json.dumps(frame, allow_nan=False))
        if abs(total / 16000 - row["duration_s"]) > 1 / 16000 + 1e-9:
            raise ValueError("declared and decoded durations differ")
        stream.write('],"dropped_tail_s":' + str((total - last_end) / 16000) + '}')
    if not seen:
        raise ValueError("split has no recordings")
    stream.write("]}\n")


def validate_scores(data, scores, manifest_sha):
    if scores["schema"] != "kilix.sound-scores/1" or scores["manifest_sha256"] != manifest_sha:
        raise ValueError("scores belong to a different frozen manifest")
    if scores["control"] not in CONTROLS:
        raise ValueError("unknown scoring control")
    expected = {r["id"]: r for r in data["recordings"] if r["split"] == scores["split"]}
    records = scores["records"]
    if len(records) != len(expected) or {r["id"] for r in records} != set(expected):
        raise ValueError("scores do not cover exactly the chosen split")
    for record in records:
        frames = record["frames"]
        duration = expected[record["id"]]["duration_s"]
        tail = record.get("dropped_tail_s")
        if tail is None or not math.isfinite(tail) or tail < 0:
            raise ValueError("invalid score frame tail")
        decoded = (frames[-1]["end"] if frames else 0) + tail
        if abs(decoded - duration) > 1 / 16000 + 1e-9:
            raise ValueError("incomplete score frame coverage")
        hop = 8000 if scores["control"] == "overlap" else 16000
        starts = range(0, round(decoded * 16000) - 16000 + 1, hop)
        if len(frames) != len(starts):
            raise ValueError("incorrect score frame count")
        for offset, frame in zip(starts, frames):
            end = (offset + 16000) / 16000
            if (frame["start"] != (offset + 400) / 16000 or frame["end"] != end
                    or frame["decision_time"] != end or set(frame["scores"]) != set(CLASSES)):
                raise ValueError("invalid score frame timeline")
            for value in frame["scores"].values():
                threshold(value)


def episodes(frames, name, limit, gap, coverage):
    out = []
    for frame in frames:
        start, end = frame["start"], frame["end"]
        if frame["scores"][name] < limit or not covered(start, end, coverage):
            continue
        if out and start - out[-1][1] <= gap and covered(out[-1][0], end, coverage):
            out[-1][1] = max(out[-1][1], end)
        else:
            out.append([start, end])
    return out


def overlaps(a, b):
    return a[0] < b[1] and b[0] < a[1]


def alarm_counts(predicted, actual):
    """Maximum one-to-one hits and background alarms for disjoint truth."""
    predicted = sorted(predicted)
    actual = sorted(actual)
    ends = []
    index = hits = 0
    for start, end in actual:
        while index < len(predicted) and predicted[index][0] < end:
            heapq.heappush(ends, predicted[index][1])
            index += 1
        while ends and ends[0] <= start:
            heapq.heappop(ends)
        if ends:
            heapq.heappop(ends)
            hits += 1

    index = false = 0
    for start, end in predicted:
        while index < len(actual) and actual[index][1] <= start:
            index += 1
        if index == len(actual) or actual[index][0] >= end:
            false += 1
    return hits, false


def matched(predicted, actual):
    return alarm_counts(predicted, actual)[0]


def metrics(data, scores, limits, gap):
    rows = {row["id"]: row for row in data["recordings"]}
    result = {}
    for name in CLASSES:
        positives = recalled = false_alarms = duplicates = 0
        weak_positive = weak_recalled = ignored = 0
        exposure = background = 0.0
        for record in scores["records"]:
            row = rows[record["id"]]
            spans = row.get("coverage", {}).get(name, [])
            truth = [[e["start"], e["end"]] for e in row.get("events", []) if e["class"] == name]
            predicted = episodes(record["frames"], name, limits[name], gap, spans)
            count, false = alarm_counts(predicted, truth)
            positives += len(truth)
            recalled += count
            false_alarms += false
            duplicates += len(predicted) - false - count
            reviewed = sum(end - start for start, end in spans)
            exposure += reviewed
            background += reviewed - sum(end - start for start, end in truth)
            ignored += sum(not covered(f["start"], f["end"], spans) for f in record["frames"])
            if name in row.get("weak_positive", []):
                weak_positive += 1
                weak_recalled += any(f["scores"][name] >= limits[name] for f in record["frames"])
        result[name] = {"positive_events": positives, "recalled_events": recalled,
                        "event_recall": recalled / positives if positives else None,
                        "background_hours": background / 3600, "reviewed_hours": exposure / 3600,
                        "false_alarms": false_alarms, "duplicate_positive_alarms": duplicates,
                        "false_alarms_per_hour": false_alarms * 3600 / background if background > 0 else None,
                        "zero_false_alarm_upper_95_per_hour": -math.log(0.05) * 3600 / background
                        if background > 0 and false_alarms == 0 else None,
                        "ignored_unreviewed_windows": ignored,
                        "weak_positive_clips": weak_positive, "weak_recalled_clips": weak_recalled,
                        "weak_clip_recall": weak_recalled / weak_positive if weak_positive else None}
    return result


def calibrate(data, scores, manifest_sha, scores_sha):
    if scores["split"] != "development" or scores["control"] != "deployed":
        raise ValueError("calibration accepts only development scores with deployed preprocessing")
    validate_scores(data, scores, manifest_sha)
    plan = data["calibration"]
    defaults = dict.fromkeys(CLASSES, 0.5)
    baseline = metrics(data, scores, defaults, plan["episode_gap_s"])
    comparisons = {str(value): metrics(data, scores, dict.fromkeys(CLASSES, threshold(value)), plan["episode_gap_s"])
                   for value in plan["candidates"]}
    selected, reasons = defaults.copy(), {}
    for name in CLASSES:
        row = baseline[name]
        if row["positive_events"] < plan["minimum_positive_events"] or row["background_hours"] < plan["minimum_background_hours"]:
            reasons[name] = "insufficient independently timed positives or reviewed background; retain 0.5"
            continue
        feasible = [(value[name]["event_recall"], -value[name]["false_alarms_per_hour"], threshold(key))
                    for key, value in comparisons.items()
                    if value[name]["false_alarms_per_hour"] <= plan["far_per_hour_max"]]
        if not feasible:
            reasons[name] = "no candidate meets the development false-alarm target; retain 0.5"
        else:
            selected[name] = max(feasible)[2]
            reasons[name] = "development constrained recall; ties prefer lower FAR then higher threshold"
    return {"schema": "kilix.sound-calibration/1", "manifest_sha256": manifest_sha,
            "development_scores_sha256": scores_sha, "scorer": scorer_identity(scores),
            "control": "deployed", "thresholds": selected,
            "episode_gap_s": plan["episode_gap_s"], "reasons": reasons, "development_baseline": baseline,
            "development_grid": comparisons, "domain": data["domain"],
            "release_qualified": False, "note": "Confirmation and product-domain qualification are separate requirements."}


def evaluate(data, scores, config, manifest_sha, config_sha):
    validate_scores(data, scores, manifest_sha)
    if config["schema"] != "kilix.sound-calibration/1" or config["manifest_sha256"] != manifest_sha:
        raise ValueError("configuration is not frozen for this manifest")
    if scorer_identity(scores) != config["scorer"]:
        raise ValueError("scorer model, software or decoder identity changed after calibration")
    if scores["split"] == "confirmation" and scores["control"] != config["control"]:
        raise ValueError("confirmation accepts only the single frozen preprocessing choice")
    if set(config["thresholds"]) != set(CLASSES):
        raise ValueError("configuration must specify every class")
    limits = {name: threshold(value) for name, value in config["thresholds"].items()}
    return {"schema": "kilix.sound-result/1", "manifest_sha256": manifest_sha,
            "configuration_sha256": config_sha, "split": scores["split"], "control": scores["control"],
            "domain": data["domain"], "episode_gap_s": config["episode_gap_s"],
            "metrics": metrics(data, scores, limits, config["episode_gap_s"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("score", "calibrate", "evaluate"):
        command = commands.add_parser(name)
        command.add_argument("--manifest", required=True)
        command.add_argument("--output", required=True)
        if name == "score":
            command.add_argument("--model", required=True)
            command.add_argument("--split", choices=("development", "confirmation"), required=True)
            command.add_argument("--control", choices=CONTROLS, default="deployed")
        else:
            command.add_argument("--scores", required=True)
        if name == "calibrate":
            command.add_argument("--threshold-output", required=True)
        if name == "evaluate":
            command.add_argument("--config", required=True)
    options = parser.parse_args()
    if options.command == "score":
        score(options.manifest, options.model, options.split, options.control, options.output)
        return 0
    data, manifest_sha = manifest_snapshot(options.manifest)
    scores, scores_sha = json_snapshot(options.scores)
    if options.command == "calibrate":
        output = calibrate(data, scores, manifest_sha, scores_sha)
        with Path(options.threshold_output).open("x", encoding="utf-8") as stream:
            stream.write("# Frozen development selection; not product qualification\n")
            stream.writelines(f"{name}={output['thresholds'][name]:.9g}\n" for name in CLASSES)
    else:
        config, config_sha = json_snapshot(options.config)
        output = evaluate(data, scores, config, manifest_sha, config_sha)
    write_json(options.output, output)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, KeyError, OSError, subprocess.CalledProcessError) as problem:
        print(f"kilix sound evaluation: {problem}", file=sys.stderr)
        sys.exit(1)
