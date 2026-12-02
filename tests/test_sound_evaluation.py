import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import kilix_sound_eval as evaluation
from kilix_sound_common import CLASSES


def fixture():
    data = {"schema": evaluation.SCHEMA, "classes": CLASSES, "domain": "synthetic unit fixture",
            "annotation_protocol": "Constructed timestamps; no model-quality evidence.",
            "calibration": {"far_per_hour_max": 0, "minimum_positive_events": 1,
                            "minimum_background_hours": .001, "episode_gap_s": .05, "candidates": [.3, .5, .7, .9]},
            "recordings": [{"id": "a", "group": "group-a", "split": "development", "duration_s": 10,
                            "audio": "a.wav", "sha256": "0" * 64, "coverage": {"dog": [[0, 10]]},
                            "events": [{"class": "dog", "start": .2, "end": .8, "annotation_source": "synthetic"}],
                            "weak_positive": []}]}
    frames = []
    for start, score in [(0, .8), (1, .4), (2, .1), (3, .6), (4, .6), (5, .1), (6, .1), (7, .1), (8, .1), (9, .1)]:
        values = dict.fromkeys(CLASSES, 0)
        values["dog"] = score
        frames.append({"start": start + .025, "end": start + 1, "decision_time": start + 1, "scores": values})
    scores = {"schema": "kilix.sound-scores/1", "manifest_sha256": "manifest", "split": "development",
              "control": "deployed", "records": [{"id": "a", "frames": frames, "dropped_tail_s": 0}]}
    scores.update(model={"sha256": "synthetic"}, packages={"runtime": "fixture-1"},
                  classifier_sha256="fixture", evaluator_sha256="fixture", ffmpeg="fixture", threads=1)
    return data, scores


class EvaluationTests(unittest.TestCase):
    def test_missing_all_frames_and_duplicate_audio(self):
        data, scores = fixture()
        scores["records"][0]["frames"].clear()
        with self.assertRaisesRegex(ValueError, "frame"):
            evaluation.calibrate(data, scores, "manifest", "scores")
        duplicate = copy.deepcopy(data["recordings"][0])
        duplicate.update(id="other", group="independent", split="confirmation")
        data["recordings"].append(duplicate)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "manifest.json"
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "audio"):
                evaluation.manifest(path)

    def test_score_memory_and_timeline(self):
        import tracemalloc
        import wave
        from unittest.mock import patch
        try:
            import numpy as np
        except ImportError:
            self.skipTest("NumPy required for waveform evaluation")
        classifier = evaluation.runpy.run_path(str(Path(evaluation.__file__).with_name("kilix-listen-classify")))
        class Engine:
            samples = 15600
            def __init__(self, path): pass
            def scores(self, window): return np.zeros(521)
        classifier["Model"] = Engine
        identity = {"groups": {name: [i] for i, name in enumerate(CLASSES)}}
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            peaks = []
            for seconds in (2, 40):
                audio = root / "audio.wav"
                with wave.open(str(audio), "wb") as wav:
                    wav.setparams((1, 2, 16000, 0, "NONE", "PCM"))
                    for _ in range(seconds): wav.writeframesraw(bytes(32000))
                data, _ = fixture()
                data["recordings"][0].update(duration_s=seconds, audio=audio.name,
                    sha256=evaluation.digest(audio), coverage={"dog": [[0, seconds]]})
                path = root / "manifest.json"
                path.write_text(json.dumps(data))
                out = root / f"scores-{seconds}.json"
                with patch.object(evaluation, "model_identity", return_value=identity), \
                     patch.object(evaluation, "require_content_authority"), \
                     patch.object(evaluation.runpy, "run_path", return_value=classifier), \
                     patch.object(evaluation.importlib.metadata, "version", return_value="fixture"), \
                     patch.object(sys, "argv", ["evaluate", "score", "--manifest", str(path),
                         "--split", "development", "--control", "overlap", "--model", "fixture", "--output", str(out)]):
                    tracemalloc.start()
                    try:
                        evaluation.main()
                        peaks.append(tracemalloc.get_traced_memory()[1])
                    finally:
                        tracemalloc.stop()
                frames = json.loads(out.read_text())["records"][0]["frames"]
                self.assertEqual([f["decision_time"] for f in frames],
                                 [1 + i / 2 for i in range(2 * seconds - 1)])
            self.assertLess(peaks[1], peaks[0] + 2_000_000)

    def test_ordered_matching_and_scaling(self):
        from itertools import permutations
        from random import Random
        rng = Random(29)
        truth = [[0, 1], [2, 3], [5, 7], [9, 10]]
        for _ in range(40):
            predictions = [[s, s + rng.randint(1, 6)] for s in rng.choices(range(12), k=4)]
            ref = max(sum(evaluation.overlaps(p, a) for p, a in zip(predictions, perm))
                      for perm in permutations(truth))
            self.assertEqual(evaluation.matched(predictions, truth), ref)
        class Point(int):
            comparisons = 0
            def __lt__(self, other):
                Point.comparisons += 1
                return int(self) < int(other)
            def __le__(self, other):
                Point.comparisons += 1
                return int(self) <= int(other)
            def __ge__(self, other):
                Point.comparisons += 1
                return int(self) >= int(other)
        for size in (100, 300):
            Point.comparisons = 0
            intervals = [[Point(2 * i), Point(2 * i + 1)] for i in range(size)]
            self.assertEqual(evaluation.matched(intervals, intervals), size)
            self.assertLess(Point.comparisons, 24 * size)

    def test_manifest_changed_during_scoring(self):
        from unittest.mock import patch
        data, _ = fixture()
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            path = root / "manifest.json"
            audio = root / "a.wav"
            audio.write_bytes(b"fixture")
            data["recordings"][0].update(duration_s=1, sha256=evaluation.digest(audio),
                coverage={"dog": [[0, 1]]})
            path.write_text(json.dumps(data))
            original = evaluation.digest(path)
            class Engine:
                samples = 15600
                def __init__(self, model):
                    path.write_text(json.dumps(dict(data, domain="replacement")))
                def scores(self, window): return [0] * 521
            classifier = {"Model": Engine, "audio_windows": lambda *a: [(0, [0] * 16000), (16000, [])]}
            with patch.object(evaluation, "model_identity", return_value={"groups": dict.fromkeys(CLASSES, [0])}), \
                 patch.object(evaluation, "require_content_authority"), \
                 patch.object(evaluation.runpy, "run_path", return_value=classifier), \
                 patch.object(evaluation.importlib.metadata, "version", return_value="fixture"):
                scores = evaluation.score(path, "model", "development", "deployed")
            self.assertEqual(scores["manifest_sha256"], original)

    def test_event_recall_false_alarm_exposure_and_unknowns(self):
        data, scores = fixture()
        result = evaluation.metrics(data, scores, dict.fromkeys(CLASSES, .5), .05)
        dog = result["dog"]
        self.assertEqual(dog["positive_events"], 1)
        self.assertEqual(dog["event_recall"], 1)
        self.assertEqual(dog["false_alarms"], 1)  # adjacent positive frames form one alarm
        self.assertAlmostEqual(dog["background_hours"], 9.4 / 3600)
        self.assertAlmostEqual(dog["false_alarms_per_hour"], 3600 / 9.4)
        self.assertIsNone(result["speech"]["false_alarms_per_hour"])
        self.assertIsNone(result["speech"]["event_recall"])

    def test_one_alarm_cannot_recall_two_events_and_matching_is_maximal(self):
        self.assertEqual(evaluation.matched([[0, 5]], [[.5, 1], [3, 4]]), 1)
        self.assertEqual(evaluation.matched([[0, 5], [0, 2]], [[.5, 1], [3, 4]]), 2)

    def test_unknown_intervals_do_not_become_background_or_bridge_episodes(self):
        data, scores = fixture()
        data["recordings"][0]["coverage"] = {"dog": [[0, 1], [4, 5]]}
        dog = evaluation.metrics(data, scores, dict.fromkeys(CLASSES, .5), 5)["dog"]
        self.assertEqual(dog["false_alarms"], 1)
        self.assertAlmostEqual(dog["background_hours"], 1.4 / 3600)
        self.assertEqual(dog["ignored_unreviewed_windows"], 8)

    def test_only_development_can_calibrate_and_missing_labels_keep_defaults(self):
        data, scores = fixture()
        config = evaluation.calibrate(data, scores, "manifest", "devscores")
        self.assertAlmostEqual(config["thresholds"]["dog"], .7)
        self.assertEqual(config["thresholds"]["speech"], .5)
        scores["split"] = "confirmation"
        with self.assertRaises(ValueError):
            evaluation.calibrate(data, scores, "manifest", "scores")

    def test_weak_positive_clip_labels_cannot_calibrate(self):
        data, scores = fixture()
        row = data["recordings"][0]
        row.update(coverage={}, events=[], weak_positive=["dog"])
        config = evaluation.calibrate(data, scores, "manifest", "scores")
        self.assertEqual(set(config["thresholds"].values()), {.5})
        result = evaluation.evaluate(data, scores, config, "manifest", "config")["metrics"]["dog"]
        self.assertEqual(result["weak_clip_recall"], 1)
        self.assertIsNone(result["event_recall"])
        self.assertIsNone(result["false_alarms_per_hour"])

    def test_group_leakage_and_incomplete_score_files_fail(self):
        data, scores = fixture()
        other = copy.deepcopy(data["recordings"][0])
        other.update(id="b", split="confirmation")
        data["recordings"].append(other)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "manifest.json"
            path.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                evaluation.manifest(path)
        data["recordings"].pop()
        scores["records"] = []
        with self.assertRaises(ValueError):
            evaluation.validate_scores(data, scores, "manifest")

    def test_confirmation_refuses_model_or_runtime_drift(self):
        data, scores = fixture()
        config = evaluation.calibrate(data, scores, "manifest", "devscores")
        data["recordings"][0]["split"] = scores["split"] = "confirmation"
        for name, change in (("packages", {"runtime": "fixture-2"}), ("model", {"sha256": "different"})):
            altered = copy.deepcopy(scores)
            altered[name] = change
            with self.subTest(name=name), self.assertRaises(ValueError):
                evaluation.evaluate(data, altered, config, "manifest", "config")

    def test_confirmation_refuses_new_preprocessing_choice(self):
        data, scores = fixture()
        config = evaluation.calibrate(data, scores, "manifest", "devscores")
        data["recordings"][0]["split"] = scores["split"] = "confirmation"
        scores["control"] = "linear"
        with self.assertRaises(ValueError):
            evaluation.evaluate(data, scores, config, "manifest", "config")


if __name__ == "__main__":
    unittest.main()
