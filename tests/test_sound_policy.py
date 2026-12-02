import contextlib
import io
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from kilix_sound_common import CLASSES, threshold, thresholds


class PolicyTests(unittest.TestCase):
    def test_policy_is_float32_and_rejects_invalid_configuration(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "thresholds.conf"
            path.write_text("# events\nspeech = .3\ndog=.9\n")
            result = thresholds(path)
            self.assertEqual(result["speech"], threshold(.3))
            self.assertEqual(result["knock"], .5)
            for value in ("dog=nan", "cat=.5", "dog=.5\ndog=.6", "dog=1.1", "dog=1.00000001",
                          "dog=0x1p-1", "dog=.5junk", "dog=1e-99", "dog=1e-500", "dog=.5\rspeech=.3", "dog=.5\0ignored"):
                path.write_text(value)
                with self.subTest(value=value), self.assertRaises(ValueError):
                    thresholds(path)

    def test_wav_marker_obeys_scalar_and_event_policy(self):
        classifier = runpy.run_path(str(ROOT / "tools/kilix-listen-classify"))
        command = classifier["command_wav"]
        command.__globals__["audio_windows"] = lambda *args: [(0, [0] * 16000)]
        command.__globals__["classify"] = lambda *args: [(2, .8), (0, .4)]
        stream = io.StringIO()
        with contextlib.redirect_stdout(stream):
            self.assertEqual(command(None, None, "fixture.wav", .3), 0)
        self.assertEqual(stream.getvalue().count("over 0.30"), 2)
        policy = dict.fromkeys(CLASSES, .5)
        policy.update(dog=.9, speech=.3)
        stream = io.StringIO()
        with contextlib.redirect_stdout(stream):
            command(None, None, "fixture.wav", .5, policy)
        self.assertNotIn("over 0.90", stream.getvalue())
        self.assertIn("over 0.30", stream.getvalue())

    def test_strict_pipe_distinguishes_truncation_and_rejects_model_abbreviation(self):
        from unittest.mock import patch
        classifier = runpy.run_path(str(ROOT / "tools/kilix-listen-classify"))
        main = classifier['main']
        class Binary:
            def __init__(self, data=b''):
                self.buffer = io.BytesIO(data)
        with patch.dict(main.__globals__, load=lambda *args: (type('Fixture', (), {'labels': []})(), {}),
                        model_labels=lambda *args: [], build_mapping=lambda *args: ({}, [])):
            for data, expected in [(b'', 0), (b'incomplete', 1)]:
                with patch.object(sys, 'argv', ['classifier', '--strict']), \
                     patch.object(sys, 'stdin', Binary(data)), \
                     patch.object(sys, 'stdout', Binary()), contextlib.redirect_stderr(io.StringIO()):
                    self.assertEqual(main(), expected)
            with patch.object(sys, 'argv', ['classifier', '--mo', '/unselected']), \
                 contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as caught:
                main()
            self.assertEqual(caught.exception.code, 2)

    def test_onnx_waveform_shapes(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        try:
            import numpy as np
        except ImportError:
            self.skipTest("NumPy required for ONNX input shape test")
        model = runpy.run_path(str(ROOT / "tools/kilix-listen-classify"))["Model"]
        for shape, expected in (([15600], (15600,)), ([1, 15600], (1, 15600)),
                                ([1, "samples"], (1, 16000))):
            spec = SimpleNamespace(name="audio", shape=shape)
            def run(_, feed):
                self.assertEqual(feed["audio"].shape, expected)
                return [np.zeros(521)]
            session = SimpleNamespace(get_inputs=lambda: [spec], run=run)
            module = SimpleNamespace(InferenceSession=lambda *a, **kw: session)
            with patch.dict(sys.modules, onnxruntime=module):
                self.assertEqual(len(model("fixture.onnx").scores(np.zeros(16000))), 521)

    def scan(self, directory, *args, classifier=None):
        environment = dict(os.environ, KILIX_SOUND_HOME=str(directory),
                           KILIX_SOUND_CLASSIFIER=classifier or f"{sys.executable} {ROOT}/tests/fake_classify.py")
        environment.pop("KILIX_SOUND_THRESHOLDS", None)
        return subprocess.run([str(ROOT / "build/kilix-listen"), "scan", str(ROOT / "build/test-listen.wav"), *args],
                              env=environment, capture_output=True, text=True, timeout=25)

    def test_c_scan_and_peak_report_share_event_policy(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "thresholds.conf"
            path.write_text("speech=.3\ndog=.9\n")
            result = self.scan(directory, "--thresholds", str(path))
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("speech 0.40", result.stdout)
            self.assertNotIn("dog 0.80", result.stdout)
            speech = next(line for line in result.stdout.splitlines() if line.startswith("  speech"))
            dog = next(line for line in result.stdout.splitlines() if line.startswith("  dog"))
            self.assertIn("heard", speech)
            self.assertNotIn("heard", dog)

    def test_failed_inference_and_bad_threshold_are_not_successful_scans(self):
        with tempfile.TemporaryDirectory() as directory:
            self.assertNotEqual(self.scan(directory, classifier="false").returncode, 0)
            self.assertNotEqual(self.scan(directory, "--threshold", "garbage").returncode, 0)
            self.assertNotEqual(self.scan(directory, "--thresholds", str(Path(directory) / "absent")).returncode, 0)

    def test_failed_classifier_cannot_produce_a_successful_render(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "render.ppm"
            env = dict(os.environ, KILIX_SOUND_HOME=directory, KILIX_SOUND_CLASSIFIER="false")
            env.pop("KILIX_SOUND_THRESHOLDS", None)
            result = subprocess.run([str(ROOT / "build/kilix-listen"), "listen",
                str(ROOT / "build/test-listen.wav"), "--render", str(path), "--seconds", "3"],
                env=env, capture_output=True, timeout=10)
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(path.exists())


if __name__ == "__main__":
    unittest.main()
