"""Policy-bound YAMNet acquisition and provider startup without real receipts."""
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import runpy
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import kilix_sound_eval as evaluation
import kilix_sound_runtime as runtime


class AuthorityTests(unittest.TestCase):
    def test_wheel_digest_checked_before_unpack(self):
        import re
        import subprocess
        import shutil
        requirements = (ROOT / "tools/yamnet-requirements.txt").read_text()
        pin = re.search(r"^flatbuffers==[^\n]*(?:\n    --hash=[^\n]*)*", requirements, re.M)[0]
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            path = base / "pin.txt"
            path.write_text(pin + "\n")
            import zipfile
            dist = "flatbuffers-25.12.19.dist-info/"
            with zipfile.ZipFile(base / "flatbuffers-25.12.19-py2.py3-none-any.whl", "w") as wheel:
                wheel.writestr(dist + "METADATA", "Metadata-Version: 2.1\nName: flatbuffers\nVersion: 25.12.19\n")
                wheel.writestr(dist + "WHEEL", "Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n")
                wheel.writestr(dist + "RECORD", "")
                wheel.writestr("flatbuffers/__init__.py", "# synthetic distribution\n")
            if shutil.which("uv"):
                command = ["uv", "pip", "install", "--python", sys.executable]
            else:
                import importlib.util
                if importlib.util.find_spec("pip") is None:
                    self.skipTest("wheel installer unavailable")
                command = [sys.executable, "-m", "pip", "install"]
            result = subprocess.run([*command, "--only-binary", ":all:", "--no-index",
                                     "--find-links", str(base), "--target", str(base / "site"),
                                     "-r", str(path)], capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertRegex(result.stderr.lower(), "hash mismatch|hashes|hash verification|hash does not match")
            self.assertFalse((base / "site/flatbuffers").exists())

    def test_real_process_verification_is_required_and_revocation_is_seen(self):
        with tempfile.TemporaryDirectory() as directory:
            host = Path(directory) / "host"
            host.mkdir()
            asset_root = Path(directory) / "assets-root"
            gate = Path(directory) / "allowed"
            launcher = host / "kilix"
            launcher.write_text('''#!/usr/bin/env python3
import json, os, pathlib, sys
if sys.argv[1:] == ['models','verify','yamnet']:
    sys.exit(0 if pathlib.Path(os.environ['TEST_POLICY_GATE']).is_file() else 1)
if sys.argv[1:] == ['models','show','yamnet']:
    print(json.dumps({'root': os.environ['TEST_ASSET_ROOT']})); sys.exit(0)
sys.exit(2)
''')
            launcher.chmod(0o755)
            env = {"KILIX_HOME": str(host), "TEST_POLICY_GATE": str(gate),
                   "TEST_ASSET_ROOT": str(asset_root)}
            with patch.dict(os.environ, env):
                with self.assertRaises(ValueError):
                    runtime.require_content_authority()
                gate.touch()
                self.assertEqual(runtime.content_model(), asset_root / "assets/yamnet/yamnet.tflite")
                gate.unlink()
                with self.assertRaises(ValueError):
                    runtime.require_content_authority()

    def test_fetch_copies_authorized_asset_and_refusal_preserves_existing_file(self):
        fetcher = runpy.run_path(str(ROOT / "tools/kilix-sound-fetch-model"))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "verified"
            source.write_bytes(b"synthetic model fixture")
            spec = dict(fetcher["MODELS"]["sound"])
            spec["sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
            destination = root / "models"
            with patch.object(runtime, "content_model", return_value=source), \
                 patch.object(runtime, "require_content_authority", return_value="fixture-authority"):
                self.assertEqual(fetcher["fetch"]("sound", spec, str(destination), False), 0)
            output = destination / "yamnet.tflite"
            self.assertEqual(output.read_bytes(), source.read_bytes())
            self.assertIn("CC BY-SA 4.0", (destination / "yamnet.tflite.provenance").read_text())
            note = destination / "yamnet.tflite.provenance"
            original = note.read_text()
            note.unlink()
            with patch.object(runtime, "content_model", return_value=source):
                self.assertEqual(fetcher["fetch"]("sound", spec, str(destination), False), 0)
            self.assertEqual(note.read_text(), original)
            with patch.object(runtime, "content_model", side_effect=ValueError("no agreement")), \
                 contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(fetcher["fetch"]("sound", spec, str(destination), True), 1)
            self.assertEqual(output.read_bytes(), source.read_bytes())
            # A receipt withdrawn after selecting the source must not replace
            # an existing model, even with an explicit force request.
            with patch.object(runtime, "content_model", return_value=source), \
                 patch.object(runtime, "require_content_authority", side_effect=ValueError("revoked")), \
                 contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(fetcher["fetch"]("sound", spec, str(destination), True), 1)
            self.assertEqual(output.read_bytes(), source.read_bytes())
            self.assertFalse(list(destination.glob("*.part")))

    def test_managed_weights_and_embedded_labels(self):
        import zipfile
        from types import SimpleNamespace
        load = runpy.run_path(str(ROOT / "tools/kilix-listen-classify"))["load"]
        with tempfile.TemporaryDirectory() as d, patch.dict(os.environ, KILIX_SOUND_HOME=d):
            directory = Path(d) / "models"
            directory.mkdir()
            model = directory / "yamnet.tflite"
            with zipfile.ZipFile(model, "w") as archive:
                archive.writestr("yamnet_label_list.txt", "Speech\nDog\n")
            model.with_suffix(".labels.txt").write_text("Dog\nSpeech\n")
            with patch.object(runtime, "MODEL_SHA", runtime.digest(model)), \
                 patch.object(runtime, "require_content_authority"), \
                 patch.dict(load.__globals__, Model=lambda _: SimpleNamespace(samples=15600)), \
                 contextlib.redirect_stderr(io.StringIO()):
                _, mapping = load(str(model), 0)
                self.assertEqual(mapping[0], [0])
                model.write_bytes(b"damaged fixture")
                self.assertEqual(load(str(model), 0), (None, None))

    def test_uncovered_pinned_model_cannot_load_or_score(self):
        classifier = runpy.run_path(str(ROOT / "tools/kilix-listen-classify"))
        load = classifier["load"]
        with patch("os.path.getsize", return_value=4126810), \
             patch.object(runtime, "digest", return_value=runtime.MODEL_SHA), \
             patch.object(runtime, "require_content_authority", side_effect=ValueError("no receipt")), \
             patch.dict(load.__globals__, Model=lambda _: self.fail("model must not load")), \
             contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(load("fixture.tflite", 0), (None, None))
        with patch.object(evaluation, "manifest_snapshot", return_value=({}, "fixture")), \
             patch.object(evaluation, "model_identity", return_value={}), \
             patch.object(evaluation, "require_content_authority", side_effect=ValueError("no receipt")), \
             patch.object(evaluation.runpy, "run_path") as loader:
            with self.assertRaises(ValueError):
                evaluation.score("manifest", "model", "development", "deployed")
            loader.assert_not_called()


if __name__ == "__main__":
    unittest.main()
