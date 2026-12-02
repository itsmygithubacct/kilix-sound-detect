import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / "build/kilix-listen"


class CliTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.home = Path(self.directory.name)
        self.env = dict(os.environ, KILIX_SOUND_HOME=str(self.home))
        for name in ("KILIX_SOUND_CLASSIFIER", "KILIX_SOUND_THRESHOLDS"):
            self.env.pop(name, None)

    def cli(self, *args, **kwargs):
        return subprocess.run([CLI, *args], capture_output=True, text=True,
                              env=self.env, timeout=20, **kwargs)

    def test_private_source_identifier(self):
        private = "fixture-userinfo"
        source = f"rtsp://{private}@example.invalid/audio"
        result = self.cli("label", source, "yes", "--class", "dog")
        self.assertEqual(result.returncode, 0)
        self.assertNotIn(private, (self.home / "labels.csv").read_text())
        for command in (result, self.cli("play", source), self.cli("audition", source)):
            self.assertNotIn(private, command.stdout + command.stderr)
            self.assertIn("example.invalid/audio", command.stdout + command.stderr)
