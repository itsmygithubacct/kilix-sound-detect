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
        # A login, or an access token carried in the query instead.
        for source in (f"rtsp://{private}@example.invalid/audio",
                       f"rtsp://example.invalid/audio?token={private}"):
            with self.subTest(source=source):
                result = self.cli("label", source, "yes", "--class", "dog")
                self.assertEqual(result.returncode, 0)
                self.assertNotIn(private, (self.home / "labels.csv").read_text())
                for command in (result, self.cli("play", source),
                                self.cli("audition", source)):
                    self.assertNotIn(private, command.stdout + command.stderr)
                    self.assertIn("example.invalid/audio", command.stdout + command.stderr)

    def test_private_decoder_input(self):
        decoder = self.home / "ffmpeg"
        decoder.write_text("""#!/usr/bin/env python3
import os, sys
from pathlib import Path
args = sys.argv[1:]
source = args[args.index('-i') + 1]
manifest = sys.stdin.read() if source == 'pipe:0' else source
print(manifest, file=sys.stderr)
Path(os.environ['KILIX_SOUND_HOME'], 'observation').write_text(
    str('fixture-userinfo' in ' '.join(args)) + ' ' +
    str('fixture-userinfo' in manifest))
sys.stdout.buffer.write(bytes(32000))
""")
        decoder.chmod(0o700)
        self.env.update(PATH=str(self.home) + os.pathsep + os.environ["PATH"],
                        KILIX_SOUND_CLASSIFIER="python3 tests/fake_classify.py")
        # A login, or an access token carried in the query instead.
        for source in ("rtsp://fixture-userinfo@example.invalid/audio",
                       "rtsp://example.invalid/audio?token=fixture-userinfo"):
            with self.subTest(source=source):
                result = self.cli("scan", source, preexec_fn=lambda: os.close(0))
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual((self.home / "observation").read_text(), "False True")
                self.assertNotIn("fixture-userinfo", (self.home / "ffmpeg.log").read_text()
                                 if (self.home / "ffmpeg.log").exists() else "")

    def test_plain_rtsp_cannot_reach_unchecked_tls(self):
        """FFmpeg does not verify TLS certificates; a redirect must not lead there."""
        decoder = self.home / "ffmpeg"
        decoder.write_text("""#!/usr/bin/env python3
import os, sys
from pathlib import Path
args = sys.argv[1:]
allowed = args[args.index('-protocol_whitelist') + 1] if '-protocol_whitelist' in args else 'any'
with open(Path(os.environ['KILIX_SOUND_HOME'], 'whitelists'), 'a') as out:
    out.write(allowed + '\\n')
sys.stdout.buffer.write(bytes(32000))
""")
        decoder.chmod(0o700)
        self.env.update(PATH=str(self.home) + os.pathsep + os.environ["PATH"],
                        KILIX_SOUND_CLASSIFIER="python3 tests/fake_classify.py")
        for source in ("rtsp://example.invalid/audio",
                       "rtsp://fixture-userinfo@example.invalid/audio"):
            result = self.cli("scan", source, preexec_fn=lambda: os.close(0))
            self.assertEqual(result.returncode, 0, result.stderr)
        allowed = (self.home / "whitelists").read_text().split()
        self.assertEqual(len(allowed), 2)
        for protocols in allowed:
            names = protocols.split(",")
            self.assertIn("rtsp", names)
            self.assertFalse({"any", "tls", "rtsps", "https", "crypto"} & set(names), protocols)

    def test_required_classifier_settings(self):
        for override in (None, "python3 " + "arg " * 20):
            if override:
                self.env["KILIX_SOUND_CLASSIFIER"] = override
            for args in (("scan",), ("listen",)):
                render = self.home / "frame.ppm"
                extra = ["--render", render] if args == ("listen",) else []
                with self.subTest(override=bool(override), command=args[0]):
                    result = self.cli(*args, ROOT / "build/test-listen.wav", *extra)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertRegex(result.stderr.lower(), "model|classifier|classify.log")
                    self.assertFalse(render.exists())

    def transport(self, *sources):
        return subprocess.run([ROOT / "build/test-transport", *sources], env=self.env,
                              text=True, capture_output=True, timeout=12, check=True)

    def test_stall_deadlines(self):
        decoder = self.home / "ffmpeg"
        decoder.write_text("""#!/usr/bin/env python3
import sys, time
if 'pulse' in sys.argv:
    time.sleep(6)
else:
    sys.stdout.buffer.write(bytes(32000))
""")
        decoder.chmod(0o700)
        self.env.update(PATH=str(self.home) + os.pathsep + self.env["PATH"],
                        KILIX_SOUND_CLASSIFIER="python3 tests/fake_classify.py")
        result = self.transport("mic", "clip.wav")
        self.assertIn("audio input timed out", result.stdout)
        self.assertIn("recovered", result.stdout)
        classifier = self.home / "chunks.py"
        classifier.write_text("""import sys, time
sys.stdin.buffer.read(32000)
for part in range(4):
    time.sleep(.4)
    sys.stdout.buffer.write(bytes(120))
    sys.stdout.buffer.flush()
""")
        self.env["KILIX_SOUND_CLASSIFIER"] = f"python3 {classifier}"
        result = self.transport("clip.wav")
        self.assertIn("did not answer in time", result.stdout)
        self.assertLess(int(result.stdout.split("elapsed=")[1].split()[0]), 1500)

    def test_wait_and_readme_example(self):
        fixture = self.home / "pause.py"
        fixture.write_text("""import sys, time
while len(sys.stdin.buffer.read(32000)) == 32000:
    time.sleep(.08)
    sys.stdout.buffer.write(bytes(480))
    sys.stdout.buffer.flush()
""")
        self.env["KILIX_SOUND_CLASSIFIER"] = f"python3 {fixture}"
        wav = ROOT / "build/test-listen.wav"
        result = self.transport(wav, "wait")
        self.assertLess(int(result.stdout.split("steps=")[1]), 50)
        code = (ROOT / "README.md").read_text().split("## Using the library")[1].split("```c\n")[1].split("```")[0]
        source = self.home / "example.c"
        source.write_text(code + "\nint main(int n, char **v) { return n == 2 ? listen_for_events(v[1]) : 1; }")
        binary = self.home / "example"
        subprocess.run(["cc", "-Iinclude", source, "build/libkilix-sound-detect.a",
                        "-lm", "-o", binary], check=True)
        subprocess.run([binary, wav], env=self.env, timeout=5, check=True)

    @unittest.skipUnless(hasattr(os, "pidfd_open") and Path("/proc/self/fd").exists(),
                         "Linux process descriptors required")
    def test_process_identity_is_held_from_launch(self):
        try:
            probe = os.pidfd_open(os.getpid())
        except OSError:
            self.skipTest("process descriptors unavailable")
        try:
            # Capability depends on the running kernel as well as Python.
            if not hasattr(os, "P_PIDFD"):
                self.skipTest("waiting by process descriptor unavailable")
            try:
                os.waitid(os.P_PIDFD, probe, os.WEXITED | os.WNOHANG)
            except ChildProcessError:
                pass  # A process cannot wait on itself.
            except OSError:
                self.skipTest("waiting by process descriptor unavailable")
        finally:
            os.close(probe)
        self.env["KILIX_SOUND_CLASSIFIER"] = "python3 tests/fake_classify.py"
        result = self.transport(ROOT / "build/test-listen.wav", "handles")
        self.assertIn("opened=2 closed=0", result.stdout)

    def test_host_descriptors_and_child_ownership(self):
        self.env["KILIX_SOUND_CLASSIFIER"] = "python3 tests/fake_classify.py"
        result = self.cli("scan", ROOT / "build/test-listen.wav", preexec_fn=lambda: os.close(0))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.env["KILIX_SOUND_CLASSIFIER"] = "true"
        result = self.transport("missing-file.wav", "reaped")
        self.assertIn("handler=1", result.stdout)
        self.assertLess(int(result.stdout.split("close_ms=")[1]), 500)

    def test_fresh_label_home(self):
        import stat
        self.env.pop("KILIX_SOUND_HOME")
        self.env["XDG_DATA_HOME"] = str(self.home / "xdg")
        result = self.cli("label", "clip.wav", "yes", "--class", "dog", umask=0)
        self.assertEqual(result.returncode, 0, result.stderr)
        home = self.home / "xdg/gpu_terminal/kilix-sound-detect"
        self.assertEqual(stat.S_IMODE(home.stat().st_mode), 0o700)
        self.assertEqual(stat.S_IMODE((home / "labels.csv").stat().st_mode), 0o600)

    def test_parallel_auditions_have_distinct_audio(self):
        from concurrent.futures import ThreadPoolExecutor
        player = self.home / "paplay"
        player.write_text("""#!/usr/bin/env python3
import os, sys, time
from pathlib import Path
Path(os.environ['OBSERVE']).write_text(sys.argv[1])
time.sleep(.2)
sys.exit(0 if Path(sys.argv[1]).stat().st_size > 0 else 1)
""")
        player.chmod(0o700)
        self.env.update(PATH=str(self.home) + os.pathsep + self.env["PATH"],
                        KILIX_SOUND_CLASSIFIER="python3 tests/fake_classify.py")
        def play(index):
            seen = self.home / str(index)
            result = subprocess.run([CLI, "play", ROOT / "build/test-listen.wav"],
                                    env=dict(self.env, OBSERVE=str(seen)), capture_output=True)
            return result.returncode, seen.read_text()
        with ThreadPoolExecutor(2) as workers:
            rows = list(workers.map(play, range(2)))
        self.assertEqual(len(set(path for _, path in rows)), 2)
        self.assertEqual([code for code, _ in rows], [0, 0])
        self.assertTrue(all(not Path(path).exists() for _, path in rows))

    def test_labels_round_trip_and_report_errors(self):
        import csv
        names = ["a,b.wav", "a;b.wav", '"quoted"\nclip.wav', "a" * 1800 + ".wav"]
        for name in names:
            result = self.cli("label", name, "yes", "--class", "dog")
            self.assertEqual(result.returncode, 0, result.stderr)
        path = self.home / "labels.csv"
        with path.open(newline="") as stream:
            self.assertEqual([r["file"] for r in csv.DictReader(stream)], names)
        self.assertIn("4 judged", self.cli("report").stdout)
        path.unlink()
        path.mkdir()
        self.assertNotEqual(self.cli("report").returncode, 0)

    def test_cold_start_budget(self):
        fixture = self.home / "cold.py"
        fixture.write_text("""import sys, time
time.sleep(.85)
sys.stdin.buffer.read(32000)
time.sleep(.65)
sys.stdout.buffer.write(bytes(480))
sys.stdout.buffer.flush()
""")
        self.env.update(KILIX_SOUND_CLASSIFIER=f"python3 {fixture}", KILIX_SOUND_STARTUP_SECONDS="1")
        result = self.transport(ROOT / "build/test-listen.wav")
        self.assertIn("ready", result.stdout)

    def test_audition_continues_after_bad_clip(self):
        import shutil
        first = ROOT / "build/test-listen.wav"
        last = self.home / "last.wav"
        shutil.copyfile(first, last)
        bad = self.home / "bad.wav"
        bad.touch()
        player = self.home / "paplay"
        player.write_text("#!/bin/sh\nexit 0\n")
        player.chmod(0o700)
        self.env.update(PATH=str(self.home) + os.pathsep + self.env["PATH"],
                        KILIX_SOUND_CLASSIFIER="python3 tests/fake_classify.py")
        result = self.cli("audition", first, bad, last, "--gain", "0", input="y\ny\n")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("2 judged", result.stdout)
        self.assertIn(str(last), (self.home / "labels.csv").read_text())

    def test_debug_linkage_and_backpressure(self):
        directory = self.home / "debug"
        targets = [directory / name for name in ("test-listen", "test-app", "test-backpressure")]
        result = subprocess.run(["make", f"BUILD_DIR={directory}", "CFLAGS=-O0", *targets],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        subprocess.run([targets[-1]], check=True)

    def test_label_score_validation(self):
        import csv
        for score in ("", "bad", "0.4extra", "nan", "inf", "-0.1", "1.01"):
            with self.subTest(score=score):
                result = self.cli("label", "clip.wav", "yes", "--class", "dog", "--score", score)
                self.assertNotEqual(result.returncode, 0)
        self.assertFalse((self.home / "labels.csv").exists())
        self.env["KILIX_SOUND_CLASSIFIER"] = "python3 tests/fake_classify.py"
        for score in ("0", ".75", "1"):
            result = self.cli("label", ROOT / "build/test-listen.wav", "yes", "--score", score)
            self.assertEqual(result.returncode, 0, result.stderr)
        with (self.home / "labels.csv").open(newline="") as stream:
            self.assertEqual([float(row["score"]) for row in csv.DictReader(stream)], [0, .75, 1])
