# kilix-sound-detect

Sound events, for programs that already watch something.

**Status:** not installed with Plebian-OS on its own. It is built into
[kilix-object-detect](https://github.com/itsmygithubacct/kilix-object-detect#readme)
and [kilix-nvr](https://github.com/itsmygithubacct/kilix-nvr#readme) as the git
submodule `third_party/kilix-sound-detect`, and those apps install on demand
from the Kilix content catalog. Kilix builds the classifier's runtime with
`kilix yamnet install`, from commit `a492176c` on the
`work/0.2.3-rc5-catalog-pins` branch, which adds verification of the YAMNet
model through the Kilix Content licence receipt; this README describes `main`.
The YAMNet weights are the Kilix Content asset `yamnet` and are never vendored
here. The Plebian-OS 0.2.3 ISO carries them in its offline default model
bundle, which first boot installs into the Kilix Content store; elsewhere
`kilix models install yamnet` downloads them on first use.

A camera that can only see is half a camera. Glass at three in the morning, a
dog, a shout, a smoke alarm — none of them move a single pixel, and anything
gated entirely on motion is deaf to all of it.

This is a small C11 library that turns audio into a handful of useful labels,
and **`kilix-listen`**, the command built on it: point it at a microphone, a
camera or a recording and watch a sound model think.

```sh
git submodule update --init --recursive
make && make test

kilix-listen model                  # fetch YAMNet, verified by hash
kilix-listen listen mic             # the live view
kilix-listen scan recording.wav     # the same as text
```

## What it reports

Nine classes, not five hundred:

```
speech   somebody is here and talking      alarm    a smoke detector, a car alarm
shout    somebody is here and upset        siren    an emergency vehicle nearby
dog      an animal, or a warning about one gunshot  the one everybody wants recorded
glass    a window, at an hour when none     vehicle  an engine, arriving or leaving
         should break                      knock    the door, before anyone rings
```

An allowlist, because the models will happily name five hundred things and
almost none of them are a reason to look at a recording. The ids are the wire
contract; the classifier maps its own ontology onto them, so swapping the model
changes nothing on the C side.

## Commands

```sh
kilix-listen listen <source>       # live view; --render FILE for one frame
kilix-listen scan <source>         # the same as text, a line per second
kilix-listen play <file>           # play it, and say what the model heard
kilix-listen audition <file>...    # play each one and record yes/no
kilix-listen label <file> yes|no|unclear
kilix-listen report                # what the labels add up to
kilix-listen model [--check]       # fetch the model, or verify it
kilix-listen classes               # the nine, and what they are for
kilix-listen --selftest            # check an installed build
```

`--render` exists because a full-screen program that can only be judged by
looking at it cannot be judged on a build server, in a test, or by anything
that has no such terminal.

## The model

**YAMNet**: Apache-2.0, 4 MB, 16 kHz mono, 521 AudioSet classes mapped down to
the nine above, **3.5 ms per second of audio** on one core.

It is the least accurate of the five candidates and still the right one — the
others are PyTorch checkpoints, and torch is a gigabyte on every host that
watches a camera, to buy accuracy measured on audio these cameras cannot send.
[`docs/SOUND-MODEL.md`](docs/SOUND-MODEL.md) is the whole argument, the
licences, and what it actually does on the 8 kHz audio real cameras carry.

The weights are **fetched by hash, never vendored**. `kilix-listen model`
checks the sha256 before installing anything and writes a provenance file
saying where it came from and under what licence.

## How it works

```
source: file | rtsp:// camera | mic
   |  ffmpeg -> 16 kHz mono s16le, one-second windows
   v
libkilix-sound-detect  --- window --->  classifier subprocess
                       <-- 480 bytes --  (KILIX_SOUND_CLASSIFIER, e.g. YAMNet)
   |  nine allowlisted classes with scores; the caller applies its threshold
   v
kilix-listen live view / scan lines / kilix-look --listen / kilix-nvr events
```

The library links no ML runtime: the classifier is a command that reads one
window and writes a fixed `float32[20][6]` reply, the same contract the object
detectors use. Any URL is passed through `ksd_redact()` before it is shown.
The reasoning behind each choice is in [docs/design.md](docs/design.md); the
model comparison is in [docs/SOUND-MODEL.md](docs/SOUND-MODEL.md).

## Dependencies

A C11 compiler and POSIX for the library; the command adds
[`soft-raster`](https://github.com/itsmygithubacct/soft-raster#readme) and
[`kitty-terminal-session`](https://github.com/itsmygithubacct/kitty-terminal-session#readme),
both vendored and pinned. At runtime: the `ffmpeg` binary, a Python with a
TFLite or ONNX runtime for the bundled classifier, and any of `paplay`,
`ffplay` or `aplay` if you want to hear a clip.

```sh
uv venv ~/.local/gpu_terminal/kilix-sound-detect/venv
uv pip install --python ~/.local/gpu_terminal/kilix-sound-detect/venv \
   ai-edge-litert numpy
```

`python3 -m venv` and `pip` do the same job if uv is not around.

## Files

Everything it writes lives under `~/.local/gpu_terminal/kilix-sound-detect/` —
the model, the labels, the logs — created 0700, because what a microphone heard
is nobody else's. `KILIX_SOUND_HOME` overrides it.

## Documentation

- [docs/design.md](docs/design.md): the subprocess model, self-framing pipe,
  caller-owned threshold, sources, URL redaction, and ground-truth labelling.
- [docs/library.md](docs/library.md): using the C library.
- [docs/SOUND-MODEL.md](docs/SOUND-MODEL.md): which model, why, its licence,
  and what it does on 8 kHz camera audio.

## Related repositories

- [kilix-object-detect](https://github.com/itsmygithubacct/kilix-object-detect#readme):
  `kilix-look`, which listens alongside detection.
- [kilix-nvr](https://github.com/itsmygithubacct/kilix-nvr#readme): records
  sound events from cameras.
- [kilix-motion-detect](https://github.com/itsmygithubacct/kilix-motion-detect#readme)
  and [kilix-yolox](https://github.com/itsmygithubacct/kilix-yolox#readme): the
  visual side of the same pipeline.
- [soft-raster](https://github.com/itsmygithubacct/soft-raster#readme) and
  [kitty-terminal-session](https://github.com/itsmygithubacct/kitty-terminal-session#readme):
  the drawing and terminal libraries `kilix-listen` uses.
- [kilix](https://github.com/itsmygithubacct/kilix#readme): `kilix yamnet`,
  which builds the classifier runtime.

## Part of Plebian-OS

kilix-sound-detect is one of the repositories behind
[Plebian-OS](https://github.com/itsmygithubacct/plebian-os#readme), a Debian
install whose desktop is [Kilix](https://github.com/itsmygithubacct/kilix#readme)
running the [Kilix 95](https://github.com/itsmygithubacct/kilix-95#readme)
desktop through [Pleb](https://github.com/itsmygithubacct/pleb#readme).
It ships inside the camera apps as a submodule, and Kilix builds its
classifier runtime on demand. The map of every repository and how it ships is
on the [components page](https://github.com/itsmygithubacct/plebian-os/blob/main/docs/components.md).

## License

MIT. See `LICENSE`. The model it fetches is Apache-2.0 and is not part of this
repository.
