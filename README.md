# kilix-sound-detect

Sound events, for programs that already watch something.

A camera that can only see is half a camera. Glass at three in the morning, a
dog, a shout, a smoke alarm — none of them move a single pixel, and anything
gated entirely on motion is deaf to all of it.

This is a small C11 library that turns audio into a handful of useful labels,
and **`kilix-listen`**, the command built on it: point it at a microphone, a
camera or a recording and watch a sound model think.

```sh
git submodule update --init --recursive
make && make test

kilix models install yamnet         # verify/install the catalog asset and agreement
kilix yamnet install                # install the checked classifier runtime
kilix-listen model                  # optionally copy the verified asset for standalone use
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

## Design

**The model is a subprocess.** The library links no ML runtime and knows
nothing about accelerators. It pulls audio through `ffmpeg`, cuts it into
one-second windows, hands each window to a command, and reads back a
`float32[20][6]` reply — the same 480-byte contract the object detectors in
this family use, so one reader handles both. Where inference happens — this
machine, a virtualenv, a box with a GPU over `ssh` — is a launch detail:

```sh
export KILIX_SOUND_CLASSIFIER="$HOME/.venvs/audio/bin/python \
                               /usr/local/bin/kilix-listen-classify"
```

**A fixed window is what makes the pipe self-framing.** A fixed-size request
and a fixed-size reply need no parser, no delimiters and no library — the same
reason the rest of this family talks to `ffmpeg` the way it does.

**The threshold belongs to the caller.** The classifier reports every class it
knows, thresholded or not, because a meter wants the quiet ones: a bar sitting
at 0.4 tells you the model nearly said something, which a list of events
cannot. Two places deciding what counts is one place too many.

**Anything ffmpeg can open is a source.** A file, an `rtsp://` camera, or `mic`
for this machine's default input. That is not a convenience — it is what makes
the whole path testable without hardware, and the test suite uses it.

**A URL is never printed.** RTSP urls carry `user:password@` or an access
token in the query, so everything that would show one goes through
`ksd_redact()` first, and the tests check it. Such a URL reaches ffmpeg on
stdin, never in its arguments.

**ffmpeg checks no TLS certificate.** A plain `rtsp://` source may use only
rtsp, rtp, tcp and udp, so a redirect cannot lead it into unchecked TLS. An
`rtsps://` source is opened as given, without a certificate check: verify it
in front, as kilix-nvr does by relaying a checked camera through kilix-rtsp
as loopback `rtsp://`.

## The model

**YAMNet**: Apache-2.0, 4 MB, 16 kHz mono, 521 AudioSet classes mapped down to
the nine above, **3.5 ms per second of audio** on one core.

It is the least accurate of the five candidates and still the right one — the
others are PyTorch checkpoints, and torch is a gigabyte on every host that
watches a camera, to buy accuracy measured on audio these cameras cannot send.
[`docs/SOUND-MODEL.md`](docs/SOUND-MODEL.md) is the whole argument, the
licences, and what it actually does on the 8 kHz audio real cameras carry.

The weights are never vendored in this source tree. Kilix Content installs
and verifies the catalog model and its licence agreement. `kilix-listen model`
can copy that verified asset into the standalone sound-model directory, check
its sha256 and write a provenance file. `--check` checks the local file only;
it is not a licence or runtime readiness check.

## Ground truth

A model's confidence is not evidence until somebody has listened to the thing
it was confident about — and that only ever happens if it takes one keypress.

```sh
kilix-listen audition clips/*.wav      # plays each one, asks, writes it down
kilix-listen report
```

```
CLASS      YES    NO  UNCLEAR PRECISION
speech       2     0        1 100% of 2
dog          1     0        0 100% of 1
```

The label file is append-only and is the only thing here that cannot be
regenerated: a model can be refetched and a recording re-scanned, but nobody is
going to listen to four hundred clips twice.

## Commands

```sh
kilix-listen listen <source>       # live view; --render FILE for one frame
kilix-listen scan <source>         # the same as text, a line per second
kilix-listen play <file>           # play it, and say what the model heard
kilix-listen audition <file>...    # play each one and record yes/no
kilix-listen label <file> yes|no|unclear
kilix-listen report                # what the labels add up to
kilix-listen model [--check]       # copy the catalog model, or check its local hash
kilix-listen classes               # the nine, and what they are for
kilix-listen --selftest            # check an installed build
```

`--render` exists because a full-screen program that can only be judged by
looking at it cannot be judged on a build server, in a test, or by anything
that has no such terminal.

## Using the library

```c
#include <kilix_sound_detect.h>
#include <errno.h>
#include <stdio.h>
#include <string.h>

static int listen_for_events(const char *source)
{
    ksd_listener *listener = NULL;
    if (!ksd_open(&listener, source, NULL)) return 1;
    int status = 0;
    for (;;) {
        ksd_event heard[KSD_CLASS_COUNT];
        size_t count = 0;
        if (ksd_step(listener, heard, KSD_CLASS_COUNT, &count)) {
            for (size_t i = 0; i < count; i++)
                printf("%s %.2f\n", ksd_label(heard[i].class_id), heard[i].score);
        } else if (ksd_error(listener)) {
            status = strcmp(ksd_error(listener), "the audio ended") != 0;
            break;
        } else if (ksd_wait(listener, -1) < 0 && errno != EINTR) {
            status = 1;
            break;
        }
    }
    ksd_close(listener);
    return status;
}
```

`ksd_step()` returning false is ordinary — a second of audio takes a second —
and `ksd_error()` is what distinguishes "not yet" from "the source ended".

## Dependencies

A C11 compiler and POSIX for the library; the command adds
[`soft-raster`](https://github.com/itsmygithubacct/soft-raster) and
[`kitty-terminal-session`](https://github.com/itsmygithubacct/kitty-terminal-session),
both vendored and pinned. At runtime: the `ffmpeg` binary, a Python with a
TFLite or ONNX runtime for the bundled classifier, and any of `paplay`,
`ffplay` or `aplay` if you want to hear a clip.

The supported YAMNet setup is `kilix models install yamnet` followed by
`kilix yamnet install`. If the default bundle already installed the model and
its policy receipt, the second command reuses it. The runtime uses pinned
packages and requires a compatible system Python; see
[the evaluation guide](docs/EVALUATION.md).

## Files

Everything it writes lives under `~/.local/gpu_terminal/kilix-sound-detect/` —
the model, the labels, the logs — created 0700, because what a microphone heard
is nobody else's. `KILIX_SOUND_HOME` overrides it.

## License

MIT. See `LICENSE`. The model it fetches is Apache-2.0 and is not part of this
repository.

Per-event thresholds, runtime integrity and timestamped evaluation are described
in [the evaluation guide](docs/EVALUATION.md).
