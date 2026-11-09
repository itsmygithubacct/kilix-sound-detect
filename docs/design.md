# Design and ground truth

Why the model is a subprocess, how the pipe frames itself, who owns the threshold, what counts as a source, and how listening builds ground truth. Moved from the README.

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

**A URL is never printed.** RTSP urls carry `user:password@`, so everything
that would show one goes through `ksd_redact()` first, and the tests check it.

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
