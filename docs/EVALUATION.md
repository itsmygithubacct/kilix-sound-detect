# Sound runtime and evaluation

`kilix-sound-runtime --destination /absolute/runtime --model /path/yamnet.tflite`
assembles the selected YAMNet artifact, classifier, mapping, and pinned Python
packages. `--wheelhouse DIR` permits offline assembly from saved wheels.
`bin/kilix-listen-classify --check-runtime` checks the file manifest, model hash,
embedded labels, package identities, and Python ABI without running inference.
The manifest is an integrity record, not a catalog admission or license receipt.
Every packaged invocation also verifies the installed model and its existing
licence receipt through the selected Kilix Content authority. The authority is
located via `KILIX_HOME` or `kilix` on PATH; a missing authority is an error.
Standalone scoring of the pinned YAMNet model uses the same Content check.
Use the existing model acquisition/agreement path before assembly. The bundle
carries the selected catalog's Apache model license text and AudioSet ontology
advisory, and preserves any existing acquisition provenance beside the model.

The runtime can move as a directory. It needs a compatible Python minor version
and platform ABI on PATH; `KILIX_SOUND_PYTHON` can select that interpreter. It
does not use a virtualenv interpreter symlink or the original provider checkout.
Native wheels still require a compatible OS and shared libraries. A changed ABI
requires rebuilding. Replacements preserve the old directory as `.previous`;
inspect or move that backup before another replacement. The Kilix launcher
installer delegates to this assembler and records a single wrapper path. After
moving the installation, rerun its `--print-path` to refresh the selection.

Packaged and bundled classifiers have a 60-second startup allowance for imports,
verification and model loading. Only the unused allowance at the first request
is added to its normal inference timeout. The first reply ends the allowance.
For custom classifiers this defaults to zero. Set `KILIX_SOUND_STARTUP_SECONDS`
to override the allowance in either case.

## One threshold policy

`KILIX_SOUND_THRESHOLDS` optionally names a UTF-8 file:

```text
# Unspecified classes use the caller's scalar threshold.
dog=0.5
speech=0.5
```

Names are `speech`, `shout`, `dog`, `glass`, `alarm`, `siren`, `gunshot`,
`vehicle`, and `knock`. Values are finite decimal numbers between zero and one,
stored as float32. Duplicate or unknown names, invalid numbers, subnormal values,
NUL bytes, lines longer than 255 bytes, and unreadable explicit files are errors.
Comments occupy whole lines. With no file the scalar behavior is unchanged.

The C listener reads the policy at open. `ksd_step()` applies it; `ksd_scores()`
still returns raw scores. Raw-score consumers must compare against
`ksd_threshold(listener, class_id)`. `ksd_thresholds_load()` shares the parser;
`ksd_set_thresholds()` atomically changes a listener's policy. The public options
struct and 480-byte reply contract are unchanged. The sound view uses the same
policy; `[` and `]` shift all nine current thresholds with clamping.

`kilix-listen ... --thresholds FILE --threshold F` supplies overrides and the
scalar fallback. `kilix-listen-classify --wav FILE --conf F --thresholds FILE`
uses the same policy for its markers (default fallback 0.5). Binary replies still
default to unfiltered scores (default `--conf 0`); filtering there would hide
scores from other callers. File reports now use ffmpeg's mono 16 kHz s16le decode,
matching the C pipe. `--resampler linear` explicitly selects the legacy audition
control. Both file reports and the live pipe drop incomplete one-second tails;
a file shorter than one second is not a successful scan. The packaged runtime
uses `--strict`: load/inference failures stop the subprocess instead of emitting
muted replies. The standalone legacy pipe can still degrade quietly unless
`--strict` is supplied. Scan failures and decoder errors return nonzero status.

## Timestamped manifests

`kilix-sound-evaluate` accepts a JSON manifest with schema
`kilix.sound-evaluation/1`. It requires these top-level fields:

- `classes`: the nine names above, in that order.
- `domain` and `annotation_protocol`: what was recorded and how independent
  annotation established both events and complete reviewed intervals.
- `calibration`: `far_per_hour_max`, `minimum_positive_events`,
  `minimum_background_hours`, `episode_gap_s`, and a fixed list of `candidates`.
- `recordings`: stable `id`, source `group`, `split` (`development` or
  `confirmation`), `audio` path relative to the manifest, audio `sha256`, and
  `duration_s`.

Each recording also supplies `coverage`, `events`, and `weak_positive`:

```json
{
  "coverage": {"dog": [[0, 10]]},
  "events": [
    {"class": "dog", "start": 2.1, "end": 3.2,
     "annotation_source": "independent annotator record"}
  ],
  "weak_positive": []
}
```

`coverage` asserts that **all** events of that class were annotated in those
intervals, including when no event occurred. Missing classes/intervals are
unknown, not negative. Supply all nine classes for a complete nine-event corpus.
Intervals are seconds relative to the start of the recording, sorted and
disjoint; same-class events must not overlap and must be wholly reviewed.
Merge overlapping same-class annotations before evaluation. Weak clip positives
support only clip recall; they establish neither timed events nor absence of
other classes. Audio hashes and decoded durations are checked before scoring.
Recording groups may not appear in both splits. Group related excerpts, cameras,
sessions, and speakers as required by the intended generalization claim.

Freeze labels, exposure, grouping, split assignment, candidate thresholds, and
operating targets before scoring. Use independent annotation, never model
selection as ground truth. Run development scoring and comparisons first:

```sh
kilix-sound-evaluate score --manifest corpus.json --model yamnet.tflite \
  --split development --control deployed --output development.json
kilix-sound-evaluate calibrate --manifest corpus.json --scores development.json \
  --output chosen.json --threshold-output chosen.conf
kilix-sound-evaluate score --manifest corpus.json --model yamnet.tflite \
  --split confirmation --control deployed --output confirmation.json
kilix-sound-evaluate evaluate --manifest corpus.json --scores confirmation.json \
  --config chosen.json --output confirmation-result.json
```

Run scoring under any shared compute lock required by your environment. The
interpreter uses one CPU thread. Outputs are exclusively created; existing
results are not overwritten. Retain the configuration hash before opening the
confirmation scores. The tool cannot establish temporal blindness by itself.

`deployed` uses one-second requests and the newest 15,600 samples (0.975 s),
max aggregation, and drops partial tails. Frame `start`/`end` delimit the audio
actually retained; `decision_time` is the end of the request. Scores contain all
521 outputs and the nine grouped scores. Development-only alternatives are
`overlap` (0.5 s hop), `linear` (legacy resampling), and `mean-group` (mean of the
same members). These are explicit controls, not changes to the deployed ontology.
Confirmation evaluation accepts only the frozen preprocessing choice and the
same model, package versions, classifier/evaluator files, decoder version and
thread count recorded in the development configuration.

Above-threshold windows wholly inside reviewed coverage form episodes, merged
when the gap is at most `episode_gap_s` and the whole merged span is reviewed.
One-to-one maximum overlap matching gives event recall. An episode overlapping
no true event is a background false alarm. Extra episodes overlapping an already
matched event are reported separately as duplicate positive alarms. Background
hours equal reviewed duration minus annotated positive duration; FAR divides
background false alarms by those hours. No reviewed background means `null` FAR,
not zero. No timed positives means `null` event recall. A zero observed FAR also
reports its one-sided 95% Poisson upper rate. Framing blind spots and dropped tails
remain part of the system's recording exposure and can cause missed events;
unreviewed windows are counted separately.

Calibration accepts only deployed development scores. For each adequately
annotated class it maximizes recall subject to the preset FAR bound, breaking
ties by lower FAR then higher threshold. Insufficient evidence or an infeasible
grid retains 0.5 with an explicit reason. A selected development threshold is
never release qualification. Confirmation, representative product recordings,
adequate exposure, and uncertainty assessment are separate requirements.
