#ifndef KILIX_SOUND_DETECT_H
#define KILIX_SOUND_DETECT_H

/*
 * Sound events: audio in, a handful of useful labels out.
 *
 * A camera that can only see is half a camera.  Glass at three in the
 * morning, a dog, a shout, a smoke alarm - none of them move a single
 * pixel, and a recorder gated entirely on motion is deaf to all of it.
 *
 * The shape here is the same one the object detectors use, and
 * deliberately so: **the model is a subprocess**, spoken to over a
 * fixed-size pipe.  This library links no ML runtime and knows nothing
 * about accelerators.  It pulls audio through ffmpeg, cuts it into
 * windows, hands each window to a command, and reads back the same
 * float32[20][6] reply that every detector plugin in this family
 * produces. Rows need finite integer class IDs and finite scores in [0,1];
 * malformed rows are ignored. Where inference happens - this machine,
 * a virtualenv, a box
 * with a GPU - is therefore a launch detail rather than an architecture.
 *
 * The reference model is YAMNet: Apache-2.0, 4 MB, 16 kHz mono, 521
 * AudioSet classes mapped down to the nine below.  See docs/SOUND-MODEL.md
 * for why that one, and for what it does and does not do on the 8 kHz
 * audio real cameras send.
 *
 * Dependencies: C11, POSIX, and the `ffmpeg` binary at runtime.
 */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define KILIX_SOUND_DETECT_VERSION_MAJOR 0
#define KILIX_SOUND_DETECT_VERSION_MINOR 1
#define KILIX_SOUND_DETECT_VERSION_PATCH 0

/*
 * One second at 16 kHz mono.
 *
 * Not an arbitrary window: it is what the small audio classifiers are
 * trained on, and a fixed number of samples is what makes the pipe
 * self-framing - a fixed-size request and a fixed-size reply need no
 * parser, no delimiters and no library.
 */
#define KSD_RATE 16000
#define KSD_WINDOW KSD_RATE

/* The detector contract, shared with the object detectors on purpose so
 * that one reader handles both replies.  Audio uses the first two columns
 * and leaves the box coordinates zero rather than repurposing them. */
#define KSD_REPLY_ROWS 20
#define KSD_REPLY_COLUMNS 6
#define KSD_REPLY_BYTES \
    (KSD_REPLY_ROWS * KSD_REPLY_COLUMNS * (int)sizeof(float))

/*
 * What is worth reporting.
 *
 * An allowlist, because the models will happily name five hundred things
 * and almost none of them are a reason to look at a recording.  The ids
 * are the wire contract: the classifier maps its own ontology onto these,
 * so swapping the model changes nothing on this side.
 */
typedef enum ksd_class {
    KSD_SPEECH = 0,
    KSD_SHOUT,
    KSD_DOG,
    KSD_GLASS,
    KSD_ALARM,
    KSD_SIREN,
    KSD_GUNSHOT,
    KSD_VEHICLE,
    KSD_KNOCK,
    KSD_CLASS_COUNT
} ksd_class;

/* The label for a class, or NULL outside the allowlist. */
const char *ksd_label(int class_id);
/* The class for a label, or -1.  For a command line that says `--only dog`. */
int ksd_class_from_name(const char *name);

/*
 * Where a bundled tool is, preferring one that travels with this program.
 *
 * `make install` puts the classifier beside the binary, but a checkout
 * run in place has nothing on PATH at all.  Public because everything
 * that spawns one of this project's helpers needs the same answer, and
 * two implementations of it would drift.
 *
 * Always writes something: the bare name when nothing better is found.
 */
void ksd_bundled_tool(const char *name, char *out, size_t size);

typedef struct ksd_event {
    int class_id;
    float score;
} ksd_event;

typedef struct ksd_listener ksd_listener;

typedef struct ksd_options {
    /*
     * The classifier command, argv-style and NULL-terminated.
     *
     * NULL means: whatever KILIX_SOUND_CLASSIFIER says, else the bundled
     * `kilix-listen-classify` - found beside this program if it travels
     * with it, otherwise on PATH.
     */
    const char *const *argv;

    /* Where ffmpeg's stderr goes.  NULL discards it, and it must never be
     * the terminal: one warning printed into the alternate screen corrupts
     * the display, and a flaky source produces plenty. */
    const char *log_path;

    /*
     * Where the classifier's stderr goes, or NULL to leave it alone.
     *
     * Separate from the above, and NULL means something different here on
     * purpose.  What the classifier says is usually the most useful thing
     * on the screen - "no model; run kilix-sound-fetch-model" is an
     * instruction, not noise - so a text-mode caller wants it inherited.
     * A caller drawing a full-screen view wants it in a file, because one
     * stray line into the alternate screen corrupts the display.  Two
     * files rather than one, because "which of these two processes is
     * complaining" should never be a guess.
     */
    const char *classifier_log_path;

    /*
     * Below this a class is not reported.  Default 0.5.
     *
     * Thresholding happens here and not in the classifier, which reports
     * every class it knows: a caller drawing a meter wants the quiet ones
     * too, and two places deciding what counts is one place too many.
     */
    float min_score;

    /* Seconds to wait for a reply before deciding the classifier has
     * wedged. Default 5. Managed classifiers receive a separate startup
     * allowance before the first reply (KILIX_SOUND_STARTUP_SECONDS). */
    int timeout_seconds;

    /*
     * Never wait on the classifier.  Off by default.
     *
     * Off, ksd_step holds the caller while a reply is fetched - up to
     * timeout_seconds against a wedged model, and a model's inference
     * time every window against a healthy one.  One listener in a loop
     * of its own can afford that; a loop running many cameras cannot,
     * because one slow model stalls all of them.
     *
     * On, ksd_step never waits: the window is sent and the call returns
     * false, the reply is gathered a piece at a time on later steps, and
     * the events land on the step where it completes - the same scores,
     * one call later.  The timeout still applies, judged against the
     * clock rather than sat through. Call ksd_wait() between steps so the
     * active request, reply or audio deadline can wake the caller.
     */
    bool nonblocking;

    /* source (also on reopen) names a trusted private ffconcat manifest
     * containing an RTSP input and its transport options. */
    bool rtsp_manifest;
} ksd_options;

void ksd_options_init(ksd_options *options);

/* Read UTF-8 class=score lines. NULL/empty path uses fallback for every class.
 * Blank lines and # comments are allowed. Unknown/duplicate classes, nonfinite
 * scores and values outside [0,1] are errors. On error out is unchanged.
 * ksd_open reads KILIX_SOUND_THRESHOLDS with options.min_score as fallback. */
bool ksd_thresholds_load(const char *path, float fallback,
                         float out[KSD_CLASS_COUNT]);
float ksd_threshold(const ksd_listener *listener, int class_id);
bool ksd_set_thresholds(ksd_listener *listener,
                        const float values[KSD_CLASS_COUNT]);

/*
 * Start listening to `source`. On systems without Linux process handles,
 * the embedding application must leave listener-owned children to this
 * library's reaper.
 *
 * The source is anything ffmpeg can open, and the three that matter are
 * spelled the obvious way:
 *
 *   rtsp://user:pass@host/stream   a camera
 *   /path/to/recording.wav         a file, which is what makes this
 *                                  testable without hardware
 *   mic                            the machine's default input; also
 *                                  `pulse` or `pulse:NAME` for a
 *                                  particular one
 *
 * A URL may carry credentials, so it is passed to ffmpeg and never
 * logged, printed, or included in an error message.
 */
bool ksd_open(
    ksd_listener **listener, const char *source, const ksd_options *options);
void ksd_close(ksd_listener *listener);

/*
 * Point an open listener at the next source, keeping the classifier.
 *
 * Starting a classifier means starting an interpreter and loading a
 * model, and a batch job that pays that per clip spends most of its
 * time paying it.  The window protocol carries nothing from one window
 * to the next, so the same classifier can hear any number of sources in
 * turn: only the audio leg is torn down and respawned, and the
 * counters, scores and error start over.
 *
 * Refused - false - when the classifier itself has failed (its error is
 * the one ksd_error was reporting) or a no-wait window is still in
 * flight.  A listener whose audio merely ended is exactly what this is
 * for.  On refusal the listener is unchanged; close it as usual.
 */
bool ksd_reopen(ksd_listener *listener, const char *source);

/* The last failure as a short phrase, or NULL.  Never contains a URL. */
const char *ksd_error(const ksd_listener *listener);

/*
 * Take the next window and classify it.
 *
 * Returns false when a whole window has not arrived yet, which is
 * ordinary rather than an error - a second of audio takes a second - and
 * also when the source has ended, which ksd_error() distinguishes.
 *
 * `events` receives the classes at or above `min_score`, strongest first.
 */
bool ksd_step(
    ksd_listener *listener, ksd_event *events, size_t capacity,
    size_t *count);

/*
 * The descriptor to wait on instead of calling ksd_step on a timer.
 *
 * It is the audio pipe: readable means a step is worth taking, which
 * lets a caller with its own poll loop fold a listener in beside
 * everything else it watches rather than stepping speculatively.
 * Borrowed - never close it - and -1 without a listener.
 */
int ksd_fd(const ksd_listener *listener);

/*
 * The other descriptor: the classifier's reply pipe.
 *
 * Readable means an answer (or the classifier's end) is waiting, which
 * in the non-blocking mode is the moment a step will finish a window.
 * A caller polling ksd_fd() alone would still get there - audio keeps
 * arriving - but this is the fd that says *now*.  Borrowed - never
 * close it - and -1 without a listener.
 */
int ksd_reply_fd(const ksd_listener *listener);

/* Wait for the pending operation or its deadline (maximum_ms < 0: no
 * caller limit). Call ksd_step after a timeout to process the deadline. */
int ksd_wait(const ksd_listener *listener, int maximum_ms);

/*
 * Everything the last window scored, thresholded or not: KSD_CLASS_COUNT
 * floats, borrowed until the next step.
 *
 * A meter needs the quiet classes as much as the loud ones - a bar at
 * 0.3 tells you the model nearly said something, which a list of events
 * cannot.
 */
const float *ksd_scores(const ksd_listener *listener);

/* The samples of the last window, borrowed until the next step, so a
 * caller can draw what it just heard rather than a number about it. */
const int16_t *ksd_samples(const ksd_listener *listener);

/* Peak amplitude of the last window, 0..1.  What a level meter wants, and
 * cheaper than asking the caller to walk the samples for it. */
float ksd_level(const ksd_listener *listener);

/* How many windows have been classified since opening. */
uint64_t ksd_windows(const ksd_listener *listener);

/*
 * How many windows were thrown away because the classifier was not ready
 * to take one.
 *
 * Not an error and not silent: a caller running several of these beside a
 * detector will drop some, and the number is how you find out that the
 * machine is over-subscribed rather than that the room went quiet.
 */
uint64_t ksd_dropped(const ksd_listener *listener);

#ifdef __cplusplus
}
#endif

#endif /* KILIX_SOUND_DETECT_H */
