/*
 * The library, end to end, without a microphone.
 *
 * ffmpeg does not care whether its input is a capture device, an RTSP url
 * or a file, which makes a wav on disk a complete stand-in for any of
 * them: the same ffmpeg, the same pipe, the same windows, the same
 * classifier subprocess.  So this exercises the whole path and needs
 * nothing running and no model.
 *
 * With no arguments it uses the fake classifier.  Pointed at the real one
 * it becomes the audition:
 *
 *   ./build/test-listen --audio speech.wav -- \
 *       /path/to/venv/bin/python tools/kilix-listen-classify
 */

#include "kilix_sound_detect.h"

#include <math.h>
#include <poll.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define CHECK(condition)                                                      \
    do {                                                                      \
        if (!(condition)) {                                                   \
            (void)fprintf(stderr, "%s:%d: check failed: %s\n",                \
                          __FILE__, __LINE__, #condition);                    \
            return false;                                                     \
        }                                                                     \
    } while (false)

#define WAV "build/test-listen.wav"

static const char *const FAKE[] = {"python3", "tests/fake_classify.py", NULL};
static const char *audio_path = WAV;
static const char *const *classifier = FAKE;

static void put32(FILE *file, uint32_t value)
{
    for (int i = 0; i < 4; i++) {
        (void)fputc((int)((value >> (i * 8)) & 0xFFu), file);
    }
}

static void put16(FILE *file, uint16_t value)
{
    (void)fputc((int)(value & 0xFFu), file);
    (void)fputc((int)((value >> 8) & 0xFFu), file);
}

/* Four seconds of quiet noise at 16 kHz mono: enough windows to prove the
 * pipe stays in step, and nothing a model would call anything. */
static bool write_wav(const char *path)
{
    const uint32_t samples = (uint32_t)KSD_RATE * 4u;
    const uint32_t bytes = samples * 2u;
    FILE *file = fopen(path, "wb");
    uint32_t state = 12345u;

    if (file == NULL) {
        return false;
    }
    (void)fputs("RIFF", file);
    put32(file, 36u + bytes);
    (void)fputs("WAVEfmt ", file);
    put32(file, 16u);
    put16(file, 1u);
    put16(file, 1u);
    put32(file, (uint32_t)KSD_RATE);
    put32(file, (uint32_t)KSD_RATE * 2u);
    put16(file, 2u);
    put16(file, 16u);
    (void)fputs("data", file);
    put32(file, bytes);
    for (uint32_t i = 0u; i < samples; i++) {
        int16_t value;

        state = state * 1103515245u + 12345u;
        value = (int16_t)((int)((state >> 16) & 0x1FFu) - 256);
        (void)fputc(value & 0xFF, file);
        (void)fputc((value >> 8) & 0xFF, file);
    }
    return fclose(file) == 0;
}

typedef struct outcome {
    size_t windows;
    size_t events;
    int best_class;
    float best_score;
    float peak_level;
    bool saw_samples;
} outcome;

static bool listen_through(float min_score, bool no_wait, outcome *out)
{
    ksd_options options;
    ksd_listener *listener = NULL;
    const time_t deadline = time(NULL) + 30;

    (void)memset(out, 0, sizeof(*out));
    out->best_class = -1;

    ksd_options_init(&options);
    options.argv = classifier;
    options.min_score = min_score;
    options.log_path = "build/test-listen-ffmpeg.log";
    options.nonblocking = no_wait;
    if (!ksd_open(&listener, audio_path, &options)) {
        return false;
    }
    if (ksd_fd(listener) < 0 || ksd_reply_fd(listener) < 0) {
        ksd_close(listener);
        return false;
    }
    while (time(NULL) < deadline) {
        ksd_event events[KSD_CLASS_COUNT];
        size_t count = 0u;

        if (!ksd_step(listener, events, KSD_CLASS_COUNT, &count)) {
            /* Waiting the way a real caller would: on the audio pipe,
             * and in the no-wait mode on the reply pipe too. */
            struct pollfd waiting[2] = {
                {ksd_fd(listener), POLLIN, 0},
                {ksd_reply_fd(listener), POLLIN, 0}
            };

            if (ksd_error(listener) != NULL) {
                break;   /* the file ran out, which is how this ends */
            }
            (void)poll(waiting, no_wait ? 2u : 1u, 20);
            continue;
        }
        out->windows++;
        out->events += count;
        if (ksd_samples(listener) != NULL) {
            out->saw_samples = true;
        }
        if (ksd_level(listener) > out->peak_level) {
            out->peak_level = ksd_level(listener);
        }
        for (size_t i = 0u; i < count; i++) {
            if (events[i].score > out->best_score) {
                out->best_score = events[i].score;
                out->best_class = events[i].class_id;
            }
        }
        /* Strongest first, always: a caller taking events[0] must be
         * taking the loudest thing in the window. */
        for (size_t i = 1u; i < count; i++) {
            if (events[i].score > events[i - 1u].score) {
                ksd_close(listener);
                return false;
            }
        }
    }
    ksd_close(listener);
    return true;
}

static bool test_audio_becomes_events(void)
{
    outcome result;

    CHECK(listen_through(0.25f, false, &result));
    /* Four seconds is three or four whole windows; the last partial one
     * is not a window and is not reported. */
    CHECK(result.windows >= 3u);
    CHECK(result.events >= result.windows);
    CHECK(result.best_class >= 0);
    CHECK(ksd_label(result.best_class) != NULL);
    CHECK(result.saw_samples);
    CHECK(result.peak_level > 0.0f && result.peak_level <= 1.0f);
    (void)printf("   %zu windows, best %s %.2f, peak level %.3f\n",
                 result.windows, ksd_label(result.best_class),
                 (double)result.best_score, (double)result.peak_level);
    return true;
}

/* The threshold belongs to this side, so raising it past what the
 * classifier reports must silence it without breaking the stream. */
static bool test_the_threshold_is_ours(void)
{
    outcome result;

    CHECK(listen_through(0.99f, false, &result));
    CHECK(result.windows >= 3u);
    CHECK(result.events == 0u);
    return true;
}

/*
 * The no-wait mode is the same listener with the waiting taken out.
 *
 * Same audio, same fake, both modes: every number that comes out - how
 * many windows, what was heard, how loud - must agree exactly, because
 * the mode moves the reply to a later step and changes nothing else.
 */
static bool test_the_no_wait_mode_hears_the_same(void)
{
    outcome patient;
    outcome hurried;

    CHECK(listen_through(0.25f, false, &patient));
    CHECK(listen_through(0.25f, true, &hurried));
    CHECK(hurried.windows == patient.windows);
    CHECK(hurried.events == patient.events);
    CHECK(hurried.best_class == patient.best_class);
    CHECK(hurried.best_score == patient.best_score);
    CHECK(hurried.peak_level == patient.peak_level);
    CHECK(hurried.saw_samples == patient.saw_samples);
    CHECK(patient.windows >= 3u);
    return true;
}

static bool test_the_allowlist_names_what_it_knows(void)
{
    CHECK(strcmp(ksd_label(KSD_SPEECH), "speech") == 0);
    CHECK(strcmp(ksd_label(KSD_GUNSHOT), "gunshot") == 0);
    CHECK(ksd_label(KSD_CLASS_COUNT) == NULL);
    CHECK(ksd_label(-1) == NULL);
    CHECK(ksd_class_from_name("knock") == KSD_KNOCK);
    CHECK(ksd_class_from_name("Knock") < 0);
    CHECK(ksd_class_from_name(NULL) < 0);
    return true;
}

/*
 * One classifier, many sources.
 *
 * Starting a classifier means loading a model, and a batch job over four
 * hundred clips should not pay that four hundred times.  The window
 * protocol carries nothing between windows, so reopening replaces only
 * the audio leg: after a source ends, the same listener must hear the
 * next one from a clean slate - fresh counters, no error, same answers.
 */
static bool test_a_listener_can_be_pointed_at_the_next_file(void)
{
    ksd_options options;
    ksd_listener *listener = NULL;

    ksd_options_init(&options);
    options.argv = classifier;
    options.min_score = 0.25f;
    options.log_path = "build/test-listen-ffmpeg.log";
    CHECK(ksd_open(&listener, audio_path, &options));
    for (int pass = 0; pass < 2; pass++) {
        const time_t deadline = time(NULL) + 30;
        uint64_t classified = 0u;

        while (time(NULL) < deadline) {
            ksd_event events[KSD_CLASS_COUNT];
            size_t count = 0u;

            if (ksd_step(listener, events, KSD_CLASS_COUNT, &count)) {
                classified++;
                continue;
            }
            if (ksd_error(listener) != NULL) {
                break;
            }
            {
                struct pollfd waiting = {ksd_fd(listener), POLLIN, 0};

                (void)poll(&waiting, 1u, 20);
            }
        }
        CHECK(classified >= 3u);
        CHECK(ksd_windows(listener) == classified);
        CHECK(ksd_error(listener) != NULL);
        CHECK(strstr(ksd_error(listener), "audio ended") != NULL);
        if (pass == 0) {
            CHECK(ksd_reopen(listener, audio_path));
            CHECK(ksd_error(listener) == NULL);
            CHECK(ksd_windows(listener) == 0u);
        }
    }
    CHECK(!ksd_reopen(NULL, audio_path));
    CHECK(!ksd_reopen(listener, NULL));
    CHECK(!ksd_reopen(listener, ""));
    ksd_close(listener);
    return true;
}

static double seconds_since(const struct timespec *start)
{
    struct timespec now;

    (void)clock_gettime(CLOCK_MONOTONIC, &now);
    return (double)(now.tv_sec - start->tv_sec) +
           (double)(now.tv_nsec - start->tv_nsec) / 1e9;
}

/*
 * A classifier that takes windows and never answers must cost exactly the
 * configured timeout, once - not a hang.  This is the reply-side twin of
 * the window-drop guard, and the historical failure mode it pins is a
 * caller frozen solid behind a wedged model.
 */
static bool test_a_silent_classifier_fails_within_its_timeout(void)
{
    ksd_options options;
    ksd_listener *listener = NULL;
    const time_t deadline = time(NULL) + 20;
    double longest = 0.0;
    bool opened;

    ksd_options_init(&options);
    options.argv = classifier;
    options.log_path = "build/test-listen-ffmpeg.log";
    options.timeout_seconds = 1;
    CHECK(setenv("FAKE_STALL", "1", 1) == 0);
    opened = ksd_open(&listener, audio_path, &options);
    (void)unsetenv("FAKE_STALL");
    CHECK(opened);
    (void)alarm(60);   /* a hang here should be a loud death, not a hang */
    while (time(NULL) < deadline) {
        ksd_event events[KSD_CLASS_COUNT];
        size_t count = 0u;
        struct timespec begin;
        struct timespec pause = {0, 20 * 1000 * 1000};
        double took;
        bool stepped;

        (void)clock_gettime(CLOCK_MONOTONIC, &begin);
        stepped = ksd_step(listener, events, KSD_CLASS_COUNT, &count);
        took = seconds_since(&begin);
        if (took > longest) {
            longest = took;
        }
        CHECK(!stepped);   /* nothing is ever classified */
        if (ksd_error(listener) != NULL) {
            break;
        }
        (void)nanosleep(&pause, NULL);
    }
    CHECK(ksd_error(listener) != NULL);
    CHECK(strstr(ksd_error(listener), "did not answer") != NULL);
    /* Blocked for the timeout, and only for the timeout. */
    CHECK(longest >= 0.9);
    CHECK(longest < 4.0);
    CHECK(ksd_windows(listener) == 0u);
    /* A wedged classifier is not worth pointing at anything else. */
    CHECK(!ksd_reopen(listener, audio_path));
    {
        struct timespec begin;

        (void)clock_gettime(CLOCK_MONOTONIC, &begin);
        ksd_close(listener);
        /* Closing a listener with a wedged child is bounded too. */
        CHECK(seconds_since(&begin) < 6.0);
    }
    (void)alarm(0);
    return true;
}

/*
 * A classifier that falls behind costs windows, never time.
 *
 * The fake answers twice up front and then stops taking input, so the
 * request pipe holds two windows and change: the third window meets a
 * full pipe and must be dropped promptly and counted, not written.
 */
static bool test_a_backlogged_classifier_costs_windows_not_time(void)
{
    ksd_options options;
    ksd_listener *listener = NULL;
    const time_t deadline = time(NULL) + 25;
    uint64_t classified = 0u;
    double longest_refusal = 0.0;
    bool opened;

    ksd_options_init(&options);
    options.argv = classifier;
    options.min_score = 0.25f;
    options.log_path = "build/test-listen-ffmpeg.log";
    options.timeout_seconds = 1;
    CHECK(setenv("FAKE_EAGER", "2", 1) == 0);
    opened = ksd_open(&listener, audio_path, &options);
    (void)unsetenv("FAKE_EAGER");
    CHECK(opened);
    (void)alarm(60);
    while (time(NULL) < deadline) {
        ksd_event events[KSD_CLASS_COUNT];
        size_t count = 0u;
        struct timespec begin;
        struct timespec pause = {0, 20 * 1000 * 1000};
        double took;
        bool stepped;

        (void)clock_gettime(CLOCK_MONOTONIC, &begin);
        stepped = ksd_step(listener, events, KSD_CLASS_COUNT, &count);
        took = seconds_since(&begin);
        if (stepped) {
            classified++;
        } else if (ksd_dropped(listener) > 0u && took > longest_refusal) {
            longest_refusal = took;
        }
        if (ksd_error(listener) != NULL) {
            break;
        }
        (void)nanosleep(&pause, NULL);
    }
    /* Two answers were banked, so exactly two windows land... */
    CHECK(classified == 2u);
    /* ...the rest are refused, on the record, and at once. */
    CHECK(ksd_dropped(listener) >= 1u);
    CHECK(longest_refusal < 0.5);
    CHECK(ksd_error(listener) != NULL);
    CHECK(strstr(ksd_error(listener), "audio ended") != NULL);
    {
        struct timespec begin;

        (void)clock_gettime(CLOCK_MONOTONIC, &begin);
        ksd_close(listener);
        CHECK(seconds_since(&begin) < 6.0);
    }
    (void)alarm(0);
    return true;
}

/*
 * A classifier that stops reading mid-window is a timeout, not a hang.
 *
 * The drop guard only helps before a window is started: once part of one
 * is in the pipe, the rest has to follow or the framing is gone, so the
 * caller waits - and that wait is promised to be bounded by the same
 * timeout the reply gets.  The fake answers twice up front and sips just
 * enough of what follows that a third window half-fits: the caller is
 * left mid-window against a sleeping reader, which must cost the timeout
 * once, not forever.
 */
static bool test_a_classifier_that_stops_mid_window_is_bounded(void)
{
    ksd_options options;
    ksd_listener *listener = NULL;
    const time_t deadline = time(NULL) + 25;
    uint64_t classified = 0u;
    double longest = 0.0;
    bool opened;

    ksd_options_init(&options);
    options.argv = classifier;
    options.min_score = 0.25f;
    options.log_path = "build/test-listen-ffmpeg.log";
    options.timeout_seconds = 1;
    CHECK(setenv("FAKE_EAGER", "2", 1) == 0);
    CHECK(setenv("FAKE_SIP", "12000", 1) == 0);
    opened = ksd_open(&listener, audio_path, &options);
    (void)unsetenv("FAKE_EAGER");
    (void)unsetenv("FAKE_SIP");
    CHECK(opened);
    (void)alarm(60);   /* an unbounded write is a loud death, not a hang */
    while (time(NULL) < deadline) {
        ksd_event events[KSD_CLASS_COUNT];
        size_t count = 0u;
        struct timespec begin;
        struct timespec pause = {0, 20 * 1000 * 1000};
        double took;

        (void)clock_gettime(CLOCK_MONOTONIC, &begin);
        if (ksd_step(listener, events, KSD_CLASS_COUNT, &count)) {
            classified++;
        }
        took = seconds_since(&begin);
        if (took > longest) {
            longest = took;
        }
        if (ksd_error(listener) != NULL) {
            break;
        }
        (void)nanosleep(&pause, NULL);
    }
    /* The two banked answers land... */
    CHECK(classified == 2u);
    CHECK(ksd_windows(listener) == 2u);
    /* ...and the half-taken window costs the timeout, once. */
    CHECK(ksd_error(listener) != NULL);
    CHECK(strstr(ksd_error(listener), "stopped reading") != NULL);
    CHECK(longest >= 0.9);
    CHECK(longest < 4.0);
    {
        struct timespec begin;

        (void)clock_gettime(CLOCK_MONOTONIC, &begin);
        ksd_close(listener);
        CHECK(seconds_since(&begin) < 6.0);
    }
    (void)alarm(0);
    return true;
}

/*
 * In the no-wait mode a wedged classifier costs nobody any time at all.
 *
 * The blocking mode pays the timeout once, sitting still; this mode may
 * not sit at all.  Every step must come straight back, and the timeout
 * shows up only as a verdict - reached on whichever step first finds the
 * deadline behind it.
 */
static bool test_a_no_wait_step_never_blocks_on_a_wedged_classifier(void)
{
    ksd_options options;
    ksd_listener *listener = NULL;
    const time_t deadline = time(NULL) + 20;
    double longest = 0.0;
    bool opened;

    ksd_options_init(&options);
    options.argv = classifier;
    options.log_path = "build/test-listen-ffmpeg.log";
    options.timeout_seconds = 1;
    options.nonblocking = true;
    CHECK(setenv("FAKE_STALL", "1", 1) == 0);
    opened = ksd_open(&listener, audio_path, &options);
    (void)unsetenv("FAKE_STALL");
    CHECK(opened);
    (void)alarm(60);
    while (time(NULL) < deadline) {
        ksd_event events[KSD_CLASS_COUNT];
        size_t count = 0u;
        struct timespec begin;
        struct timespec pause = {0, 20 * 1000 * 1000};
        double took;
        bool stepped;

        (void)clock_gettime(CLOCK_MONOTONIC, &begin);
        stepped = ksd_step(listener, events, KSD_CLASS_COUNT, &count);
        took = seconds_since(&begin);
        if (took > longest) {
            longest = took;
        }
        CHECK(!stepped);   /* nothing is ever classified */
        if (ksd_error(listener) != NULL) {
            break;
        }
        (void)nanosleep(&pause, NULL);
    }
    CHECK(ksd_error(listener) != NULL);
    CHECK(strstr(ksd_error(listener), "did not answer") != NULL);
    /* The whole point: not one step waited for it. */
    CHECK(longest < 0.25);
    CHECK(ksd_windows(listener) == 0u);
    {
        struct timespec begin;

        (void)clock_gettime(CLOCK_MONOTONIC, &begin);
        ksd_close(listener);
        CHECK(seconds_since(&begin) < 6.0);
    }
    (void)alarm(0);
    return true;
}

/* A tool this cannot run is a degradation, not a crash: whatever is using
 * the library should carry on deaf. */
static bool test_a_missing_classifier_is_survivable(void)
{
    static const char *const MISSING[] = {"kilix-no-such-classifier", NULL};
    static const char *const LOG = "build/test-listen-classify.log";
    ksd_options options;
    ksd_listener *listener = NULL;
    ksd_event events[4];
    size_t count = 0u;
    const time_t deadline = time(NULL) + 20;
    bool reported = false;

    ksd_options_init(&options);
    options.argv = MISSING;
    options.log_path = "build/test-listen-ffmpeg.log";
    options.classifier_log_path = LOG;
    options.timeout_seconds = 2;
    (void)remove(LOG);
    /*
     * Refused at open, not several seconds later.
     *
     * This used to succeed and surface as "the classifier stopped
     * reading" on the first window, with nothing in the log - which on a
     * recorder running three cameras read as a model that had crashed
     * rather than one that was never there.
     */
    CHECK(!ksd_open(&listener, audio_path, &options));
    CHECK(listener == NULL);
    /* ...and the reason is on the record, naming the command. */
    {
        FILE *log = fopen(LOG, "r");
        char line[512] = "";

        CHECK(log != NULL);
        reported = fgets(line, (int)sizeof(line), log) != NULL;
        (void)fclose(log);
        CHECK(reported);
        CHECK(strstr(line, "kilix-no-such-classifier") != NULL);
        CHECK(strstr(line, "rtsp") == NULL);
    }
    (void)events;
    (void)count;
    (void)deadline;
    return true;
}

static bool test_old_packaged_runtime_is_refused(void)
{
    const char *const argv[] = {"build/test-old-runtime/bin/kilix-listen-classify", NULL};
    const char *const log_path = "build/test-old-runtime.log";
    const char *const manifests[] = {
        "{\"schema\": \"kilix.sound-runtime/1\"}\n",
        "{\"schema\":\"kilix.sound-runtime/1\"}",
        "{\"schema\"  : \t\"kilix.sound-runtime/1\"}",
        "{\"sch\\u0065ma\":\"kilix.sound-runtime\\/1\"}",
        "{\"nested\":{\"schema\":\"other\"},\"schema\":\"kilix.sound-runtime/1\"}"
    };
    ksd_listener *listener = NULL;
    ksd_options options;
    FILE *file;
    char line[512];

    (void)mkdir("build/test-old-runtime", 0700);
    (void)mkdir("build/test-old-runtime/bin", 0700);
    (void)mkdir("build/test-old-runtime/lib", 0700);
    file = fopen("build/test-old-runtime/lib/kilix_sound_runtime.py", "w");
    CHECK(file != NULL);
    CHECK(fputs("# old runtime\n", file) >= 0);
    CHECK(fclose(file) == 0);
    file = fopen(argv[0], "w");
    CHECK(file != NULL);
    CHECK(fputs("#!/bin/sh\nexec python3 tests/fake_classify.py\n", file) >= 0);
    CHECK(fclose(file) == 0);
    CHECK(chmod(argv[0], 0700) == 0);
    (void)remove(log_path);
    ksd_options_init(&options);
    options.argv = argv;
    options.log_path = "build/test-listen-ffmpeg.log";
    options.classifier_log_path = log_path;
    for (size_t i = 0u; i < sizeof(manifests) / sizeof(manifests[0]); i++) {
        file = fopen("build/test-old-runtime/runtime.json", "w");
        CHECK(file != NULL);
        CHECK(fputs(manifests[i], file) >= 0);
        CHECK(fclose(file) == 0);
        CHECK(!ksd_open(&listener, audio_path, &options));
        CHECK(listener == NULL);
    }
    file = fopen(log_path, "r");
    CHECK(file != NULL);
    CHECK(fgets(line, sizeof(line), file) != NULL);
    CHECK(fclose(file) == 0);
    CHECK(strstr(line, "kilix yamnet install") != NULL);
    /* A different top-level schema is a custom classifier, even if a nested
     * object happens to mention our packaged runtime schema. */
    file = fopen("build/test-old-runtime/runtime.json", "w");
    CHECK(file != NULL);
    CHECK(fputs("{\"schema\":\"custom/1\",\"nested\":{\"schema\":\"kilix.sound-runtime/1\"}}", file) >= 0);
    CHECK(fclose(file) == 0);
    CHECK(ksd_open(&listener, audio_path, &options));
    ksd_close(listener);
    listener = NULL;
    file = fopen("build/test-old-runtime/runtime.json", "w");
    CHECK(file != NULL);
    CHECK(fputs(manifests[1], file) >= 0);
    CHECK(fclose(file) == 0);
    file = fopen("build/test-old-runtime/lib/kilix_sound_runtime.py", "w");
    CHECK(file != NULL);
    CHECK(fputs("print(\"kilix.sound-runtime/content-v1\")\n", file) >= 0);
    CHECK(fclose(file) == 0);
    CHECK(ksd_open(&listener, audio_path, &options));
    ksd_close(listener);
    return true;
}

static bool test_threshold_policy(void)
{
    const char *path = "build/test-thresholds.conf";
    float values[KSD_CLASS_COUNT];
    outcome result;
    FILE *file = fopen(path, "w");
    CHECK(file != NULL);
    (void)fputs("# per-event overrides\nspeech = .3\ndog = 0.9\n", file);
    CHECK(fclose(file) == 0);
    CHECK(ksd_thresholds_load(path, 0.5f, values));
    CHECK(values[KSD_SPEECH] == 0.3f && values[KSD_DOG] == 0.9f);
    CHECK(values[KSD_KNOCK] == 0.5f);
    CHECK(setenv("KILIX_SOUND_THRESHOLDS", path, 1) == 0);
    CHECK(listen_through(0.5f, false, &result));
    CHECK(result.windows == 4u && result.events == 4u);
    CHECK(result.best_class == KSD_SPEECH);
    CHECK(unsetenv("KILIX_SOUND_THRESHOLDS") == 0);
    {
        const char *bad[] = {"dog=nan\n", "dog=1.1\n", "cat=.5\n",
            "dog=.5\ndog=.6\n", "dog=.5junk\n", "dog=0x1p-1\n", "dog=1e-99\n", "dog=1.00000001\n"};
        for (size_t i = 0; i < sizeof(bad) / sizeof(bad[0]); i++) {
            file = fopen(path, "w");
            CHECK(file != NULL);
            (void)fputs(bad[i], file);
            CHECK(fclose(file) == 0);
            CHECK(!ksd_thresholds_load(path, 0.5f, values));
            CHECK(values[KSD_DOG] == 0.9f); /* Failed reads are atomic. */
        }
    }
    CHECK(!ksd_thresholds_load(path, NAN, values));
    CHECK(!ksd_thresholds_load("build/no-such-threshold-file", 0.5f, values));
    CHECK(ksd_threshold(NULL, 0) < 0.0f);
    return true;
}

static bool test_malformed_rows_do_not_become_events(void)
{
    const struct { const char *class_id; const char *score; } bad[] = {
        {"nan", ".875"}, {"inf", ".875"}, {"-inf", ".875"},
        {"1e30", ".875"}, {"-.25", ".875"}, {".25", ".875"},
        {"8.5", ".875"}, {"9", ".875"},
        {"2", "nan"}, {"2", "inf"}, {"2", "-inf"},
        {"2", "-.125"}, {"2", "1.125"}
    };
    if (classifier != FAKE) {
        return true;
    }
    CHECK(setenv("FAKE_CLASS_2", "8", 1) == 0);
    CHECK(setenv("FAKE_SCORE_2", ".75", 1) == 0);
    for (int mode = 0; mode < 2; mode++) {
        for (size_t i = 0; i < sizeof(bad) / sizeof(bad[0]); i++) {
            ksd_options options;
            ksd_listener *listener = NULL;
            ksd_event events[KSD_CLASS_COUNT];
            size_t count = 0;
            bool ready = false;
            const time_t deadline = time(NULL) + 5;
            CHECK(setenv("FAKE_CLASS", bad[i].class_id, 1) == 0);
            CHECK(setenv("FAKE_SCORE", bad[i].score, 1) == 0);
            ksd_options_init(&options);
            options.argv = FAKE;
            options.nonblocking = mode != 0;
            options.log_path = "build/test-malformed-ffmpeg.log";
            CHECK(ksd_open(&listener, audio_path, &options));
            while (!ready && time(NULL) < deadline) {
                ready = ksd_step(listener, events, KSD_CLASS_COUNT, &count);
                if (!ready) {
                    struct pollfd waiting[2] = {
                        {ksd_fd(listener), POLLIN, 0},
                        {ksd_reply_fd(listener), POLLIN, 0}
                    };
                    CHECK(ksd_error(listener) == NULL);
                    (void)poll(waiting, 2u, 20);
                }
            }
            CHECK(ready && count == 1u);
            CHECK(events[0].class_id == KSD_KNOCK && events[0].score == .75f);
            for (int id = 0; id < KSD_CLASS_COUNT; id++) {
                CHECK(ksd_scores(listener)[id] == (id == KSD_KNOCK ? .75f : 0.0f));
            }
            ksd_close(listener);
        }
    }
    CHECK(unsetenv("FAKE_CLASS") == 0);
    CHECK(unsetenv("FAKE_SCORE") == 0);
    CHECK(unsetenv("FAKE_CLASS_2") == 0);
    CHECK(unsetenv("FAKE_SCORE_2") == 0);
    return true;
}

static bool test_rejections(void)
{
    ksd_listener *listener = NULL;
    ksd_options options;
    static const char *const TOO_MANY[] = {
        "a", "b", "c", "d", "e", "f", "g", "h",
        "i", "j", "k", "l", "m", "n", "o", "p", NULL};
    static const char *const NOTHING[] = {NULL};

    ksd_options_init(&options);
    CHECK(!ksd_open(NULL, audio_path, &options));
    CHECK(!ksd_open(&listener, NULL, &options));
    CHECK(!ksd_open(&listener, "", &options));
    options.argv = TOO_MANY;
    CHECK(!ksd_open(&listener, audio_path, &options));
    options.argv = NOTHING;
    CHECK(!ksd_open(&listener, audio_path, &options));
    CHECK(!ksd_step(NULL, NULL, 0u, NULL));
    CHECK(ksd_error(NULL) == NULL);
    CHECK(ksd_fd(NULL) == -1);
    CHECK(ksd_reply_fd(NULL) == -1);
    CHECK(ksd_scores(NULL) == NULL);
    CHECK(ksd_samples(NULL) == NULL);
    CHECK(ksd_level(NULL) == 0.0f);
    CHECK(ksd_windows(NULL) == 0u);
    ksd_close(NULL);
    return true;
}

int main(int argc, char **argv)
{
    const struct {
        const char *name;
        bool (*function)(void);
    } tests[] = {
        {"audio becomes events", test_audio_becomes_events},
        {"the threshold is ours", test_the_threshold_is_ours},
        {"the no-wait mode hears the same",
         test_the_no_wait_mode_hears_the_same},
        {"the allowlist names what it knows",
         test_the_allowlist_names_what_it_knows},
        {"a listener can be pointed at the next file",
         test_a_listener_can_be_pointed_at_the_next_file},
        {"a silent classifier fails within its timeout",
         test_a_silent_classifier_fails_within_its_timeout},
        {"a backlogged classifier costs windows, not time",
         test_a_backlogged_classifier_costs_windows_not_time},
        {"a classifier that stops mid-window is bounded",
         test_a_classifier_that_stops_mid_window_is_bounded},
        {"a no-wait step never blocks on a wedged classifier",
         test_a_no_wait_step_never_blocks_on_a_wedged_classifier},
        {"a missing classifier is survivable",
         test_a_missing_classifier_is_survivable},
        {"old packaged runtime is refused", test_old_packaged_runtime_is_refused},
        {"threshold policy", test_threshold_policy},
        {"malformed rows do not become events",
         test_malformed_rows_do_not_become_events},
        {"rejections", test_rejections}
    };
    size_t passed = 0u;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--audio") == 0 && i + 1 < argc) {
            audio_path = argv[++i];
        } else if (strcmp(argv[i], "--") == 0 && i + 1 < argc) {
            classifier = (const char *const *)&argv[i + 1];
            break;
        } else {
            (void)fprintf(stderr,
                          "usage: test-listen [--audio FILE] "
                          "[-- classifier argv...]\n");
            return 2;
        }
    }
    if (strcmp(audio_path, WAV) == 0 && !write_wav(WAV)) {
        (void)fprintf(stderr, "cannot write %s\n", WAV);
        return 1;
    }
    for (size_t index = 0u; index < sizeof(tests) / sizeof(tests[0]); ++index) {
        const bool ok = tests[index].function();

        (void)printf("%s %s\n", ok ? "ok" : "not ok", tests[index].name);
        if (!ok) {
            return 1;
        }
        ++passed;
    }
    (void)printf("%zu tests passed\n", passed);
    return 0;
}
