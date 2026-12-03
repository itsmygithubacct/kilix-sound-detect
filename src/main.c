/*
 * kilix-listen — what a microphone, a camera or a recording is hearing.
 *
 * The library is the useful part; this is the way in.  Two audiences: a
 * person pointing it at something to see what a sound model makes of it,
 * and a person building ground truth from their own recordings, which is
 * the only way anybody ever finds out whether a threshold is right.
 */

#include "kilix_sound_detect.h"
#include "ksd_app.h"
#include "ksd_ui.h"

#include <errno.h>
#include <float.h>
#include <math.h>
#include <poll.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#define FETCH_TOOL "kilix-sound-fetch-model"

static int usage(FILE *stream)
{
    (void)fprintf(
        stream,
        "usage: kilix-listen <command> [options]\n"
        "\n"
        "  listen <source>         live view: every class, all the time\n"
        "  scan <source>           the same as text, a line per second\n"
        "  play <file>             play it, and say what the model heard\n"
        "  audition <file>...      play each one and record yes/no\n"
        "  label <file> <yes|no|unclear> [--class NAME] [--score S]\n"
        "                          record a judgement without playing\n"
        "  report                  what the labels add up to\n"
        "  model [--check]         copy the verified catalog model, or check its hash\n"
        "  classes                 the nine, and what they are for\n"
        "  --selftest              check this build end to end\n"
        "\n"
        "A source is a file, an rtsp:// url, or `mic` for this machine's\n"
        "default input (`pulse:NAME` for a particular one).\n"
        "\n"
        "  --seconds N   stop after this long (scan)\n"
        "  --render FILE compose one frame of the view to a PPM and exit\n"
        "  --threshold F fallback threshold, default 0.50\n"
        "  --thresholds FILE per-event class=score overrides\n"
        "  --gain DB     amplify for playback; camera audio is quiet\n"
        "  --note TEXT   goes in the label file\n"
        "\n"
        "Inference runs wherever KILIX_SOUND_CLASSIFIER says; unset, the\n"
        "bundled kilix-listen-classify is used.  Labels and the model live\n"
        "under ~/.local/gpu_terminal/kilix-sound-detect, overridable with\n"
        "KILIX_SOUND_HOME.\n");
    return 2;
}

/* ------------------------------- listening ------------------------------- */

typedef struct settings {
    const char *source;
    const char *note;
    const char *render;
    float threshold;
    double gain_db;
    int seconds;
    bool check;
} settings;

static void settings_init(settings *out)
{
    (void)memset(out, 0, sizeof(*out));
    out->threshold = 0.5f;
    out->gain_db = 8.0;
    out->seconds = 0;
}

static bool parse(settings *out, int argc, char **argv, int from)
{
    for (int i = from; i < argc; i++) {
        if (strcmp(argv[i], "--seconds") == 0 && i + 1 < argc) {
            out->seconds = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--threshold") == 0 && i + 1 < argc) {
            char *end;
            const char *value = argv[++i];
            double parsed;
            errno = 0;
            parsed = strtod(value, &end);
            if (end == value || *end != '\0' || errno != 0 ||
                !isfinite(parsed) || parsed < 0.0 || parsed > 1.0 ||
                (parsed > 0.0 && parsed < (double)FLT_MIN)) return false;
            out->threshold = (float)parsed;
        } else if (strcmp(argv[i], "--thresholds") == 0 && i + 1 < argc) {
            if (setenv("KILIX_SOUND_THRESHOLDS", argv[++i], 1) != 0) return false;
        } else if (strcmp(argv[i], "--gain") == 0 && i + 1 < argc) {
            out->gain_db = atof(argv[++i]);
        } else if (strcmp(argv[i], "--note") == 0 && i + 1 < argc) {
            out->note = argv[++i];
        } else if (strcmp(argv[i], "--render") == 0 && i + 1 < argc) {
            out->render = argv[++i];
        } else if (strcmp(argv[i], "--check") == 0) {
            out->check = true;
        } else {
            return false;
        }
    }
    return out->threshold >= 0.0f && out->threshold <= 1.0f;
}

static bool open_cli(ksd_listener **listener, const char *source, ksd_options *options)
{
    char bundled[KSD_PATH_MAX];
    const char *argv[] = {bundled, "--strict", NULL};
    const char *explicit = getenv("KILIX_SOUND_CLASSIFIER");
    if (explicit == NULL || *explicit == '\0') {
        ksd_bundled_tool("kilix-listen-classify", bundled, sizeof(bundled));
        options->argv = argv;
    }
    errno = 0;
    bool ok = ksd_open(listener, source, options);
    if (!ok && errno == E2BIG)
        fprintf(stderr, "kilix-listen: invalid KILIX_SOUND_CLASSIFIER command\n");
    return ok;
}

/* Raw scores remain available regardless of the event policy. */
static bool open_wide(ksd_listener **listener, const char *source, float threshold)
{
    ksd_options options;
    char log_path[KSD_PATH_MAX];

    ksd_options_init(&options);
    options.min_score = threshold;
    if (ksd_paths_file(log_path, sizeof(log_path), "ffmpeg.log")) {
        options.log_path = log_path;
    }
    return open_cli(listener, source, &options);
}

/*
 * Run a source to its end (or for `seconds`), collecting per-class peaks.
 *
 * `report` prints a line per window that crossed the threshold when it is
 * true; the peaks come back either way, because "nothing crossed" is only
 * useful next to "and the closest it came was 0.31".
 */
static bool sweep_with(ksd_listener *listener, float threshold, int seconds,
                       bool report, float *peaks, uint64_t *windows)
{
    const time_t deadline = seconds > 0 ? time(NULL) + seconds : 0;
    bool ended_cleanly = false;
    (void)threshold; /* policy was bound when the listener opened */

    for (size_t i = 0u; i < KSD_CLASS_COUNT; i++) {
        peaks[i] = 0.0f;
    }
    *windows = 0u;
    for (;;) {
        ksd_event heard[KSD_CLASS_COUNT];
        size_t count = 0u;
        const float *scores;

        if (deadline > 0 && time(NULL) >= deadline) {
            ended_cleanly = true;
            break;
        }
        if (!ksd_step(listener, heard, KSD_CLASS_COUNT, &count)) {

            if (ksd_error(listener) != NULL) {
                ended_cleanly = strcmp(ksd_error(listener), "the audio ended") == 0;
                if (!ended_cleanly)
                    (void)fprintf(stderr, "kilix-listen: %s\n", ksd_error(listener));
                break;
            }
            /* Woken by audio rather than by a metronome. */
            (void)ksd_wait(listener, 20);
            continue;
        }
        scores = ksd_scores(listener);
        *windows = ksd_windows(listener);
        if (scores == NULL) {
            continue;
        }
        {
            char line[256];
            size_t used = 0u;

            for (size_t i = 0u; i < KSD_CLASS_COUNT; i++) {
                if (scores[i] > peaks[i]) {
                    peaks[i] = scores[i];
                }
                if (report && scores[i] >= ksd_threshold(listener, (int)i) &&
                    used + 24u < sizeof(line)) {
                    used += (size_t)snprintf(line + used, sizeof(line) - used,
                                             "%s%s %.2f", used > 0u ? "  " : "",
                                             ksd_label((int)i),
                                             (double)scores[i]);
                }
            }
            if (report && used > 0u) {
                (void)printf("%4llus  %s\n",
                             (unsigned long long)(*windows - 1u), line);
                (void)fflush(stdout);
            }
        }
    }
    return ended_cleanly && *windows > 0u;
}

/* Open, sweep, close: the one-source flavour. */
static bool sweep(const char *source, float threshold, int seconds,
                  bool report, float *peaks, uint64_t *windows)
{
    ksd_listener *listener = NULL;
    bool ended;

    for (size_t i = 0u; i < KSD_CLASS_COUNT; i++) {
        peaks[i] = 0.0f;
    }
    *windows = 0u;
    if (!open_wide(&listener, source, threshold)) {
        (void)fprintf(stderr, "kilix-listen: cannot start listening\n");
        return false;
    }
    ended = sweep_with(listener, threshold, seconds, report, peaks, windows);
    ksd_close(listener);
    return ended;
}

static void print_peaks(const float *peaks, uint64_t windows, float threshold)
{
    bool any = false;
    float thresholds[KSD_CLASS_COUNT];
    if (!ksd_thresholds_load(getenv("KILIX_SOUND_THRESHOLDS"), threshold, thresholds))
        return;

    (void)printf("%llu window%s\n", (unsigned long long)windows,
                 windows == 1u ? "" : "s");
    for (size_t i = 0u; i < KSD_CLASS_COUNT; i++) {
        if (peaks[i] < 0.01f) {
            continue;
        }
        (void)printf("  %-8s %.2f%s\n", ksd_label((int)i), (double)peaks[i],
                     peaks[i] >= thresholds[i] ? "  <- heard" : "");
        any = true;
    }
    if (!any) {
        (void)printf("  nothing at all\n");
    }
}

/* The strongest class, or -1 when the model said nothing worth naming. */
static int strongest(const float *peaks, float *score)
{
    int best = -1;

    *score = 0.0f;
    for (size_t i = 0u; i < KSD_CLASS_COUNT; i++) {
        if (peaks[i] > *score) {
            *score = peaks[i];
            best = (int)i;
        }
    }
    return best;
}

/* -------------------------------- commands ------------------------------- */

static int command_listen(const char *source, float threshold,
                          const char *render, int seconds)
{
    ksd_options options;
    ksd_listener *listener = NULL;
    char log_path[KSD_PATH_MAX] = "";
    char classify_log[KSD_PATH_MAX] = "";
    char title[256];
    uint64_t windows;
    int status;

    ksd_options_init(&options);
    options.min_score = threshold;
    if (ksd_paths_file(log_path, sizeof(log_path), "ffmpeg.log")) {
        options.log_path = log_path;
    }
    /* Both subprocesses muzzled for the duration: this one owns the
     * screen, and a single line from either would corrupt it. */
    if (ksd_paths_file(classify_log, sizeof(classify_log), "classify.log")) {
        options.classifier_log_path = classify_log;
    }
    if (!open_cli(&listener, source, &options)) {
        (void)fprintf(stderr, "kilix-listen: cannot start listening\n");
        return 1;
    }
    ksd_redact(source, title, sizeof(title));
    if (render != NULL) {
        /* One frame, no terminal: the only way to see what this draws on
         * a machine that cannot show it. */
        status = ksd_ui_render(listener, title, threshold, 960, 540,
                               seconds, render);
        if (status == 0) {
            (void)printf("%s\n", render);
        }
    } else {
        status = ksd_ui_run(listener, title, threshold);
    }
    windows = ksd_windows(listener);
    ksd_close(listener);
    if (windows == 0u) {
        /* Nothing was classified at all, and the reason is in a file the
         * operator has no reason to know about. */
        (void)fprintf(stderr,
                      "kilix-listen: nothing was heard at all; see %s and "
                      "%s\n", options.classifier_log_path ? classify_log : "(no classifier log)",
                      options.log_path ? log_path : "(no decoder log)");
    }
    return status;
}

static int command_scan(const char *source, float threshold, int seconds)
{
    float peaks[KSD_CLASS_COUNT];
    uint64_t windows = 0u;
    char safe[256];

    ksd_redact(source, safe, sizeof(safe));
    (void)printf("listening to %s\n", safe);
    if (!sweep(source, threshold, seconds, true, peaks, &windows)) return 1;
    print_peaks(peaks, windows, threshold);
    return 0;
}

static int command_play(const char *path, double gain_db, float threshold)
{
    float peaks[KSD_CLASS_COUNT];
    uint64_t windows = 0u;

    char safe[KSD_PATH_MAX];
    ksd_redact(path, safe, sizeof(safe));
    if (access(path, R_OK) != 0) {
        (void)fprintf(stderr, "kilix-listen: cannot read %s\n", safe);
        return 1;
    }
    (void)printf("%s\n", safe);
    if (!sweep(path, threshold, 0, false, peaks, &windows)) return 1;
    print_peaks(peaks, windows, threshold);
    if (!ksd_play(path, gain_db)) {
        (void)fprintf(stderr,
                      "kilix-listen: nothing to play it with; install "
                      "pulseaudio-utils, ffmpeg or alsa-utils\n");
        return 1;
    }
    return 0;
}

/*
 * Play a clip, ask, and write down the answer.
 *
 * The whole point of the program.  A model's confidence is not evidence
 * until somebody has listened to the thing it was confident about, and
 * the only way that ever happens is if it takes one keypress.
 */
static int command_audition(char **paths, int count, double gain_db,
                            float threshold, const char *note)
{
    ksd_listener *listener = NULL;
    size_t judged = 0u;
    int status = 0;

    for (int i = 0; i < count; i++) {
        float peaks[KSD_CLASS_COUNT];
        uint64_t windows = 0u;
        int best;
        float score = 0.0f;
        bool decided = false;

        char safe[KSD_PATH_MAX];
        ksd_redact(paths[i], safe, sizeof(safe));
        if (access(paths[i], R_OK) != 0) {
            (void)fprintf(stderr, "kilix-listen: cannot read %s\n", safe);
            status = 1;
            continue;
        }
        (void)printf("\n[%d/%d] %s\n", i + 1, count, safe);
        /*
         * One classifier for the whole pile.  Reopening moves only the
         * audio leg, so four hundred clips load the model once rather
         * than four hundred times; if a clip breaks the listener, the
         * next one starts fresh.
         */
        if (listener != NULL && !ksd_reopen(listener, paths[i])) {
            ksd_close(listener);
            listener = NULL;
        }
        if (listener == NULL && !open_wide(&listener, paths[i], threshold)) {
            (void)fprintf(stderr, "kilix-listen: cannot start listening\n");
            return 1;
        }
        if (!sweep_with(listener, threshold, 0, false, peaks, &windows)) {
            const char *reason = ksd_error(listener);
            bool bad_clip = reason && (strncmp(reason, "audio ", 6) == 0 ||
                                       strcmp(reason, "the audio ended") == 0);
            ksd_close(listener);
            listener = NULL;
            if (!bad_clip) return 1;
            fprintf(stderr, "kilix-listen: skipping %s\n", safe);
            status = 1;
            continue;
        }
        print_peaks(peaks, windows, threshold);
        best = strongest(peaks, &score);
        if (best < 0) {
            (void)printf("  nothing to judge; skipping\n");
            continue;
        }
        while (!decided) {
            char answer[32];
            ksd_verdict verdict;

            if (!ksd_play(paths[i], gain_db)) {
                (void)fprintf(stderr, "kilix-listen: cannot play it\n");
                ksd_close(listener);
                return 1;
            }
            (void)printf("  was that %s?  [y]es [n]o [u]nclear [r]epeat "
                         "[s]kip [q]uit: ", ksd_label(best));
            (void)fflush(stdout);
            if (fgets(answer, sizeof(answer), stdin) == NULL) {
                ksd_close(listener);
                return status;
            }
            answer[strcspn(answer, "\r\n")] = '\0';
            if (answer[0] == 'r' || answer[0] == '\0') {
                continue;
            }
            if (answer[0] == 's') {
                break;
            }
            if (answer[0] == 'q') {
                (void)printf("%zu judged\n", judged);
                ksd_close(listener);
                return status;
            }
            if (!ksd_verdict_parse(answer, &verdict)) {
                (void)printf("  y, n, u, r, s or q\n");
                continue;
            }
            if (!ksd_label_add(paths[i], best, (double)score, verdict,
                               note)) {
                (void)fprintf(stderr, "kilix-listen: cannot write the "
                                      "label file\n");
                ksd_close(listener);
                return 1;
            }
            judged++;
            decided = true;
        }
    }
    (void)printf("\n%zu judged\n", judged);
    ksd_close(listener);
    return status;
}

static int command_label(int argc, char **argv)
{
    settings options;
    ksd_verdict verdict;
    const char *class_name = NULL;
    double score = 0.0;
    bool score_supplied = false;
    int class_id;
    int rest = 2;

    if (argc < 2 || !ksd_verdict_parse(argv[1], &verdict)) {
        return usage(stderr);
    }
    char safe[KSD_PATH_MAX];
    ksd_redact(argv[0], safe, sizeof(safe));
    settings_init(&options);
    /* --class and --score are pulled out here because they only make
     * sense for this command. */
    for (int i = 2; i < argc; i++) {
        if (strcmp(argv[i], "--class") == 0 && i + 1 < argc) {
            class_name = argv[++i];
            rest = i + 1;
        } else if (strcmp(argv[i], "--score") == 0 && i + 1 < argc) {
            const char *value = argv[++i];
            char *end;
            errno = 0;
            score = strtod(value, &end);
            if (end == value || *end || errno || !isfinite(score) || score < 0 || score > 1) {
                fprintf(stderr, "kilix-listen: --score must be a finite value between 0 and 1\n");
                return 2;
            }
            score_supplied = true;
            rest = i + 1;
        } else {
            break;
        }
    }
    if (!parse(&options, argc, argv, rest)) {
        return usage(stderr);
    }
    if (class_name != NULL) {
        class_id = ksd_class_from_name(class_name);
        if (class_id < 0) {
            (void)fprintf(stderr, "kilix-listen: no class called '%s'\n",
                          class_name);
            return 1;
        }
    } else {
        /* No class given: ask the model what this file is, so a label can
         * be recorded without the operator having to remember. */
        float peaks[KSD_CLASS_COUNT];
        uint64_t windows = 0u;
        float best = 0.0f;

        if (!sweep(argv[0], 0.0f, 0, false, peaks, &windows)) return 1;
        class_id = strongest(peaks, &best);
        if (class_id < 0) {
            (void)fprintf(stderr,
                          "kilix-listen: the model heard nothing in %s; say "
                          "--class NAME\n", safe);
            return 1;
        }
        if (!score_supplied) {
            score = (double)best;
        }
    }
    if (!ksd_label_add(argv[0], class_id, score, verdict, options.note)) {
        (void)fprintf(stderr, "kilix-listen: cannot write the label file\n");
        return 1;
    }
    (void)printf("%s: %s %s\n", safe, ksd_label(class_id),
                 ksd_verdict_name(verdict));
    return 0;
}

static int command_report(void)
{
    ksd_tally per_class[KSD_CLASS_COUNT];
    ksd_tally total;
    char labels[KSD_PATH_MAX];

    if (!ksd_label_tally(per_class, &total)) {
        (void)fprintf(stderr, "kilix-listen: cannot read the label file\n");
        return 1;
    }
    if (ksd_paths_file(labels, sizeof(labels), "labels.csv")) {
        (void)printf("%s\n", labels);
    }
    if (total.yes + total.no + total.unclear == 0u) {
        (void)printf("nothing judged yet; `kilix-listen audition <file>...`\n");
        return 0;
    }
    (void)printf("%-8s %5s %5s %8s %s\n", "CLASS", "YES", "NO", "UNCLEAR",
                 "PRECISION");
    for (size_t i = 0u; i < KSD_CLASS_COUNT; i++) {
        const ksd_tally *tally = &per_class[i];
        const size_t decided = tally->yes + tally->no;
        char precision[32];

        if (tally->yes + tally->no + tally->unclear == 0u) {
            continue;
        }
        if (decided > 0u) {
            (void)snprintf(precision, sizeof(precision), "%.0f%% of %zu",
                           100.0 * (double)tally->yes / (double)decided,
                           decided);
        } else {
            (void)snprintf(precision, sizeof(precision), "-");
        }
        (void)printf("%-8s %5zu %5zu %8zu %s\n", ksd_label((int)i),
                     tally->yes, tally->no, tally->unclear, precision);
    }
    {
        const size_t decided = total.yes + total.no;

        (void)printf("\n%zu judged", total.yes + total.no + total.unclear);
        if (decided > 0u) {
            (void)printf(", %.0f%% of the %zu decidable ones were right",
                         100.0 * (double)total.yes / (double)decided,
                         decided);
        }
        (void)printf("\n");
    }
    return 0;
}

static int command_model(bool check)
{
    char tool[KSD_PATH_MAX];
    pid_t child;
    int status = 0;

    ksd_bundled_tool(FETCH_TOOL, tool, sizeof(tool));
    child = fork();
    if (child < 0) {
        return 1;
    }
    if (child == 0) {
        if (check) {
            (void)execlp(tool, tool, "--check", (char *)NULL);
        } else {
            (void)execlp(tool, tool, (char *)NULL);
        }
        _exit(127);
    }
    if (waitpid(child, &status, 0) != child) {
        return 1;
    }
    if (WIFEXITED(status) && WEXITSTATUS(status) == 127) {
        (void)fprintf(stderr, "kilix-listen: cannot find %s\n", FETCH_TOOL);
        return 1;
    }
    return WIFEXITED(status) ? WEXITSTATUS(status) : 1;
}

static int command_classes(void)
{
    static const char *const WHY[KSD_CLASS_COUNT] = {
        "somebody is here and talking",
        "somebody is here and upset",
        "an animal, or a warning about one",
        "a window or a bottle, at an hour when neither should break",
        "a smoke detector, a car alarm, a clock",
        "an emergency vehicle nearby",
        "the one nobody wants and everybody wants recorded",
        "an engine, arriving or leaving",
        "the door, before anyone rings"
    };

    for (int i = 0; i < (int)KSD_CLASS_COUNT; i++) {
        (void)printf("%d %-8s %s\n", i, ksd_label(i), WHY[i]);
    }
    (void)printf("\nWhat each one is made of in the model's own ontology:\n"
                 "  kilix-listen-classify --list-classes\n");
    return 0;
}

/* ------------------------------- selftest -------------------------------- */

#define TEST(name, condition)                                                 \
    do {                                                                      \
        const bool passed = (condition);                                      \
        (void)printf("%s %s\n", passed ? "ok" : "not ok", (name));            \
        if (!passed) {                                                        \
            return 1;                                                         \
        }                                                                     \
    } while (false)

static int selftest(void)
{
    char home[KSD_PATH_MAX];
    char safe[256];
    ksd_tally per_class[KSD_CLASS_COUNT];
    ksd_tally total;
    ksd_verdict verdict;

    /* Into a scratch home, because a selftest that writes into somebody's
     * ground truth is a selftest that corrupts the only thing here worth
     * keeping. */
    (void)snprintf(home, sizeof(home), "/tmp/kilix-listen-selftest-%ld",
                   (long)getpid());
    TEST("a scratch home can be set", setenv("KILIX_SOUND_HOME", home, 1) == 0);
    TEST("it resolves", ksd_paths_home(home, sizeof(home)));

    TEST("classes round-trip",
         ksd_class_from_name("dog") == KSD_DOG &&
             strcmp(ksd_label(KSD_GUNSHOT), "gunshot") == 0 &&
             ksd_class_from_name("nonsense") < 0 &&
             ksd_label(KSD_CLASS_COUNT) == NULL && ksd_label(-1) == NULL);

    ksd_redact("rtsp://someone:secret@192.0.2.10/stream1", safe, sizeof(safe));
    TEST("a url is redacted", strstr(safe, "secret") == NULL &&
                                  strstr(safe, "someone") == NULL &&
                                  strstr(safe, "192.0.2.10") != NULL);
    ksd_redact("rtsp://192.0.2.10/stream1?token=secret", safe, sizeof(safe));
    TEST("a query token is redacted", strstr(safe, "secret") == NULL &&
                                          strstr(safe, "192.0.2.10/stream1") != NULL);
    ksd_redact("/tmp/a file.wav", safe, sizeof(safe));
    TEST("a path is left alone", strcmp(safe, "/tmp/a file.wav") == 0);

    TEST("verdicts parse",
         ksd_verdict_parse("y", &verdict) && verdict == KSD_VERDICT_YES &&
             ksd_verdict_parse("no", &verdict) && verdict == KSD_VERDICT_NO &&
             ksd_verdict_parse("?", &verdict) &&
             verdict == KSD_VERDICT_UNCLEAR &&
             !ksd_verdict_parse("maybe", &verdict));

    TEST("an empty tally is not an error",
         ksd_label_tally(per_class, &total) &&
             total.yes + total.no + total.unclear == 0u);
    TEST("a label can be recorded",
         ksd_label_add("/tmp/example.wav", KSD_DOG, 0.74,
                       KSD_VERDICT_YES, "a note, with a comma"));
    TEST("and another",
         ksd_label_add("/tmp/example2.wav", KSD_DOG, 0.51,
                       KSD_VERDICT_NO, NULL));
    TEST("they tally",
         ksd_label_tally(per_class, &total) && total.yes == 1u &&
             total.no == 1u && per_class[KSD_DOG].yes == 1u &&
             per_class[KSD_DOG].no == 1u && per_class[KSD_SPEECH].yes == 0u);

    TEST("a listener refuses nonsense",
         !ksd_open(NULL, "mic", NULL) && !ksd_open((ksd_listener **)&safe,
                                                   NULL, NULL));
    TEST("and reports nothing before it has heard anything",
         ksd_error(NULL) == NULL && ksd_windows(NULL) == 0u &&
             ksd_samples(NULL) == NULL && ksd_scores(NULL) == NULL);

    {
        char labels[KSD_PATH_MAX];

        if (ksd_paths_file(labels, sizeof(labels), "labels.csv")) {
            (void)remove(labels);
        }
        (void)rmdir(home);
    }
    (void)printf("selftest passed\n");
    return 0;
}

int main(int argc, char **argv)
{
    settings options;
    const char *command;

    if (argc < 2) {
        return usage(stderr);
    }
    command = argv[1];
    if (strcmp(command, "--help") == 0 || strcmp(command, "-h") == 0 ||
        strcmp(command, "help") == 0) {
        (void)usage(stdout);
        return 0;
    }
    if (strcmp(command, "--selftest") == 0) {
        return selftest();
    }
    settings_init(&options);

    if (strcmp(command, "listen") == 0) {
        if (argc < 3 || !parse(&options, argc, argv, 3)) {
            return usage(stderr);
        }
        return command_listen(argv[2], options.threshold, options.render,
                              options.seconds);
    }
    if (strcmp(command, "scan") == 0) {
        if (argc < 3 || !parse(&options, argc, argv, 3)) {
            return usage(stderr);
        }
        return command_scan(argv[2], options.threshold, options.seconds);
    }
    if (strcmp(command, "play") == 0) {
        if (argc < 3 || !parse(&options, argc, argv, 3)) {
            return usage(stderr);
        }
        return command_play(argv[2], options.gain_db, options.threshold);
    }
    if (strcmp(command, "audition") == 0) {
        int last = argc;

        if (argc < 3) {
            return usage(stderr);
        }
        /* Files first, flags after: `audition *.wav --gain 12`. */
        for (int i = 2; i < argc; i++) {
            if (argv[i][0] == '-') {
                last = i;
                break;
            }
        }
        if (!parse(&options, argc, argv, last)) {
            return usage(stderr);
        }
        return command_audition(&argv[2], last - 2, options.gain_db,
                                options.threshold, options.note);
    }
    if (strcmp(command, "label") == 0) {
        return command_label(argc - 2, argv + 2);
    }
    if (strcmp(command, "report") == 0) {
        return command_report();
    }
    if (strcmp(command, "model") == 0) {
        if (!parse(&options, argc, argv, 2)) {
            return usage(stderr);
        }
        return command_model(options.check);
    }
    if (strcmp(command, "classes") == 0) {
        return command_classes();
    }
    return usage(stderr);
}
