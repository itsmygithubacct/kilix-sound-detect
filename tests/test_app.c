/*
 * The parts around the library: redaction, and the ground-truth file.
 *
 * The label file is the only thing here that cannot be regenerated - a
 * model can be refetched and a recording re-scanned, but nobody is going
 * to listen to four hundred clips twice.  So it gets the careful tests.
 */

#include "ksd_app.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define CHECK(condition)                                                      \
    do {                                                                      \
        if (!(condition)) {                                                   \
            (void)fprintf(stderr, "%s:%d: check failed: %s\n",                \
                          __FILE__, __LINE__, #condition);                    \
            return false;                                                     \
        }                                                                     \
    } while (false)

static char scratch[KSD_PATH_MAX];

static bool fresh(void)
{
    char labels[KSD_PATH_MAX];

    if (!ksd_paths_file(labels, sizeof(labels), "labels.csv")) {
        return false;
    }
    (void)remove(labels);
    return true;
}

static bool test_a_url_is_never_printed_whole(void)
{
    char safe[256];

    ksd_redact("rtsp://someone:hunter2@192.0.2.10:554/Streaming/1", safe,
               sizeof(safe));
    CHECK(strstr(safe, "hunter2") == NULL);
    CHECK(strstr(safe, "someone") == NULL);
    /* The host survives, because an operator has to be able to tell which
     * camera an error is about. */
    CHECK(strstr(safe, "192.0.2.10") != NULL);
    CHECK(strncmp(safe, "rtsp://", 7) == 0);

    /* A url with no credential is left exactly as it is. */
    ksd_redact("rtsp://192.0.2.10/stream", safe, sizeof(safe));
    CHECK(strcmp(safe, "rtsp://192.0.2.10/stream") == 0);
    /* And so is a path, even one with an @ in it. */
    ksd_redact("/tmp/clip@2x.wav", safe, sizeof(safe));
    CHECK(strcmp(safe, "/tmp/clip@2x.wav") == 0);
    ksd_redact(NULL, safe, sizeof(safe));
    CHECK(safe[0] == '\0');
    ksd_redact("mic", safe, sizeof(safe));
    CHECK(strcmp(safe, "mic") == 0);
    return true;
}

static bool test_verdicts(void)
{
    ksd_verdict verdict;

    CHECK(ksd_verdict_parse("yes", &verdict) && verdict == KSD_VERDICT_YES);
    CHECK(ksd_verdict_parse("y", &verdict) && verdict == KSD_VERDICT_YES);
    CHECK(ksd_verdict_parse("no", &verdict) && verdict == KSD_VERDICT_NO);
    CHECK(ksd_verdict_parse("n", &verdict) && verdict == KSD_VERDICT_NO);
    CHECK(ksd_verdict_parse("unclear", &verdict) &&
          verdict == KSD_VERDICT_UNCLEAR);
    CHECK(ksd_verdict_parse("?", &verdict) &&
          verdict == KSD_VERDICT_UNCLEAR);
    CHECK(!ksd_verdict_parse("probably", &verdict));
    CHECK(!ksd_verdict_parse(NULL, &verdict));
    CHECK(strcmp(ksd_verdict_name(KSD_VERDICT_NO), "no") == 0);
    return true;
}

static bool test_labels_accumulate(void)
{
    ksd_tally per_class[KSD_CLASS_COUNT];
    ksd_tally total;

    CHECK(fresh());
    CHECK(ksd_label_tally(per_class, &total));
    CHECK(total.yes == 0u && total.no == 0u && total.unclear == 0u);

    CHECK(ksd_label_add("/tmp/a.wav", KSD_DOG, 0.74, KSD_VERDICT_YES, NULL));
    CHECK(ksd_label_add("/tmp/b.wav", KSD_DOG, 0.55, KSD_VERDICT_NO, NULL));
    CHECK(ksd_label_add("/tmp/c.wav", KSD_SPEECH, 0.99, KSD_VERDICT_YES,
                        NULL));
    CHECK(ksd_label_add("/tmp/d.wav", KSD_SPEECH, 0.33, KSD_VERDICT_UNCLEAR,
                        NULL));

    CHECK(ksd_label_tally(per_class, &total));
    CHECK(total.yes == 2u && total.no == 1u && total.unclear == 1u);
    CHECK(per_class[KSD_DOG].yes == 1u && per_class[KSD_DOG].no == 1u);
    CHECK(per_class[KSD_SPEECH].yes == 1u &&
          per_class[KSD_SPEECH].unclear == 1u);
    CHECK(per_class[KSD_GLASS].yes == 0u);

    /* Judging the same clip twice keeps both: this is an append-only
     * record of what somebody said, not a set of current opinions. */
    CHECK(ksd_label_add("/tmp/a.wav", KSD_DOG, 0.74, KSD_VERDICT_NO, NULL));
    CHECK(ksd_label_tally(per_class, &total));
    CHECK(total.no == 2u);
    return true;
}

/*
 * A note is prose and the file is csv, so the two have to be kept apart.
 * The failure this prevents is a comma in a note shifting every later
 * column, which turns a tally into fiction rather than into an error.
 */
static bool test_a_note_cannot_break_the_file(void)
{
    ksd_tally per_class[KSD_CLASS_COUNT];
    ksd_tally total;

    CHECK(fresh());
    CHECK(ksd_label_add("/tmp/x.wav", KSD_GLASS, 0.6, KSD_VERDICT_YES,
                        "a bottle, dropped, twice\nand a newline"));
    CHECK(ksd_label_tally(per_class, &total));
    CHECK(total.yes == 1u);
    CHECK(per_class[KSD_GLASS].yes == 1u);
    {
        char labels[KSD_PATH_MAX];
        char line[512];
        FILE *file;
        size_t lines = 0u;

        CHECK(ksd_paths_file(labels, sizeof(labels), "labels.csv"));
        file = fopen(labels, "r");
        CHECK(file != NULL);
        while (fgets(line, sizeof(line), file) != NULL) {
            lines++;
        }
        (void)fclose(file);
        /* A header and exactly one record, however many commas and
         * newlines were in the note. */
        CHECK(lines == 2u);
    }
    return true;
}

static bool test_the_home_is_private(void)
{
    char home[KSD_PATH_MAX];
    char file[KSD_PATH_MAX];

    CHECK(ksd_paths_home(home, sizeof(home)));
    CHECK(strcmp(home, scratch) == 0);
    CHECK(ksd_paths_file(file, sizeof(file), "labels.csv"));
    CHECK(strncmp(file, home, strlen(home)) == 0);
    CHECK(!ksd_paths_file(NULL, 0u, "x"));
    CHECK(!ksd_paths_home(NULL, 0u));
    return true;
}

int main(void)
{
    const struct {
        const char *name;
        bool (*function)(void);
    } tests[] = {
        {"a url is never printed whole",
         test_a_url_is_never_printed_whole},
        {"verdicts", test_verdicts},
        {"labels accumulate", test_labels_accumulate},
        {"a note cannot break the file",
         test_a_note_cannot_break_the_file},
        {"the home is private", test_the_home_is_private}
    };
    size_t passed = 0u;

    /* Never the operator's real one. */
    (void)snprintf(scratch, sizeof(scratch), "/tmp/kilix-listen-test-%ld",
                   (long)getpid());
    if (setenv("KILIX_SOUND_HOME", scratch, 1) != 0) {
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
    {
        char labels[KSD_PATH_MAX];

        if (ksd_paths_file(labels, sizeof(labels), "labels.csv")) {
            (void)remove(labels);
        }
        (void)rmdir(scratch);
    }
    (void)printf("%zu tests passed\n", passed);
    return 0;
}
