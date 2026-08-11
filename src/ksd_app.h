#ifndef KSD_APP_H
#define KSD_APP_H

/*
 * The parts of the command that are not the library: where its files
 * live, how it plays a clip, and how it remembers what a person said
 * about one.
 */

#include "kilix_sound_detect.h"

#include <stdbool.h>
#include <stddef.h>

#define KSD_PATH_MAX 1024

/* ---------------------------------- paths -------------------------------- */

/*
 * The data directory, created 0700 if missing.
 *
 * `KILIX_SOUND_HOME` overrides it; otherwise it is under the usual
 * gpu_terminal root.  Nothing this program writes belongs in a work tree.
 */
bool ksd_paths_home(char *out, size_t size);
bool ksd_paths_file(char *out, size_t size, const char *name);

/* --------------------------------- safety -------------------------------- */

/*
 * A source, safe to print.
 *
 * An RTSP url carries `user:password@` and this program is full of places
 * that would happily show one - a title bar, an error, a label file.  The
 * only way to honour that is for nothing to print a source without going
 * through here first.
 */
void ksd_redact(const char *source, char *out, size_t size);

/* -------------------------------- playback ------------------------------- */

/*
 * Play a file and wait for it to finish.
 *
 * Whichever of paplay, ffplay or aplay is installed; ffplay is only a
 * fallback because it wants a window unless told otherwise, and a
 * reviewer auditioning fifty clips does not want fifty windows.
 *
 * `gain_db` amplifies, because camera audio is quiet and a clip nobody
 * can hear is a clip nobody can judge.  0 plays it as recorded.
 */
bool ksd_play(const char *path, double gain_db);

/* --------------------------------- labels -------------------------------- */

typedef enum ksd_verdict {
    KSD_VERDICT_YES = 0,   /* the model was right */
    KSD_VERDICT_NO,        /* it was not */
    KSD_VERDICT_UNCLEAR    /* a person could not tell either */
} ksd_verdict;

const char *ksd_verdict_name(ksd_verdict verdict);
bool ksd_verdict_parse(const char *text, ksd_verdict *out);

/*
 * Record what a person made of one clip.
 *
 * Appended to a csv, one line per judgement, never rewritten: ground
 * truth accumulates and the thing that makes it worth anything is that
 * nothing edits it afterwards.
 */
bool ksd_label_add(
    const char *path, int class_id, double score, ksd_verdict verdict,
    const char *note);

typedef struct ksd_tally {
    size_t yes;
    size_t no;
    size_t unclear;
} ksd_tally;

/*
 * Count the judgements, per class and in total.
 *
 * `per_class` receives KSD_CLASS_COUNT entries.  Returns false only when
 * the file cannot be read - an empty tally is a perfectly good answer and
 * means nobody has labelled anything yet.
 */
bool ksd_label_tally(ksd_tally *per_class, ksd_tally *total);

#endif /* KSD_APP_H */
