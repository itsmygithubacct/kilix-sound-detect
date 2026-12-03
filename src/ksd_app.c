#include "ksd_app.h"

#include <fcntl.h>
#include <errno.h>
#include <signal.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/file.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

/* ---------------------------------- paths -------------------------------- */

static bool ensure_directory(char *path)
{
    if (mkdir(path, 0700) == 0) return true;
    struct stat info;
    return errno == EEXIST && stat(path, &info) == 0 && S_ISDIR(info.st_mode);
}

bool ksd_paths_home(char *out, size_t size)
{
    const char *override_home = getenv("KILIX_SOUND_HOME");
    const char *base;

    if (out == NULL || size == 0u) {
        return false;
    }
    int length;
    if (override_home != NULL && override_home[0] != '\0') {
        length = snprintf(out, size, "%s", override_home);
    } else {
        base = getenv("XDG_DATA_HOME");
        if (base != NULL && base[0] != '\0') {
            length = snprintf(out, size, "%s/gpu_terminal/kilix-sound-detect", base);
        } else {
            const char *home = getenv("HOME");

            if (home == NULL || home[0] == '\0') {
                return false;
            }
            length = snprintf(out, size, "%s/.local/gpu_terminal/kilix-sound-detect", home);
        }
    }
    if (length <= 0 || (size_t)length >= size) return false;
    for (char *p = out + 1; *p; p++) {
        if (*p != '/' || p[-1] == '/') continue;
        *p = '\0';
        bool ok = ensure_directory(out);
        *p = '/';
        if (!ok) return false;
    }
    return ensure_directory(out);
}

bool ksd_paths_file(char *out, size_t size, const char *name)
{
    char home[KSD_PATH_MAX];

    if (out == NULL || name == NULL || !ksd_paths_home(home, sizeof(home))) {
        return false;
    }
    int length = snprintf(out, size, "%s/%s", home, name);
    return length > 0 && (size_t)length < size;
}

/* --------------------------------- safety -------------------------------- */

void ksd_redact(const char *source, char *out, size_t size)
{
    const char *at;
    const char *scheme_end;

    if (out == NULL || size == 0u) {
        return;
    }
    if (source == NULL) {
        out[0] = '\0';
        return;
    }
    scheme_end = strstr(source, "://");
    if (scheme_end == NULL) {
        (void)snprintf(out, size, "%s", source);
        return;
    }
    /* Everything between the scheme and the last @ is the credential. */
    at = strrchr(source, '@');
    const bool login = at != NULL && at > scheme_end;
    const char *rest = login ? at + 1 : scheme_end + 3;
    /* A query is where cameras put access tokens instead. */
    const char *query = strchr(rest, '?');
    (void)snprintf(out, size, "%.*s://%s%.*s%s",
                   (int)(scheme_end - source), source, login ? "***@" : "",
                   (int)(query != NULL ? (size_t)(query - rest) : strlen(rest)),
                   rest, query != NULL ? "?***" : "");
}

/* -------------------------------- playback ------------------------------- */

static bool have(const char *name)
{
    char path[KSD_PATH_MAX];
    const char *search = getenv("PATH");
    const char *at;

    if (search == NULL) {
        return false;
    }
    at = search;
    while (*at != '\0') {
        const char *colon = strchr(at, ':');
        const size_t length = colon != NULL ? (size_t)(colon - at)
                                            : strlen(at);

        if (length > 0u && length < sizeof(path) - strlen(name) - 2u) {
            (void)snprintf(path, sizeof(path), "%.*s/%s", (int)length, at,
                           name);
            if (access(path, X_OK) == 0) {
                return true;
            }
        }
        if (colon == NULL) {
            break;
        }
        at = colon + 1;
    }
    return false;
}

static bool run(char *const argv[])
{
    pid_t child = fork();
    int status = 0;

    if (child < 0) {
        return false;
    }
    if (child == 0) {
        const int null_fd = open("/dev/null", O_WRONLY);

        if (null_fd >= 0) {
            (void)dup2(null_fd, STDERR_FILENO);
            (void)dup2(null_fd, STDOUT_FILENO);
            (void)close(null_fd);
        }
        (void)signal(SIGPIPE, SIG_DFL);
        (void)execvp(argv[0], argv);
        _exit(127);
    }
    if (waitpid(child, &status, 0) != child) {
        return false;
    }
    return WIFEXITED(status) && WEXITSTATUS(status) == 0;
}

bool ksd_play(const char *path, double gain_db)
{
    char amplified[KSD_PATH_MAX];
    const char *target = path;
    bool made_copy = false;
    bool ok;

    if (path == NULL || access(path, R_OK) != 0) {
        return false;
    }
    if (gain_db > 0.0) {
        char filter[64];
        char *argv[] = {(char *)"ffmpeg", (char *)"-hide_banner",
                        (char *)"-loglevel", (char *)"error",
                        (char *)"-nostdin", (char *)"-y", (char *)"-i",
                        (char *)path, (char *)"-af", filter,
                        (char *)"-ar", (char *)"22050", (char *)"-f", (char *)"wav", amplified, NULL};

        /* A limiter after the gain, or a clip that was already loud
         * arrives as a burst of distortion and tells the listener
         * nothing. */
        (void)snprintf(filter, sizeof(filter),
                       "highpass=f=60,volume=%.1fdB,alimiter", gain_db);
        if (ksd_paths_file(amplified, sizeof(amplified), "audition-XXXXXX")) {
            int fd = mkstemp(amplified);
            if (fd >= 0) {
                close(fd);
                if (run(argv)) {
                    target = amplified;
                    made_copy = true;
                } else {
                    unlink(amplified);
                }
            }
        }
    }
    if (have("paplay")) {
        char *argv[] = {(char *)"paplay", (char *)target, NULL};

        ok = run(argv);
    } else if (have("ffplay")) {
        char *argv[] = {(char *)"ffplay", (char *)"-nodisp",
                        (char *)"-autoexit", (char *)"-loglevel",
                        (char *)"error", (char *)target, NULL};

        ok = run(argv);
    } else if (have("aplay")) {
        char *argv[] = {(char *)"aplay", (char *)"-q", (char *)target, NULL};

        ok = run(argv);
    } else {
        ok = false;
    }
    if (made_copy) {
        (void)remove(amplified);
    }
    return ok;
}

/* --------------------------------- labels -------------------------------- */

static const char *const VERDICTS[] = {"yes", "no", "unclear"};

const char *ksd_verdict_name(ksd_verdict verdict)
{
    if ((int)verdict < 0 || (size_t)verdict >= sizeof(VERDICTS) /
                                                   sizeof(VERDICTS[0])) {
        return "?";
    }
    return VERDICTS[verdict];
}

bool ksd_verdict_parse(const char *text, ksd_verdict *out)
{
    if (text == NULL || out == NULL) {
        return false;
    }
    if (strcmp(text, "yes") == 0 || strcmp(text, "y") == 0) {
        *out = KSD_VERDICT_YES;
        return true;
    }
    if (strcmp(text, "no") == 0 || strcmp(text, "n") == 0) {
        *out = KSD_VERDICT_NO;
        return true;
    }
    if (strcmp(text, "unclear") == 0 || strcmp(text, "u") == 0 ||
        strcmp(text, "?") == 0) {
        *out = KSD_VERDICT_UNCLEAR;
        return true;
    }
    return false;
}

static bool csv_string(FILE *file, const char *text)
{
    if (fputc('"', file) == EOF) return false;
    for (; *text; text++) {
        if (*text == '"' && fputc('"', file) == EOF) return false;
        if (fputc(*text, file) == EOF) return false;
    }
    return fputc('"', file) != EOF;
}

bool ksd_label_add(
    const char *path, int class_id, double score, ksd_verdict verdict,
    const char *note)
{
    char labels[KSD_PATH_MAX];
    const char *label = ksd_label(class_id);
    FILE *file;
    const time_t now = time(NULL);
    struct tm parts;
    char when[32];

    if (!isfinite(score) || score < 0 || score > 1 || path == NULL ||
        !ksd_paths_file(labels, sizeof(labels),
                                        "labels.csv")) {
        return false;
    }
    if (gmtime_r(&now, &parts) == NULL) {
        return false;
    }
    (void)strftime(when, sizeof(when), "%Y-%m-%dT%H:%M:%SZ", &parts);

    int fd = open(labels, O_CREAT | O_APPEND | O_WRONLY, 0600);
    if (fd < 0) return false;
    file = fdopen(fd, "a");
    if (file == NULL) { close(fd); return false; }
    struct stat info;
    size_t capacity = strlen(path) + sizeof("***");
    char *safe = malloc(capacity);
    bool ok = safe && flock(fd, LOCK_EX) == 0 && fstat(fd, &info) == 0;
    if (ok) {
        ksd_redact(path, safe, capacity);
        ok = (info.st_size || fputs("when,file,class,score,verdict,note\n", file) >= 0)
             && csv_string(file, when) && fputc(',', file) != EOF && csv_string(file, safe)
             && fprintf(file, ",%s,%.4f,%s,", label ? label : "?", score,
                        ksd_verdict_name(verdict)) >= 0
             && csv_string(file, note ? note : "") && fputc('\n', file) != EOF;
    }
    free(safe);
    return fclose(file) == 0 && ok;
}

/* New rows have a quoted timestamp. Legacy writers always emitted a
 * bare timestamp, so literal quote characters in old paths stay literal.
 * Only the class and verdict need storage, regardless of the clip size. */
static bool read_label(FILE *file, int *class_id, ksd_verdict *verdict)
{
    char name[32] = "", answer[32] = "";
    size_t field = 0, length = 0;
    int c = fgetc(file);
    if (c == EOF) return false;
    bool csv = c == '"', quoted = false, at_start = true, valid = true;
    for (; c != EOF; c = fgetc(file)) {
        if (csv && c == '"' && (at_start || quoted)) {
            if (!quoted) { quoted = true; at_start = false; continue; }
            int next = fgetc(file);
            if (next != '"') {
                quoted = false;
                if (next != EOF) ungetc(next, file);
                continue;
            }
        }
        if (!quoted && c == '\n') break;
        if (!quoted && c == ',') { field++; length = 0; at_start = true; continue; }
        at_start = false;
        char *value = field == 2 ? name : field == 4 ? answer : NULL;
        if (value) {
            if (length + 1 >= sizeof(name)) valid = false;
            else { value[length++] = (char)c; value[length] = '\0'; }
        }
    }
    *class_id = valid && !quoted && field >= 4 && ksd_verdict_parse(answer, verdict)
        ? ksd_class_from_name(name) : -1;
    return true;
}

bool ksd_label_tally(ksd_tally *per_class, ksd_tally *total)
{
    char labels[KSD_PATH_MAX];
    FILE *file;

    if (per_class == NULL || total == NULL) {
        return false;
    }
    (void)memset(per_class, 0, sizeof(*per_class) * KSD_CLASS_COUNT);
    (void)memset(total, 0, sizeof(*total));
    if (!ksd_paths_file(labels, sizeof(labels), "labels.csv")) {
        return false;
    }
    file = fopen(labels, "r");
    if (file == NULL) {
        return errno == ENOENT;
    }
    int class_id;
    ksd_verdict verdict;
    while (read_label(file, &class_id, &verdict)) {
        ksd_tally *bucket;
        if (class_id < 0) continue;
        bucket = &per_class[class_id];
        switch (verdict) {
        case KSD_VERDICT_YES: bucket->yes++; total->yes++; break;
        case KSD_VERDICT_NO: bucket->no++; total->no++; break;
        default: bucket->unclear++; total->unclear++; break;
        }
    }
    bool complete = !ferror(file);
    return fclose(file) == 0 && complete;
}
