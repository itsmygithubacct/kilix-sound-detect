#include "ksd_app.h"

#include <fcntl.h>
#include <errno.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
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
    at = strrchr(source, '@');
    if (scheme_end == NULL || at == NULL || at < scheme_end) {
        (void)snprintf(out, size, "%s", source);
        return;
    }
    /* Everything between the scheme and the last @ is the credential. */
    (void)snprintf(out, size, "%.*s://***@%s",
                   (int)(scheme_end - source), source, at + 1);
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

/* Commas and newlines are structural in the file, so they are replaced
 * rather than escaped: a note is prose, and mangling one character of it
 * beats a format that needs a parser. */
static void sanitise(const char *text, char *out, size_t size)
{
    size_t written = 0u;

    if (text == NULL) {
        out[0] = '\0';
        return;
    }
    while (*text != '\0' && written + 1u < size) {
        const char c = *text++;

        out[written++] = (c == ',' || c == '\n' || c == '\r') ? ';' : c;
    }
    out[written] = '\0';
}

bool ksd_label_add(
    const char *path, int class_id, double score, ksd_verdict verdict,
    const char *note)
{
    char labels[KSD_PATH_MAX];
    char clean_note[256];
    char clean_path[KSD_PATH_MAX];
    const char *label = ksd_label(class_id);
    FILE *file;
    const time_t now = time(NULL);
    struct tm parts;
    char when[32];

    if (path == NULL || !ksd_paths_file(labels, sizeof(labels),
                                        "labels.csv")) {
        return false;
    }
    sanitise(note, clean_note, sizeof(clean_note));
    char safe_path[KSD_PATH_MAX];
    ksd_redact(path, safe_path, sizeof(safe_path));
    sanitise(safe_path, clean_path, sizeof(clean_path));
    if (gmtime_r(&now, &parts) == NULL) {
        return false;
    }
    (void)strftime(when, sizeof(when), "%Y-%m-%dT%H:%M:%SZ", &parts);

    int fd = open(labels, O_CREAT | O_APPEND | O_WRONLY, 0600);
    if (fd < 0) return false;
    file = fdopen(fd, "a");
    if (file == NULL) { close(fd); return false; }
    if (ftell(file) == 0) {
        (void)fprintf(file, "when,file,class,score,verdict,note\n");
    }
    (void)fprintf(file, "%s,%s,%s,%.4f,%s,%s\n", when, clean_path,
                  label != NULL ? label : "?", score,
                  ksd_verdict_name(verdict), clean_note);
    return fclose(file) == 0;
}

bool ksd_label_tally(ksd_tally *per_class, ksd_tally *total)
{
    char labels[KSD_PATH_MAX];
    char line[1024];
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
        return true;   /* nobody has labelled anything yet */
    }
    while (fgets(line, sizeof(line), file) != NULL) {
        char *fields[6];
        size_t count = 0u;
        char *at = line;
        int class_id;
        ksd_verdict verdict;
        ksd_tally *bucket;

        while (count < 6u) {
            char *comma = strchr(at, ',');

            fields[count++] = at;
            if (comma == NULL) {
                break;
            }
            *comma = '\0';
            at = comma + 1;
        }
        if (count < 5u || strcmp(fields[0], "when") == 0) {
            continue;
        }
        class_id = ksd_class_from_name(fields[2]);
        if (class_id < 0 || !ksd_verdict_parse(fields[4], &verdict)) {
            continue;
        }
        bucket = &per_class[class_id];
        switch (verdict) {
        case KSD_VERDICT_YES: bucket->yes++; total->yes++; break;
        case KSD_VERDICT_NO: bucket->no++; total->no++; break;
        default: bucket->unclear++; total->unclear++; break;
        }
    }
    (void)fclose(file);
    return true;
}
