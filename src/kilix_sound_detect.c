/*
 * Two subprocesses and a window.
 *
 * ffmpeg pulls audio and writes raw samples down a pipe; the classifier
 * reads a fixed window from us and writes a fixed reply back.  Both are
 * supervised the same way, and both dying is a degradation rather than a
 * fault: whatever is using this should keep working deaf rather than stop.
 */

#define _GNU_SOURCE
#include "kilix_sound_detect.h"

#include <errno.h>
#include <ctype.h>
#include <fcntl.h>
#include <float.h>
#include <limits.h>
#include <math.h>
#include <poll.h>
#include <signal.h>
#include <pthread.h>
#ifdef __linux__
#include <sys/syscall.h>
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#define ERROR_MAX 160

/*
 * Words allowed in the classifier command.  Enough for a virtualenv
 * python, the tool, a model path and a flag; longer is refused before the
 * fork rather than truncated, because a silently shortened command line
 * runs *something*, and working out which is nobody's afternoon.
 */
#define KSD_ARGV_MAX 15

/* The environment variable that says where inference runs.  A property of
 * the host, not of any one caller, which is why it is not an option. */
#define KSD_CLASSIFIER_ENV "KILIX_SOUND_CLASSIFIER"
#define KSD_CLASSIFIER_NAME "kilix-listen-classify"

struct ksd_listener {
    pid_t ffmpeg;
    pid_t classifier;
    int decoder_handle;
    int classifier_handle;
    int audio_fd;
    int to_child;
    int from_child;
    float thresholds[KSD_CLASS_COUNT];
    int timeout_ms;
    int64_t startup_until_ms;
    bool live_source;
    int64_t audio_deadline_ms;
    bool broken;
    /* Broken by the classifier rather than by the audio ending: a
     * listener like this cannot be pointed at another source, because
     * the pipe's framing can no longer be vouched for. */
    bool wedged;
    bool nonblocking;
    bool rtsp_manifest;
    /* Where ffmpeg's stderr goes, kept so ksd_reopen can spawn the next
     * ffmpeg the way the first one was spawned. */
    char log_path[1024];
    bool has_log;
    /* In the no-wait mode a window can be part-way down the pipe or a
     * reply part-way back when ksd_step returns; this is where either
     * one stands, and the deadline by which it must finish. */
    bool writing;
    bool awaiting;
    size_t write_offset;
    size_t reply_filled;
    int64_t deadline_ms;
    uint8_t reply[KSD_REPLY_BYTES];
    int16_t window[KSD_WINDOW];
    size_t filled;
    float scores[KSD_CLASS_COUNT];
    float level;
    uint64_t windows;
    uint64_t dropped;
    char error[ERROR_MAX];
};

static const char *const LABELS[KSD_CLASS_COUNT] = {
    "speech", "shout", "dog", "glass", "alarm", "siren", "gunshot",
    "vehicle", "knock"
};

const char *ksd_label(int class_id)
{
    if (class_id < 0 || class_id >= (int)KSD_CLASS_COUNT) {
        return NULL;
    }
    return LABELS[class_id];
}

int ksd_class_from_name(const char *name)
{
    if (name == NULL) {
        return -1;
    }
    for (int i = 0; i < (int)KSD_CLASS_COUNT; i++) {
        if (strcmp(LABELS[i], name) == 0) {
            return i;
        }
    }
    return -1;
}

static bool fail(ksd_listener *listener, const char *reason)
{
    if (listener != NULL) {
        (void)snprintf(listener->error, sizeof(listener->error), "%s",
                       reason);
        listener->broken = true;
    }
    return false;
}

/* The classifier itself is the problem: the error, plus the mark that
 * rules out pointing this listener at anything else. */
static bool fail_wedged(ksd_listener *listener, const char *reason)
{
    if (listener != NULL) {
        listener->wedged = true;
    }
    return fail(listener, reason);
}

const char *ksd_error(const ksd_listener *listener)
{
    if (listener == NULL || listener->error[0] == '\0') {
        return NULL;
    }
    return listener->error;
}

void ksd_options_init(ksd_options *options)
{
    if (options == NULL) {
        return;
    }
    (void)memset(options, 0, sizeof(*options));
    options->min_score = 0.5f;
    options->timeout_seconds = 5;
}

static char *trim(char *text)
{
    char *end;
    while (isspace((unsigned char)*text)) text++;
    end = text + strlen(text);
    while (end > text && isspace((unsigned char)end[-1])) *--end = '\0';
    return text;
}

bool ksd_thresholds_load(const char *path, float fallback,
                         float out[KSD_CLASS_COUNT])
{
    float values[KSD_CLASS_COUNT];
    bool seen[KSD_CLASS_COUNT] = {false};
    char *line = NULL;
    size_t capacity = 0u;
    ssize_t length;
    FILE *file = NULL;
    bool valid = true;
    if (out == NULL || !isfinite(fallback) || fallback < 0.0f || fallback > 1.0f) {
        errno = EINVAL;
        return false;
    }
    for (size_t i = 0u; i < KSD_CLASS_COUNT; i++) values[i] = fallback;
    if (path != NULL && path[0] != '\0') {
        file = fopen(path, "r");
        if (file == NULL) return false;
        while ((length = getline(&line, &capacity, file)) >= 0) {
            char *text;
            char *equal;
            char *end;
            int class_id;
            double parsed;
            float value;
            if (length > 255 || memchr(line, '\0', (size_t)length) != NULL) {
                valid = false;
                break;
            }
            text = trim(line);
            if (text[0] == '\0' || text[0] == '#') continue;
            equal = strchr(text, '=');
            if (equal == NULL) { valid = false; break; }
            *equal++ = '\0';
            class_id = ksd_class_from_name(trim(text));
            if (class_id < 0 || seen[class_id]) { valid = false; break; }
            equal = trim(equal);
            if (strspn(equal, "0123456789+-.eE") != strlen(equal)) {
                valid = false; break;
            }
            errno = 0;
            parsed = strtod(equal, &end);
            if (end == equal || errno != 0 || *trim(end) != '\0' ||
                !isfinite(parsed) || parsed < 0.0 || parsed > 1.0 ||
                (parsed > 0.0 && parsed < (double)FLT_MIN)) {
                valid = false;
                break;
            }
            value = (float)parsed;
            seen[class_id] = true;
            values[class_id] = value;
        }
        free(line);
        if (ferror(file)) valid = false;
        if (fclose(file) != 0) valid = false;
    }
    if (!valid) { errno = EINVAL; return false; }
    (void)memcpy(out, values, sizeof(values));
    return true;
}

float ksd_threshold(const ksd_listener *listener, int class_id)
{
    return listener != NULL && ksd_label(class_id) != NULL
               ? listener->thresholds[class_id] : -1.0f;
}

bool ksd_set_thresholds(ksd_listener *listener,
                        const float values[KSD_CLASS_COUNT])
{
    if (listener == NULL || values == NULL) return false;
    for (size_t i = 0u; i < KSD_CLASS_COUNT; i++) {
        if (!isfinite(values[i]) || values[i] < 0.0f || values[i] > 1.0f)
            return false;
    }
    (void)memcpy(listener->thresholds, values, sizeof(listener->thresholds));
    return true;
}

/* ------------------------- finding the classifier ------------------------ */

/*
 * Where the bundled tool is, preferring one that travels with this
 * program.
 *
 * `make install` puts it beside the binary, but a checkout run in place
 * has nothing on PATH at all.  Looking next to the executable, then in the
 * checkout's tools/, then falling back to a bare name means "no
 * classifier" comes to mean the model is missing rather than the script.
 */
void ksd_bundled_tool(const char *name, char *out, size_t size)
{
    char self[1024];
    ssize_t length;
    char *slash;
    struct stat info;
    char beside[1200];
    char in_tools[1200];

    (void)snprintf(out, size, "%s", name);
    length = readlink("/proc/self/exe", self, sizeof(self) - 1u);
    if (length <= 0) {
        return;
    }
    self[length] = '\0';
    slash = strrchr(self, '/');
    if (slash == NULL) {
        return;
    }
    *slash = '\0';
    (void)snprintf(beside, sizeof(beside), "%s/%s", self, name);
    (void)snprintf(in_tools, sizeof(in_tools), "%s/../tools/%s", self, name);
    if (stat(beside, &info) == 0 && S_ISREG(info.st_mode) &&
        access(beside, X_OK) == 0 && strlen(beside) < size) {
        (void)snprintf(out, size, "%s", beside);
    } else if (stat(in_tools, &info) == 0 && S_ISREG(info.st_mode) &&
               access(in_tools, X_OK) == 0 && strlen(in_tools) < size) {
        (void)snprintf(out, size, "%s", in_tools);
    }
}

/*
 * Split an environment variable into argv, in place in `storage`.
 *
 * Split on spaces with no quoting: a path containing a space needs a
 * wrapper script, which is a smaller surprise than half-implemented shell
 * quoting that works until it does not.
 */
static bool argv_from_env(const char *variable, char *storage,
                          size_t storage_size, const char **argv,
                          size_t capacity)
{
    const char *value = getenv(variable);
    size_t count = 0u;
    char *at;

    if (value == NULL || value[0] == '\0' || strlen(value) >= storage_size) {
        return false;
    }
    (void)snprintf(storage, storage_size, "%s", value);
    at = storage;
    while (*at != '\0') {
        while (*at == ' ' || *at == '\t') {
            at++;
        }
        if (*at == '\0') {
            break;
        }
        if (count + 1u >= capacity) {
            return false;
        }
        argv[count++] = at;
        while (*at != '\0' && *at != ' ' && *at != '\t') {
            at++;
        }
        if (*at != '\0') {
            *at++ = '\0';
        }
    }
    if (count == 0u) {
        return false;
    }
    argv[count] = NULL;
    return true;
}

/* ------------------------------ the sources ------------------------------ */

/*
 * How to say "the microphone" to ffmpeg.
 *
 * A file and an RTSP url are just `-i <thing>`; a capture device is not,
 * and making the caller know that would mean every caller knowing it.
 * `mic` is the spelling a person would guess.
 */
static bool source_is_microphone(const char *source, const char **device)
{
    if (strcmp(source, "mic") == 0 || strcmp(source, "pulse") == 0 ||
        strcmp(source, "default") == 0) {
        *device = "default";
        return true;
    }
    if (strncmp(source, "pulse:", 6) == 0 && source[6] != '\0') {
        *device = source + 6;
        return true;
    }
    return false;
}

/*
 * A pipe both ends of which close themselves across exec.
 *
 * Every fd here is plumbing between this process and one particular
 * child; none of them belong in any *other* child.  Without this, each
 * ffmpeg inherited the write end of its own classifier's stdin - so
 * closing it here could never say end-of-file - and a long-lived host
 * spawning subprocesses leaked every listener's pipes into all of them.
 * The dup2 onto stdin/stdout in the child clears the flag on the copy,
 * which is the one fd that is supposed to survive.
 */
static bool pipe_cloexec(int fds[2])
{
#ifdef __linux__
    if (pipe2(fds, O_CLOEXEC) != 0) {
#else
    if (pipe(fds) != 0) {
#endif
        return false;
    }
    for (int i = 0; i < 2; ++i) {
        if (fds[i] <= STDERR_FILENO) {
            int copy = fcntl(fds[i], F_DUPFD_CLOEXEC, STDERR_FILENO + 1);
            if (copy < 0) goto failed;
            close(fds[i]);
            fds[i] = copy;
        } else if (fcntl(fds[i], F_SETFD, FD_CLOEXEC) < 0) goto failed;
    }
    return true;
failed:
    close(fds[0]);
    close(fds[1]);
    return false;
}

static ssize_t write_request(int fd, const void *data, size_t size)
{
    sigset_t mask, original, pending;
    sigemptyset(&mask);
    sigaddset(&mask, SIGPIPE);
    int error = pthread_sigmask(SIG_BLOCK, &mask, &original);
    if (error) { errno = error; return -1; }
    sigpending(&pending);
    ssize_t written = write(fd, data, size);
    int saved = errno;
    if (written < 0 && saved == EPIPE && !sigismember(&pending, SIGPIPE)) {
        struct timespec zero = {0, 0};
        while (sigtimedwait(&mask, NULL, &zero) < 0 && errno == EINTR) {}
    }
    pthread_sigmask(SIG_SETMASK, &original, NULL);
    errno = saved;
    return written;
}

/* ffmpeg's concat demuxer accepts an input URL and per-input options
 * through a private file descriptor. Quote tokens using ffconcat syntax. */
static FILE *private_rtsp_input(const char *source)
{
    if (strpbrk(source, "\r\n") != NULL) return NULL;
    FILE *input = tmpfile();
    if (input == NULL) return NULL;
    if (fileno(input) <= STDERR_FILENO) {
        int fd = fcntl(fileno(input), F_DUPFD_CLOEXEC, STDERR_FILENO + 1);
        fclose(input);
        if (fd < 0) return NULL;
        input = fdopen(fd, "w+");
        if (!input) { close(fd); return NULL; }
    }
    if (fcntl(fileno(input), F_SETFD, FD_CLOEXEC) < 0) goto failed;
    if (fputs("ffconcat version 1.0\nfile '", input) == EOF) goto failed;
    for (const char *p = source; *p; p++) {
        if (*p == '\'') {
            if (fputs("'\\''", input) == EOF) goto failed;
        } else if (fputc(*p, input) == EOF) goto failed;
    }
    if (fputs("'\noption rtsp_transport tcp\n", input) == EOF ||
        fseek(input, 0, SEEK_SET) != 0) goto failed;
    return input;
failed:
    fclose(input);
    return NULL;
}

/* Hold the child at a private gate until its process handle is acquired.
 * A host SIGCHLD handler may collect it immediately after it starts. */
static pid_t fork_owned(int *handle)
{
    *handle = -1;
#if defined(SYS_pidfd_open) && defined(SYS_pidfd_send_signal)
    int gate[2];
    if (!pipe_cloexec(gate)) return -1;
    pid_t child = fork();
    if (child == 0) {
        char ok;
        ssize_t n;
        close(gate[1]);
        do { n = read(gate[0], &ok, 1); } while (n < 0 && errno == EINTR);
        close(gate[0]);
        if (n != 1) _exit(127);
        return 0;
    }
    close(gate[0]);
    if (child > 0) {
        int fd = (int)syscall(SYS_pidfd_open, child, 0);
        bool usable = fd >= 0;
        bool unsupported = !usable && (errno == ENOSYS || errno == EPERM);
        if (usable && fd <= STDERR_FILENO) {
            int copy = fcntl(fd, F_DUPFD_CLOEXEC, STDERR_FILENO + 1);
            close(fd);
            fd = copy;
            usable = fd >= 0;
        }
        if (usable) {
            /* Linux added P_PIDFD (idtype 3) one release after pidfd_open. */
            siginfo_t info = {0};
            int rc;
            do { rc = waitid((idtype_t)3, (id_t)fd, &info, WEXITED | WNOHANG | WNOWAIT); }
            while (rc < 0 && errno == EINTR);
            if (rc < 0) {
                unsupported = errno == EINVAL || errno == ENOSYS || errno == EPERM;
                usable = false;
                close(fd);
                fd = -1;
            }
        }
        ssize_t sent = -1;
        if (usable || unsupported) {
            do { sent = write_request(gate[1], "x", 1); } while (sent < 0 && errno == EINTR);
        }
        if (sent != 1) {
            close(gate[1]);
            if (fd >= 0) close(fd);
            while (waitpid(child, NULL, 0) < 0 && errno == EINTR) {}
            return -1;
        }
        *handle = fd;
    }
    close(gate[1]);
    return child;
#else
    return fork();
#endif
}

static pid_t spawn_ffmpeg(const char *source, const char *log_path,
                          bool rtsp_manifest, int *out_fd, int *child_handle)
{
    int pipes[2];
    pid_t child;

    if (!pipe_cloexec(pipes)) {
        return -1;
    }
    FILE *input = NULL;
    /* A login or a query-string token: either is a credential. */
    if ((strncasecmp(source, "rtsp://", 7) == 0 ||
         strncasecmp(source, "rtsps://", 8) == 0) &&
        strpbrk(source, "@?") != NULL) {
        input = private_rtsp_input(source);
        if (input == NULL) {
            close(pipes[0]);
            close(pipes[1]);
            return -1;
        }
    }
    child = fork_owned(child_handle);
    if (child < 0) {
        if (input) fclose(input);
        (void)close(pipes[0]);
        (void)close(pipes[1]);
        return -1;
    }
    if (child == 0) {
        const char *device = NULL;
        char rate[16];
        char *argv[32];
        size_t count = 0u;

        (void)snprintf(rate, sizeof(rate), "%d", KSD_RATE);
        (void)dup2(pipes[1], STDOUT_FILENO);
        (void)close(pipes[0]);
        (void)close(pipes[1]);
        if (input != NULL) {
            if (dup2(fileno(input), STDIN_FILENO) < 0) _exit(126);
            int null_fd = open("/dev/null", O_WRONLY);
            if (null_fd < 0 || dup2(null_fd, STDERR_FILENO) < 0) _exit(126);
            if (null_fd != STDERR_FILENO) close(null_fd);
        } else if (log_path != NULL) {
            const int log = open(log_path, O_WRONLY | O_CREAT | O_APPEND,
                                 0600);

            if (log >= 0) {
                (void)dup2(log, STDERR_FILENO);
                if (log != STDERR_FILENO) (void)close(log);
            }
        } else {
            const int null_fd = open("/dev/null", O_WRONLY);

            if (null_fd >= 0) {
                (void)dup2(null_fd, STDERR_FILENO);
                if (null_fd != STDERR_FILENO) (void)close(null_fd);
            }
        }
        argv[count++] = (char *)"ffmpeg";
        argv[count++] = (char *)"-hide_banner";
        argv[count++] = (char *)"-loglevel";
        argv[count++] = (char *)"warning";
        argv[count++] = (char *)"-nostdin";
        if (input != NULL || rtsp_manifest) {
            argv[count++] = (char *)"-f";
            argv[count++] = (char *)"concat";
            argv[count++] = (char *)"-safe";
            argv[count++] = (char *)"0";
            argv[count++] = (char *)"-protocol_whitelist";
            /* FFmpeg checks no TLS certificate.  An rtsps camera given
             * here directly was the caller's choice (kilix-nvr relays a
             * verified one as plain rtsp); a plain one must not be
             * redirected into TLS nobody checks. */
            argv[count++] = (char *)(input == NULL
                                         ? "file,rtsp,rtsps,tcp,udp,rtp,tls,crypto"
                                     : strncasecmp(source, "rtsps://", 8) == 0
                                         ? "pipe,rtsp,rtsps,rtp,tcp,udp,tls,crypto"
                                         : "pipe,rtsp,rtp,tcp,udp");
            argv[count++] = (char *)"-i";
            argv[count++] = (char *)(input != NULL ? "pipe:0" : source);
        } else if (source_is_microphone(source, &device)) {
            argv[count++] = (char *)"-f";
            argv[count++] = (char *)"pulse";
            argv[count++] = (char *)"-i";
            argv[count++] = (char *)device;
        } else {
            /*
             * Only for an RTSP input.  ffmpeg refuses a demuxer option the
             * demuxer does not have - "Option rtsp_transport not found"
             * and exit 1 - so passing it unconditionally would mean this
             * could never read anything but a camera, and a file is what
             * makes the whole path testable without hardware.
             */
            if (strncmp(source, "rtsp://", 7) == 0) {
                argv[count++] = (char *)"-rtsp_transport";
                argv[count++] = (char *)"tcp";
                argv[count++] = (char *)"-protocol_whitelist";
                argv[count++] = (char *)"rtsp,rtp,tcp,udp";
            }
            argv[count++] = (char *)"-i";
            argv[count++] = (char *)source;
        }
        argv[count++] = (char *)"-vn";
        argv[count++] = (char *)"-f";
        argv[count++] = (char *)"s16le";
        argv[count++] = (char *)"-ar";
        argv[count++] = rate;
        argv[count++] = (char *)"-ac";
        argv[count++] = (char *)"1";
        argv[count++] = (char *)"-";
        argv[count] = NULL;
        /* External programs receive their normal broken-pipe behavior. */
        (void)signal(SIGPIPE, SIG_DFL);
        (void)execvp("ffmpeg", argv);
        /* Same reasoning as the classifier: the log is the only place
         * this can still be said. */
        (void)dprintf(STDERR_FILENO, "kilix-sound-detect: cannot run "
                                     "ffmpeg: %s\n", strerror(errno));
        _exit(127);
    }
    (void)close(pipes[1]);
    if (input) fclose(input);
    *out_fd = pipes[0];
    return child;
}

/* -------------------------------- lifetime ------------------------------- */

static void reap(pid_t child, int *handle);
static int64_t now_ms(void);

static int window_timeout_ms(const ksd_listener *listener)
{
    int64_t startup = listener->startup_until_ms - now_ms();
    if (startup <= 0) return listener->timeout_ms;
    int64_t total = startup + listener->timeout_ms;
    return total > INT_MAX ? INT_MAX : (int)total;
}

static void set_audio_deadline(ksd_listener *listener, const char *source)
{
    const char *device;
    listener->live_source = source_is_microphone(source, &device) ||
        strncasecmp(source, "rtsp://", 7) == 0 || strncasecmp(source, "rtsps://", 8) == 0;
    listener->audio_deadline_ms = now_ms() + listener->timeout_ms;
}

/* Read a bounded JSON manifest and recognize only its top-level schema.
 * Runtime manifests are data, not a substring or a line-oriented format. */
struct manifest_json {
    const unsigned char *next;
    const unsigned char *end;
    unsigned schema_count;
    bool schema_match;
};

static void json_space(struct manifest_json *json)
{
    while (json->next < json->end &&
           (*json->next == ' ' || *json->next == '\t' ||
            *json->next == '\n' || *json->next == '\r')) json->next++;
}

static int json_hex(unsigned char byte)
{
    if (byte >= '0' && byte <= '9') return (int)(byte - '0');
    if (byte >= 'a' && byte <= 'f') return (int)(byte - 'a') + 10;
    if (byte >= 'A' && byte <= 'F') return (int)(byte - 'A') + 10;
    return -1;
}

/* Validate a JSON string and optionally compare its decoded ASCII content. */
static bool json_string(struct manifest_json *json, const char *target, bool *match)
{
    size_t offset = 0u;
    bool equal = target != NULL;
    if (json->next == json->end || *json->next++ != '"') return false;
    while (json->next < json->end) {
        unsigned value = *json->next++;
        if (value == '"') {
            if (match != NULL) *match = equal && target[offset] == '\0';
            return true;
        }
        if (value < 0x20u) return false;
        if (value == '\\') {
            if (json->next == json->end) return false;
            value = *json->next++;
            switch (value) {
            case '"': case '\\': case '/': break;
            case 'b': value = '\b'; break;
            case 'f': value = '\f'; break;
            case 'n': value = '\n'; break;
            case 'r': value = '\r'; break;
            case 't': value = '\t'; break;
            case 'u':
                value = 0u;
                for (unsigned i = 0u; i < 4u; i++) {
                    int digit;
                    if (json->next == json->end ||
                        (digit = json_hex(*json->next++)) < 0) return false;
                    value = value * 16u + (unsigned)digit;
                }
                break;
            default: return false;
            }
        }
        if (equal) {
            if (value > 127u || target[offset] == '\0' ||
                value != (unsigned char)target[offset]) equal = false;
            else offset++;
        }
    }
    return false;
}

static bool json_value(struct manifest_json *json, unsigned depth);

static bool json_object(struct manifest_json *json, unsigned depth, bool root)
{
    if (depth > 64u || json->next == json->end || *json->next++ != '{') return false;
    json_space(json);
    if (json->next < json->end && *json->next == '}') { json->next++; return true; }
    for (;;) {
        bool schema = false, value_matches = false;
        if (!json_string(json, root ? "schema" : NULL, &schema)) return false;
        json_space(json);
        if (json->next == json->end || *json->next++ != ':') return false;
        json_space(json);
        if (root && schema) {
            json->schema_count++;
            if (json->next < json->end && *json->next == '"') {
                if (!json_string(json, "kilix.sound-runtime/1", &value_matches)) return false;
                if (value_matches) json->schema_match = true;
            } else if (!json_value(json, depth + 1u)) return false;
        } else if (!json_value(json, depth + 1u)) return false;
        json_space(json);
        if (json->next == json->end) return false;
        if (*json->next == '}') { json->next++; return true; }
        if (*json->next++ != ',') return false;
        json_space(json);
    }
}

static bool json_value(struct manifest_json *json, unsigned depth)
{
    const unsigned char *begin;
    if (depth > 64u || json->next == json->end) return false;
    if (*json->next == '{') return json_object(json, depth + 1u, false);
    if (*json->next == '"') return json_string(json, NULL, NULL);
    if (*json->next == '[') {
        json->next++;
        json_space(json);
        if (json->next < json->end && *json->next == ']') { json->next++; return true; }
        for (;;) {
            if (!json_value(json, depth + 1u)) return false;
            json_space(json);
            if (json->next == json->end) return false;
            if (*json->next == ']') { json->next++; return true; }
            if (*json->next++ != ',') return false;
            json_space(json);
        }
    }
    for (size_t i = 0u; i < 3u; i++) {
        static const char *const words[] = {"true", "false", "null"};
        size_t length = strlen(words[i]);
        if ((size_t)(json->end - json->next) >= length &&
            memcmp(json->next, words[i], length) == 0) {
            json->next += length;
            return true;
        }
    }
    begin = json->next;
    if (*json->next == '-') json->next++;
    if (json->next == json->end) return false;
    if (*json->next == '0') json->next++;
    else {
        if (*json->next < '1' || *json->next > '9') return false;
        do { json->next++; } while (json->next < json->end &&
                                     *json->next >= '0' && *json->next <= '9');
    }
    if (json->next < json->end && *json->next == '.') {
        json->next++;
        if (json->next == json->end || *json->next < '0' || *json->next > '9') return false;
        do { json->next++; } while (json->next < json->end &&
                                     *json->next >= '0' && *json->next <= '9');
    }
    if (json->next < json->end && (*json->next == 'e' || *json->next == 'E')) {
        json->next++;
        if (json->next < json->end && (*json->next == '+' || *json->next == '-')) json->next++;
        if (json->next == json->end || *json->next < '0' || *json->next > '9') return false;
        do { json->next++; } while (json->next < json->end &&
                                     *json->next >= '0' && *json->next <= '9');
    }
    return json->next != begin;
}

/* Return 1 for this runtime, 0 for another valid manifest, -1 if invalid. */
static int packaged_manifest(const char *path)
{
    enum { MAX_MANIFEST = 4 * 1024 * 1024 };
    struct manifest_json json;
    FILE *file = fopen(path, "rb");
    unsigned char *data;
    long length;
    bool valid, read_ok;
    int result;
    if (file == NULL) return -1;
    if (fseek(file, 0, SEEK_END) != 0 || (length = ftell(file)) < 0 ||
        length > MAX_MANIFEST || fseek(file, 0, SEEK_SET) != 0) {
        (void)fclose(file);
        return -1;
    }
    data = malloc((size_t)length + 1u);
    if (data == NULL) { (void)fclose(file); return -1; }
    read_ok = fread(data, 1u, (size_t)length, file) == (size_t)length;
    if (fclose(file) != 0) read_ok = false;
    if (!read_ok) {
        free(data);
        return -1;
    }
    json.next = data; json.end = data + (size_t)length;
    json.schema_count = 0u; json.schema_match = false;
    json_space(&json);
    valid = json_object(&json, 0u, true);
    json_space(&json);
    valid = valid && json.next == json.end && json.schema_count <= 1u;
    result = !valid ? -1 : json.schema_count == 1u && json.schema_match ? 1 : 0;
    free(data);
    return result;
}

/* Match the actual wrapper generated by this packaged runtime. This binds an
 * unreadable/broken manifest to a known wrapper without rejecting custom tools. */
static bool known_runtime_wrapper(const char *path)
{
    static const char expected[] =
        "#!/bin/sh\nset -eu\nroot=$(CDPATH= cd -- \"$(dirname -- \"$0\")/..\" && pwd)\n"
        "exec \"${KILIX_SOUND_PYTHON:-python3}\" -I -S -B \"$root/lib/kilix_sound_runtime.py\" --launch \"$root\" \"$@\"\n";
    char data[sizeof(expected)];
    FILE *file = fopen(path, "rb");
    size_t read;
    bool matched;
    if (file == NULL) return false;
    read = fread(data, 1u, sizeof(data), file);
    matched = read == sizeof(expected) - 1u &&
              memcmp(data, expected, sizeof(expected) - 1u) == 0 && !ferror(file);
    (void)fclose(file);
    return matched;
}

/* Recognize the packaged runtime whose older releases did not enforce the
 * Content receipt. Leave unrelated user-supplied classifiers alone. */
static bool obsolete_packaged_runtime(const char *command)
{
    static const char suffix[] = "/bin/kilix-listen-classify";
    const size_t length = strlen(command);
    char path[2048], line[4096];
    FILE *file;
    bool capable = false;
    int recognized;
    size_t root;

    if (length < sizeof(suffix) - 1u ||
        strcmp(command + length - (sizeof(suffix) - 1u), suffix) != 0) return false;
    root = length - (sizeof(suffix) - 1u);
    if (root == 0u || root + sizeof("/lib/kilix_sound_runtime.py") > sizeof(path)) return false;
    (void)snprintf(path, sizeof(path), "%.*s/runtime.json", (int)root, command);
    recognized = packaged_manifest(path);
    if (recognized == 0 || (recognized < 0 && !known_runtime_wrapper(command))) return false;
    if (recognized < 0) return true;
    (void)snprintf(path, sizeof(path), "%.*s/lib/kilix_sound_runtime.py", (int)root, command);
    file = fopen(path, "r");
    if (file != NULL) {
        while (fgets(line, sizeof(line), file) != NULL) {
            if (strstr(line, "print(\"kilix.sound-runtime/content-v1\")") != NULL) {
                capable = true;
                break;
            }
        }
        (void)fclose(file);
    }
    return !capable;
}

bool ksd_open(
    ksd_listener **out, const char *source, const ksd_options *options)
{
    ksd_options defaults;
    const char *env_argv[KSD_ARGV_MAX + 1];
    const char *fallback_argv[2];
    char env_storage[512];
    char bundled[1024];
    const char *const *chosen;
    ksd_listener *listener;
    int to_child[2];
    int from_child[2];
    int status[2];

    if (out == NULL) {
        return false;
    }
    *out = NULL;
    if (source == NULL || source[0] == '\0') {
        return false;
    }
    if (options == NULL) {
        ksd_options_init(&defaults);
        options = &defaults;
    }
    listener = calloc(1u, sizeof(*listener));
    if (listener == NULL) {
        return false;
    }
    if (!ksd_thresholds_load(getenv("KILIX_SOUND_THRESHOLDS"),
                             options->min_score, listener->thresholds)) {
        free(listener);
        return false;
    }
    if (options->timeout_seconds > INT_MAX / 1000) { free(listener); return false; }
    listener->nonblocking = options->nonblocking;
    listener->timeout_ms =
        (options->timeout_seconds > 0 ? options->timeout_seconds : 5) * 1000;
    listener->audio_fd = -1;
    listener->decoder_handle = -1;
    listener->classifier_handle = -1;
    listener->to_child = -1;
    listener->from_child = -1;

    ksd_bundled_tool(KSD_CLASSIFIER_NAME, bundled, sizeof(bundled));
    fallback_argv[0] = bundled;
    fallback_argv[1] = NULL;
    chosen = options->argv;
    const char *setting = getenv(KSD_CLASSIFIER_ENV);
    if (chosen == NULL && setting != NULL && setting[0] != '\0') {
        if (!argv_from_env(KSD_CLASSIFIER_ENV, env_storage, sizeof(env_storage),
                           env_argv, KSD_ARGV_MAX + 1u)) {
            free(listener);
            errno = E2BIG;
            return false;
        }
        chosen = env_argv;
    }
    if (chosen == NULL) {
        chosen = fallback_argv;
    }
    {
        size_t words = 0u;

        while (chosen[words] != NULL) {
            words++;
        }
        if (words == 0u || words > KSD_ARGV_MAX) {
            free(listener);
            return false;
        }
    }
    if (obsolete_packaged_runtime(chosen[0])) {
        if (options->classifier_log_path != NULL) {
            const int log = open(options->classifier_log_path,
                                 O_WRONLY | O_CREAT | O_APPEND, 0600);
            if (log >= 0) {
                (void)dprintf(log, "kilix-sound-detect: outdated or invalid YAMNet runtime; run kilix yamnet install\n");
                (void)close(log);
            }
        }
        free(listener);
        return false;
    }
    const char *base = strrchr(chosen[0], '/');
    long startup = strcmp(base ? base + 1 : chosen[0], KSD_CLASSIFIER_NAME) == 0 ? 60 : 0;
    const char *setting_start = getenv("KILIX_SOUND_STARTUP_SECONDS");
    if (setting_start && *setting_start) {
        char *end;
        errno = 0;
        startup = strtol(setting_start, &end, 10);
        if (errno || *end || startup < 0 || startup > INT_MAX / 1000) {
            free(listener);
            errno = EINVAL;
            return false;
        }
    }
    listener->startup_until_ms = now_ms() + startup * 1000;
    if (!pipe_cloexec(to_child)) {
        free(listener);
        return false;
    }
    if (!pipe_cloexec(from_child)) {
        (void)close(to_child[0]);
        (void)close(to_child[1]);
        free(listener);
        return false;
    }
    /*
     * The status pipe leans on close-on-exec twice over: a successful
     * exec closes the write end and the parent reads end-of-file.
     * Anything that arrives instead is the errno that stopped it.
     */
    if (!pipe_cloexec(status)) {
        (void)close(to_child[0]); (void)close(to_child[1]);
        (void)close(from_child[0]); (void)close(from_child[1]);
        free(listener);
        return false;
    }
    listener->classifier = fork_owned(&listener->classifier_handle);
    if (listener->classifier < 0) {
        (void)close(to_child[0]); (void)close(to_child[1]);
        (void)close(from_child[0]); (void)close(from_child[1]);
        (void)close(status[0]); (void)close(status[1]);
        free(listener);
        return false;
    }
    if (listener->classifier == 0) {
        char *child_argv[KSD_ARGV_MAX + 1];
        size_t count = 0u;

        (void)dup2(to_child[0], STDIN_FILENO);
        (void)dup2(from_child[1], STDOUT_FILENO);
        if (options->classifier_log_path != NULL) {
            const int log = open(options->classifier_log_path,
                                 O_WRONLY | O_CREAT | O_APPEND, 0600);

            if (log >= 0) {
                (void)dup2(log, STDERR_FILENO);
                if (log != STDERR_FILENO) (void)close(log);
            }
        }
        (void)close(to_child[0]); (void)close(to_child[1]);
        (void)close(from_child[0]); (void)close(from_child[1]);
        while (chosen[count] != NULL && count < KSD_ARGV_MAX) {
            child_argv[count] = (char *)chosen[count];
            count++;
        }
        child_argv[count] = NULL;
        /* Default SIGPIPE, same reasoning as the ffmpeg child. */
        (void)signal(SIGPIPE, SIG_DFL);
        (void)execvp(child_argv[0], child_argv);
        /*
         * Exec failed, and this is the only moment anything knows why.
         *
         * Said twice on purpose: down the status pipe so ksd_open() can
         * fail immediately with a reason, and into the log so there is a
         * record even if nobody was reading.  Losing this is how a
         * missing interpreter becomes "the classifier stopped reading"
         * several seconds later, with an empty log and no clue.
         */
        {
            const int reason = errno;

            /* The log first, then the signal: the parent returns as soon
             * as it reads this, and a caller that looks at the log then
             * would otherwise find it empty. */
            (void)dprintf(STDERR_FILENO,
                          "kilix-sound-detect: cannot run %s: %s\n",
                          child_argv[0], strerror(reason));
            (void)write(status[1], &reason, sizeof(reason));
        }
        _exit(127);
    }
    (void)close(to_child[0]);
    (void)close(from_child[1]);
    (void)close(status[1]);
    {
        int reason = 0;
        const ssize_t got = read(status[0], &reason, sizeof(reason));

        (void)close(status[0]);
        if (got == (ssize_t)sizeof(reason)) {
            /*
             * It never started.  Failing here beats a listener that looks
             * open and reports a broken pipe on the first window a second
             * later - and the child has already written what stopped it
             * to the classifier log, which is where the answer was
             * missing.  `*out` stays NULL, as on every other failure.
             */
            (void)close(to_child[1]);
            (void)close(from_child[0]);
            reap(listener->classifier, &listener->classifier_handle);
            free(listener);
            return false;
        }
    }
    listener->to_child = to_child[1];
    listener->from_child = from_child[0];
    /*
     * The write end must not block.  The mid-window wait in ksd_step is
     * bounded by polling after a short write - a promise that is only
     * kept if write() can actually return short.  On a blocking pipe the
     * same situation is an indefinite sleep inside write(), which is the
     * wedge all of this exists to prevent.
     */
    (void)fcntl(listener->to_child, F_SETFL,
                fcntl(listener->to_child, F_GETFL) | O_NONBLOCK);

    if (options->log_path != NULL) {
        (void)snprintf(listener->log_path, sizeof(listener->log_path), "%s",
                       options->log_path);
        listener->has_log = true;
    }
    listener->rtsp_manifest = options->rtsp_manifest;
    listener->ffmpeg = spawn_ffmpeg(source,
                                    listener->has_log ? listener->log_path
                                                      : NULL,
                                    listener->rtsp_manifest, &listener->audio_fd, &listener->decoder_handle);
    if (listener->ffmpeg < 0) {
        ksd_close(listener);
        return false;
    }
    set_audio_deadline(listener, source);
    *out = listener;
    return true;
}

/*
 * Ask, wait, insist.
 *
 * A plain kill-and-wait can hang forever, and does: a model mid-inference
 * on a busy machine does not return to its interpreter to notice a
 * signal, and a three-camera view that could not be quit was traced to
 * exactly this wait.  A program that cannot be closed is worse than a
 * child that had to be killed, so the wait is bounded and then it is not
 * a request any more.
 */
static pid_t wait_owned(pid_t child, int handle, bool *clean, int flags)
{
#if defined(SYS_pidfd_open) && defined(SYS_pidfd_send_signal)
    if (handle >= 0) {
        siginfo_t info = {0};
        if (waitid((idtype_t)3, (id_t)handle, &info, WEXITED | flags) < 0) return -1;
        if (clean) *clean = info.si_code == CLD_EXITED && info.si_status == 0;
        return info.si_pid;
    }
#else
    (void)handle;
#endif
    int status = 0;
    pid_t state = waitpid(child, &status, flags);
    if (clean) *clean = state == child && WIFEXITED(status) && WEXITSTATUS(status) == 0;
    return state;
}

static void reap(pid_t child, int *fd)
{
    if (child <= 0) return;
    int handle = *fd;
    pid_t state;
    do { state = wait_owned(child, handle, NULL, WNOHANG); } while (state < 0 && errno == EINTR);
    if (state != 0) goto done;
#if defined(SYS_pidfd_send_signal)
    if (handle >= 0) (void)syscall(SYS_pidfd_send_signal, handle, SIGTERM, NULL, 0);
    else
#endif
    (void)kill(child, SIGTERM);
    for (int waited = 0; waited < 2000; waited += 20) {
        struct timespec pause = {0, 20 * 1000 * 1000};

        state = wait_owned(child, handle, NULL, WNOHANG);
        if (state == child || (state < 0 && errno == ECHILD)) goto done;
        (void)nanosleep(&pause, NULL);
    }
#if defined(SYS_pidfd_send_signal)
    if (handle >= 0) (void)syscall(SYS_pidfd_send_signal, handle, SIGKILL, NULL, 0);
    else
#endif
    (void)kill(child, SIGKILL);
    while (wait_owned(child, handle, NULL, 0) < 0 && errno == EINTR) {}
done:
    if (handle >= 0) close(handle);
    *fd = -1;
}

void ksd_close(ksd_listener *listener)
{
    if (listener == NULL) {
        return;
    }
    if (listener->audio_fd >= 0) { (void)close(listener->audio_fd); }
    if (listener->to_child >= 0) { (void)close(listener->to_child); }
    if (listener->from_child >= 0) { (void)close(listener->from_child); }
    reap(listener->ffmpeg, &listener->decoder_handle);
    reap(listener->classifier, &listener->classifier_handle);
    free(listener);
}

bool ksd_reopen(ksd_listener *listener, const char *source)
{
    if (listener == NULL || source == NULL || source[0] == '\0') {
        return false;
    }
    /* A wedged classifier stays wedged, and a window still on its way
     * down the pipe cannot be abandoned without breaking the framing
     * for whatever came next.  Both refuse rather than pretend. */
    if (listener->wedged || listener->writing || listener->awaiting) {
        return false;
    }
    if (listener->audio_fd >= 0) {
        (void)close(listener->audio_fd);
        listener->audio_fd = -1;
    }
    reap(listener->ffmpeg, &listener->decoder_handle);
    (void)memset(listener->window, 0, sizeof(listener->window));
    (void)memset(listener->scores, 0, sizeof(listener->scores));
    listener->filled = 0u;
    listener->level = 0.0f;
    listener->windows = 0u;
    listener->dropped = 0u;
    listener->error[0] = '\0';
    listener->broken = false;
    listener->ffmpeg = spawn_ffmpeg(source,
                                    listener->has_log ? listener->log_path
                                                      : NULL,
                                    listener->rtsp_manifest, &listener->audio_fd, &listener->decoder_handle);
    if (listener->ffmpeg < 0) {
        return fail(listener, "the audio cannot be opened");
    }
    set_audio_deadline(listener, source);
    return true;
}

/* --------------------------------- steps --------------------------------- */

static bool read_exactly(int fd, uint8_t *bytes, size_t size, int timeout_ms)
{
    size_t offset = 0u;

    int64_t deadline = now_ms() + timeout_ms;
    while (offset < size) {
        int64_t left = deadline - now_ms();
        if (left <= 0) return false;
        struct pollfd descriptor = {fd, POLLIN, 0};
        const int ready = poll(&descriptor, 1u, (int)left);
        ssize_t got;
        if (ready < 0 && errno == EINTR) continue;

        if (ready <= 0) {
            return false;
        }
        got = read(fd, bytes + offset, size - offset);
        if (got > 0) {
            offset += (size_t)got;
            continue;
        }
        if (got < 0 && errno == EINTR) {
            continue;
        }
        return false;
    }
    return true;
}

static int compare_events(const void *left, const void *right)
{
    const ksd_event *a = left;
    const ksd_event *b = right;

    if (a->score < b->score) { return 1; }
    if (a->score > b->score) { return -1; }
    return 0;
}

static int64_t now_ms(void)
{
    struct timespec now;

    (void)clock_gettime(CLOCK_MONOTONIC, &now);
    return (int64_t)now.tv_sec * 1000 + now.tv_nsec / 1000000;
}

/*
 * A classified window becomes the caller's events.
 *
 * The samples in listener->window are the ones this reply describes -
 * both step modes guarantee that - so the peak is taken here, where they
 * are already hot, rather than every caller walking them again.
 */
static bool deliver(ksd_listener *listener, const uint8_t *reply,
                    ksd_event *events, size_t capacity, size_t *count)
{
    float rows[KSD_REPLY_ROWS][KSD_REPLY_COLUMNS];
    ksd_event found[KSD_CLASS_COUNT];
    size_t written = 0u;
    size_t kept = 0u;

    (void)memcpy(rows, reply, sizeof(rows));
    {
        int32_t peak = 0;

        for (size_t i = 0u; i < KSD_WINDOW; i++) {
            int32_t magnitude = listener->window[i];

            if (magnitude < 0) {
                magnitude = -magnitude;
            }
            if (magnitude > peak) {
                peak = magnitude;
            }
        }
        listener->level = (float)peak / 32768.0f;
    }

    for (size_t i = 0u; i < KSD_CLASS_COUNT; i++) {
        listener->scores[i] = 0.0f;
    }
    for (size_t i = 0u; i < KSD_REPLY_ROWS; i++) {
        const float raw_class = rows[i][0];
        const float score = rows[i][1];
        int class_id;

        /* Validate the wire values before converting a float to an integer.
         * Malformed IDs must not alias a supported class, and a nonfinite or
         * out-of-range confidence is not evidence of a sound. */
        if (!isfinite(raw_class) || raw_class < 0.0f ||
            raw_class >= (float)KSD_CLASS_COUNT ||
            truncf(raw_class) != raw_class || !isfinite(score) ||
            score < 0.0f || score > 1.0f) {
            continue;
        }
        class_id = (int)raw_class;
        if (score > listener->scores[class_id]) {
            listener->scores[class_id] = score;
        }
    }
    for (size_t i = 0u; i < KSD_CLASS_COUNT; i++) {
        if (listener->scores[i] >= listener->thresholds[i]) {
            found[kept].class_id = (int)i;
            found[kept].score = listener->scores[i];
            kept++;
        }
    }
    qsort(found, kept, sizeof(found[0]), compare_events);
    for (size_t i = 0u; i < kept && written < capacity && events != NULL;
         i++) {
        events[written++] = found[i];
    }
    listener->startup_until_ms = 0;
    listener->windows++;
    listener->audio_deadline_ms = now_ms() + listener->timeout_ms;
    if (count != NULL) {
        *count = written;
    }
    return true;
}

/*
 * Move the rest of the current window into the pipe without waiting.
 *
 * True when the whole window is sent and the reply clock has started;
 * false while some of it still does not fit - the rest goes on a later
 * step - or on failure, which leaves the listener broken.  The deadline
 * is pushed along by progress: only a pipe that takes nothing for a
 * whole timeout is a classifier that stopped reading.
 */
static bool push(ksd_listener *listener)
{
    const uint8_t *raw = (const uint8_t *)listener->window;
    const size_t want = sizeof(listener->window);

    while (listener->write_offset < want) {
        const ssize_t put = write_request(listener->to_child,
                                  raw + listener->write_offset,
                                  want - listener->write_offset);

        if (put > 0) {
            listener->write_offset += (size_t)put;
            listener->deadline_ms = now_ms() + window_timeout_ms(listener);
            continue;
        }
        if (put < 0 && errno == EINTR) {
            continue;
        }
        if (put < 0 && (errno == EAGAIN || errno == EWOULDBLOCK) &&
            now_ms() < listener->deadline_ms) {
            return false;
        }
        return fail_wedged(listener, "the classifier stopped reading");
    }
    listener->writing = false;
    listener->awaiting = true;
    listener->reply_filled = 0u;
    listener->deadline_ms = now_ms() + window_timeout_ms(listener);
    return true;
}

/* Gather however much of the reply has arrived, without waiting, and
 * deliver the window on the step that completes it. */
static bool collect(ksd_listener *listener, ksd_event *events,
                    size_t capacity, size_t *count)
{
    const size_t want = sizeof(listener->reply);

    while (listener->reply_filled < want) {
        struct pollfd descriptor = {listener->from_child, POLLIN, 0};
        ssize_t got;

        if (poll(&descriptor, 1u, 0) <= 0) {
            if (now_ms() < listener->deadline_ms) {
                return false;   /* not answered yet, and not late yet */
            }
            return fail_wedged(listener, "the classifier did not answer in time");
        }
        got = read(listener->from_child,
                   listener->reply + listener->reply_filled,
                   want - listener->reply_filled);
        if (got > 0) {
            listener->reply_filled += (size_t)got;
            continue;
        }
        if (got < 0 && errno == EINTR) {
            continue;
        }
        return fail_wedged(listener, "the classifier did not answer in time");
    }
    listener->awaiting = false;
    return deliver(listener, listener->reply, events, capacity, count);
}

bool ksd_step(
    ksd_listener *listener, ksd_event *events, size_t capacity,
    size_t *count)
{
    uint8_t reply[KSD_REPLY_BYTES];

    if (count != NULL) {
        *count = 0u;
    }
    if (listener == NULL || listener->broken) {
        return false;
    }
    /* Finish what an earlier no-wait step left in flight before taking
     * any more audio: the window being sent or answered is the one the
     * samples and scores must keep describing. */
    if (listener->writing) {
        if (!push(listener)) {
            return false;
        }
        return collect(listener, events, capacity, count);
    }
    if (listener->awaiting) {
        return collect(listener, events, capacity, count);
    }
    /* Fill a whole window before asking: a partial one would make the
     * pipe self-framing only by accident. */
    {
        uint8_t *raw = (uint8_t *)listener->window;
        const size_t want = sizeof(listener->window);
        struct pollfd descriptor = {listener->audio_fd, POLLIN, 0};

        while (listener->filled < want) {
            ssize_t got;

            if (poll(&descriptor, 1u, 0) <= 0) {
                if (listener->live_source && now_ms() >= listener->audio_deadline_ms)
                    return fail(listener, "audio input timed out");
                return false;   /* not a second of audio yet */
            }
            got = read(listener->audio_fd, raw + listener->filled,
                       want - listener->filled);
            if (got > 0) {
                listener->filled += (size_t)got;
                listener->audio_deadline_ms = now_ms() + listener->timeout_ms;
                continue;
            }
            if (got < 0 && errno == EINTR) {
                continue;
            }
            if (got < 0) return fail(listener, "audio read failed");
            /* EOF is successful only when the decoder exited successfully.
             * Reap without blocking a live caller; retry while it is exiting. */
            {
                bool clean = false;
                pid_t ended = wait_owned(listener->ffmpeg, listener->decoder_handle, &clean, WNOHANG);
                if (ended == 0 || (ended < 0 && errno == EINTR)) return false;
                listener->ffmpeg = 0;
                if (listener->decoder_handle >= 0) close(listener->decoder_handle);
                listener->decoder_handle = -1;
                if (ended < 0 || !clean)
                    return fail(listener, "audio decoder failed");
            }
            return fail(listener, "the audio ended");
        }
        listener->filled = 0u;
        {
            struct pollfd writable = {listener->to_child, POLLOUT, 0};
            size_t offset = 0u;

            /*
             * A classifier that is behind gets its window dropped rather
             * than the caller blocked.
             *
             * This is a real-time signal: the newest second is what
             * matters and a stale one is not worth stalling a live view
             * for.  Blocking here is not hypothetical - three of these
             * beside an object detector on a laptop is enough, and it
             * wedged a three-camera view solid until this was bounded.
             */
            if (poll(&writable, 1u, 0) <= 0) {
                listener->dropped++;
                return false;
            }
            if (listener->nonblocking) {
                listener->writing = true;
                listener->write_offset = 0u;
                listener->deadline_ms = now_ms() + window_timeout_ms(listener);
                if (!push(listener)) {
                    return false;
                }
                return collect(listener, events, capacity, count);
            }
            while (offset < want) {
                const ssize_t put = write_request(listener->to_child, raw + offset,
                                          want - offset);

                if (put > 0) {
                    offset += (size_t)put;
                    continue;
                }
                if (put < 0 && errno == EINTR) {
                    continue;
                }
                if (put < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
                    struct pollfd more = {listener->to_child, POLLOUT, 0};

                    /* Mid-window there is nowhere to put the rest, so
                     * this one waits - bounded by the same timeout the
                     * reply gets, because half a window in the pipe is
                     * not something to abandon. */
                    if (poll(&more, 1u, window_timeout_ms(listener)) > 0) {
                        continue;
                    }
                }
                return fail_wedged(listener, "the classifier stopped reading");
            }
        }
    }
    if (!read_exactly(listener->from_child, reply, sizeof(reply),
                      window_timeout_ms(listener))) {
        return fail_wedged(listener, "the classifier did not answer in time");
    }
    return deliver(listener, reply, events, capacity, count);
}

int ksd_fd(const ksd_listener *listener)
{
    return listener == NULL ? -1 : listener->audio_fd;
}

int ksd_reply_fd(const ksd_listener *listener)
{
    return listener == NULL ? -1 : listener->from_child;
}

int ksd_wait(const ksd_listener *listener, int maximum_ms)
{
    if (listener == NULL || listener->broken) return 0;
    struct pollfd fd = {listener->audio_fd, POLLIN, 0};
    int64_t deadline = listener->live_source ? listener->audio_deadline_ms : 0;
    if (listener->writing || listener->awaiting) {
        fd.fd = listener->writing ? listener->to_child : listener->from_child;
        fd.events = listener->writing ? POLLOUT : POLLIN;
        deadline = listener->deadline_ms;
    }
    if (deadline) {
        int64_t left = deadline - now_ms();
        if (left <= 0) return 0;
        if (maximum_ms < 0 || left < maximum_ms) maximum_ms = (int)left;
    }
    return poll(&fd, 1, maximum_ms);
}

const float *ksd_scores(const ksd_listener *listener)
{
    return listener == NULL ? NULL : listener->scores;
}

const int16_t *ksd_samples(const ksd_listener *listener)
{
    return listener == NULL ? NULL : listener->window;
}

float ksd_level(const ksd_listener *listener)
{
    return listener == NULL ? 0.0f : listener->level;
}

uint64_t ksd_windows(const ksd_listener *listener)
{
    return listener == NULL ? 0u : listener->windows;
}

uint64_t ksd_dropped(const ksd_listener *listener)
{
    return listener == NULL ? 0u : listener->dropped;
}
