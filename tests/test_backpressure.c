/* Isolate request-pipe occupancy without assuming a kernel buffer size or
 * requiring the test classifier to guess when the writer is blocked. */
#include "../src/kilix_sound_detect.c"

static bool check_pressure(int requested_size)
{
    int pipefd[2];
    if (pipe(pipefd) < 0) return false;
#ifdef F_SETPIPE_SZ
    if (requested_size && fcntl(pipefd[1], F_SETPIPE_SZ, requested_size) < 0) {
        /* Some systems disallow enlarging pipes. Always test their default. */
        if (requested_size > fcntl(pipefd[1], F_GETPIPE_SZ)) {
            close(pipefd[0]); close(pipefd[1]);
            return true;
        }
        return false;
    }
#else
    (void)requested_size;
#endif
    FILE *audio = tmpfile();
    ksd_listener listener = {.audio_fd = audio ? fileno(audio) : -1,
                             .to_child = pipefd[1], .timeout_ms = 150};
    if (!audio || fcntl(pipefd[1], F_SETFL, O_NONBLOCK) < 0) return false;
    for (int i = 0; i < 2; i++)
        if (fwrite(listener.window, sizeof(listener.window), 1, audio) != 1) return false;
    rewind(audio);
    char block[512] = {0};
    while (write(pipefd[1], block, sizeof(block)) == sizeof(block)) {}
    int64_t start = now_ms();
    if (ksd_step(&listener, NULL, 0, NULL) || ksd_dropped(&listener) != 1 ||
        ksd_error(&listener) || now_ms() - start >= listener.timeout_ms) return false;

    struct pollfd writable = {pipefd[1], POLLOUT, 0};
    while (poll(&writable, 1, 0) == 0) {
        if (read(pipefd[0], block, sizeof(block)) <= 0) return false;
    }
    start = now_ms();
    bool delivered = ksd_step(&listener, NULL, 0, NULL);
    int64_t elapsed = now_ms() - start;
    const char *error = ksd_error(&listener);
    fclose(audio);
    close(pipefd[0]); close(pipefd[1]);
    return !delivered && error && strcmp(error, "the classifier stopped reading") == 0
        && elapsed >= listener.timeout_ms - 1 && elapsed < 2000;
}

int main(void)
{
    return check_pressure(0) && check_pressure(4096) && check_pressure(8192) ? 0 : 1;
}
