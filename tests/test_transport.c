#include "kilix_sound_detect.h"
#include <poll.h>
#include <signal.h>
#include <dirent.h>
#include <unistd.h>
#include <sys/wait.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

static long long milliseconds(void)
{
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    return (long long)now.tv_sec * 1000 + now.tv_nsec / 1000000;
}

static int process_handles(void)
{
    DIR *fds = opendir("/proc/self/fd");
    if (!fds) return -1;
    int count = 0;
    struct dirent *entry;
    while ((entry = readdir(fds)) != NULL) {
        char name[64];
        ssize_t n = readlinkat(dirfd(fds), entry->d_name, name, sizeof(name) - 1);
        if (n > 0) {
            name[n] = '\0';
            if (strcmp(name, "anon_inode:[pidfd]") == 0) count++;
        }
    }
    closedir(fds);
    return count;
}

static void host_handler(int sig) { (void)sig; }

int main(int argc, char **argv)
{
    if (argc < 2) return 2;
    ksd_options options;
    ksd_options_init(&options);
    options.timeout_seconds = 1;
    options.nonblocking = argc > 2 && strcmp(argv[2], "wait") == 0;
    ksd_listener *listener = NULL;
    signal(SIGPIPE, host_handler);
    if (!ksd_open(&listener, argv[1], &options)) return 2;
    if (argc > 2 && strcmp(argv[2], "handles") == 0) {
        int opened = process_handles();
        ksd_close(listener);
        printf("opened=%d closed=%d\n", opened, process_handles());
        return 0;
    }
    long long begin = milliseconds();
    if (argc > 2 && strcmp(argv[2], "reaped") == 0) {
        while (waitpid(-1, NULL, 0) > 0) {}
        begin = milliseconds();
        ksd_close(listener);
        struct sigaction action;
        sigaction(SIGPIPE, NULL, &action);
        printf("handler=%d close_ms=%lld\n", action.sa_handler == host_handler,
               milliseconds() - begin);
        return 0;
    }
    unsigned steps = 0;
    while (milliseconds() - begin < 3000 && !ksd_error(listener)) {
        steps++;
        if (ksd_step(listener, NULL, 0, NULL)) break;
        if (!ksd_error(listener)) ksd_wait(listener, 100);
    }
    printf("%s\n", ksd_error(listener) ? ksd_error(listener) : "ready");
    printf("elapsed=%lld steps=%u\n", milliseconds() - begin, steps);
    if (argc > 2 && !options.nonblocking && ksd_reopen(listener, argv[2])) {
        begin = milliseconds();
        while (milliseconds() - begin < 3000 && !ksd_error(listener)) {
            if (ksd_step(listener, NULL, 0, NULL)) { puts("recovered"); break; }
            struct pollfd fd = {ksd_fd(listener), POLLIN, 0};
            poll(&fd, 1, 10);
        }
    }
    ksd_close(listener);
    return 0;
}
