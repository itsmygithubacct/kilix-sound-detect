#include "kilix_sound_detect.h"
#include <poll.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

static long long milliseconds(void)
{
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    return (long long)now.tv_sec * 1000 + now.tv_nsec / 1000000;
}

int main(int argc, char **argv)
{
    if (argc < 2) return 2;
    ksd_options options;
    ksd_options_init(&options);
    options.timeout_seconds = 1;
    options.nonblocking = argc > 2 && strcmp(argv[2], "wait") == 0;
    ksd_listener *listener = NULL;
    if (!ksd_open(&listener, argv[1], &options)) return 2;
    long long begin = milliseconds();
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
