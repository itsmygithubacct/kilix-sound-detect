# Using the library

Opening a listener and reading events from C. Moved from the README.

```c
#include <kilix_sound_detect.h>

ksd_options options;
ksd_listener *listener = NULL;
ksd_event heard[KSD_CLASS_COUNT];
size_t count = 0u;

ksd_options_init(&options);
options.min_score = 0.5f;
if (!ksd_open(&listener, "rtsp://camera/stream", &options)) {
    return;   /* carry on deaf: this is a degradation, not a fault */
}
while (running) {
    if (ksd_step(listener, heard, KSD_CLASS_COUNT, &count)) {
        for (size_t i = 0u; i < count; i++) {
            printf("%s %.2f\n", ksd_label(heard[i].class_id),
                   heard[i].score);
        }
    }
}
ksd_close(listener);
```

`ksd_step()` returning false is ordinary — a second of audio takes a second —
and `ksd_error()` is what distinguishes "not yet" from "the source ended".
