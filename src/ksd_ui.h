#ifndef KSD_UI_H
#define KSD_UI_H

/*
 * Watching a sound model think.
 *
 * A list of events tells you what crossed the line; it cannot tell you
 * that the model spent the last minute at 0.4 on "dog" and never quite
 * committed, which is the thing you need to know when choosing a
 * threshold.  So the live view draws every class all the time, with a
 * peak-hold, and marks the line rather than hiding what is below it.
 */

#include "kilix_sound_detect.h"

#include <stdbool.h>

/*
 * Run the live view until the operator quits or the source ends.
 *
 * `title` is shown in the header and must already be safe to print - the
 * caller redacts, because only the caller knows whether it holds a
 * credential.  Returns 0 on a clean exit.
 */
int ksd_ui_run(ksd_listener *listener, const char *title, float threshold);

/*
 * Compose one frame of the same view and write it as a PPM, with no
 * terminal involved.
 *
 * The only way to check what a full-screen program draws on a machine
 * that has no such terminal - a build server, a test, an agent - and the
 * house pattern for every graphical tool here.  Waits up to `seconds` for
 * the first window to be classified so the picture has something in it.
 */
int ksd_ui_render(
    ksd_listener *listener, const char *title, float threshold, int width,
    int height, int seconds, const char *path);

#endif /* KSD_UI_H */
