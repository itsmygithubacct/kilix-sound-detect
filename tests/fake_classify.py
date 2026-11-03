#!/usr/bin/env python3
"""A classifier that answers without a model, for the protocol test.

Reports two classes so the caller's ordering can be checked, and takes
both from the environment so one script serves several cases.

It can also misbehave on demand, because the guards against a wedged
classifier deserve tests as much as the happy path does:

  FAKE_STALL=1   read every window, never answer - a model stuck
                 mid-inference.
  FAKE_DEAF=1    never read at all - a consumer that stopped.
  FAKE_EAGER=N   answer N times up front, then stop reading and
                 answering - the request pipe fills and the caller
                 must drop windows rather than block.
  FAKE_SIP=N     with FAKE_EAGER: still read N bytes before going
                 quiet, so a window can be half-taken.
"""
import os
import struct
import sys
import time

ROWS, COLUMNS = 20, 6
WINDOW_BYTES = 16000 * 2


def reply_bytes(first, first_score, second, second_score):
    rows = [0.0] * (ROWS * COLUMNS)
    # Deliberately weakest first: the caller sorts, and a test that
    # feeds it pre-sorted input would never find out.
    rows[0], rows[1] = second, second_score
    rows[COLUMNS], rows[COLUMNS + 1] = first, first_score
    return struct.pack("<%df" % (ROWS * COLUMNS), *rows)


def sleep_until_killed():
    while True:
        time.sleep(60)


def main():
    first = float(os.environ.get("FAKE_CLASS", "2"))
    first_score = float(os.environ.get("FAKE_SCORE", "0.8"))
    second = float(os.environ.get("FAKE_CLASS_2", "0"))
    second_score = float(os.environ.get("FAKE_SCORE_2", "0.4"))
    eager = int(os.environ.get("FAKE_EAGER", "0"))
    if eager > 0:
        for _ in range(eager):
            sys.stdout.buffer.write(
                reply_bytes(first, first_score, second, second_score))
        sys.stdout.buffer.flush()
        sip = int(os.environ.get("FAKE_SIP", "0"))
        if sip > 0:
            sys.stdin.buffer.read(sip)
        sleep_until_killed()
    if os.environ.get("FAKE_DEAF") == "1":
        sleep_until_killed()
    while True:
        remaining = WINDOW_BYTES
        while remaining > 0:
            chunk = sys.stdin.buffer.read(remaining)
            if not chunk:
                return 0
            remaining -= len(chunk)
        if os.environ.get("FAKE_STALL") == "1":
            continue
        sys.stdout.buffer.write(
            reply_bytes(first, first_score, second, second_score))
        sys.stdout.buffer.flush()


if __name__ == "__main__":
    sys.exit(main())
