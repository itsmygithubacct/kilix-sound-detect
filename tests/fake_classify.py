#!/usr/bin/env python3
"""A classifier that answers without a model, for the protocol test.

Reports two classes so the caller's ordering can be checked, and takes
both from the environment so one script serves several cases.
"""
import os
import struct
import sys

ROWS, COLUMNS = 20, 6
WINDOW_BYTES = 16000 * 2


def main():
    first = float(os.environ.get("FAKE_CLASS", "2"))
    first_score = float(os.environ.get("FAKE_SCORE", "0.8"))
    second = float(os.environ.get("FAKE_CLASS_2", "0"))
    second_score = float(os.environ.get("FAKE_SCORE_2", "0.4"))
    while True:
        remaining = WINDOW_BYTES
        while remaining > 0:
            chunk = sys.stdin.buffer.read(remaining)
            if not chunk:
                return 0
            remaining -= len(chunk)
        rows = [0.0] * (ROWS * COLUMNS)
        # Deliberately weakest first: the caller sorts, and a test that
        # feeds it pre-sorted input would never find out.
        rows[0], rows[1] = second, second_score
        rows[COLUMNS], rows[COLUMNS + 1] = first, first_score
        sys.stdout.buffer.write(struct.pack("<%df" % (ROWS * COLUMNS), *rows))
        sys.stdout.buffer.flush()


if __name__ == "__main__":
    sys.exit(main())
