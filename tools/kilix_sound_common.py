"""Shared sound ontology and float32 event threshold policy."""
from decimal import Decimal
import io
import math
from pathlib import Path
import re
import struct

# Must match ksd_class in kilix_sound_detect.h: the id is the wire
# contract, the name is what the C side prints.
CLASSES = ["speech", "shout", "dog", "glass", "alarm", "siren", "gunshot",
           "vehicle", "knock"]

# AudioSet display names per kilix class.  A group scores as its loudest
# member, because "Bark" and "Bow-wow" are the same dog and summing them
# would make a confident dog out of two uncertain ones.
GROUPS = {
    "speech": ["Speech", "Child speech, kid speaking", "Conversation",
               "Narration, monologue"],
    "shout": ["Shout", "Bellow", "Whoop", "Yell", "Children shouting",
              "Screaming"],
    "dog": ["Dog", "Bark", "Yip", "Howl", "Bow-wow", "Growling",
            "Whimper (dog)"],
    "glass": ["Glass", "Chink, clink", "Shatter", "Breaking"],
    "alarm": ["Alarm", "Alarm clock", "Buzzer", "Smoke detector, smoke alarm",
              "Fire alarm", "Car alarm"],
    "siren": ["Siren", "Civil defense siren", "Police car (siren)",
              "Ambulance (siren)", "Fire engine, fire truck (siren)",
              "Emergency vehicle"],
    "gunshot": ["Gunshot, gunfire", "Machine gun", "Fusillade",
                "Artillery fire", "Cap gun"],
    "vehicle": ["Vehicle", "Car", "Truck", "Bus", "Motorcycle",
                "Car passing by", "Motor vehicle (road)"],
    "knock": ["Knock", "Door", "Doorbell", "Ding-dong", "Slam"],
}


def threshold(value):
    """Use the same finite float32 policy values as the C listener."""
    original = value
    value = float(value)
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("threshold must be finite and between 0 and 1")
    if (value == 0 and isinstance(original, str) and Decimal(original) != 0) or 0 < value < 2 ** -126:
        raise ValueError("subnormal thresholds are unsupported")
    return struct.unpack("<f", struct.pack("<f", value))[0]


def thresholds(path=None, fallback=0.5):
    result = dict.fromkeys(CLASSES, threshold(fallback))
    seen = set()
    if path:
        for line in io.BytesIO(Path(path).read_bytes()):
            if len(line) > 255 or b"\0" in line:
                raise ValueError("invalid threshold line")
            text = line.decode("utf-8").strip(" \t\r\n\v\f")
            if not text or text.startswith("#"):
                continue
            if text.count("=") != 1:
                raise ValueError("expected class=score")
            name, value = (part.strip(" \t\r\n\v\f") for part in text.split("="))
            if name not in result or name in seen:
                raise ValueError("unknown or duplicate threshold class")
            if not re.fullmatch(r"[0-9+.eE-]+", value):
                raise ValueError("expected a decimal threshold")
            result[name] = threshold(value)
            seen.add(name)
    return result
