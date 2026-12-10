"""Strict arrival verification for object search.

An object counts as found only if, in a keyframe taken after arrival (and after turning to face it), the detector
reports that class
  - with the box center in the central 40 % of the image width (it is in front of the robot),
  - at 0.5 - 1.5 m (median depth of the object's pixels),
  - mostly unoccluded (>= 35 % of the box is the object's own depth cluster, not something in front / behind),
  - at a 3D position within 1.0 m of the memory landmark we navigated to (or of its footprint for big objects).
"""
from __future__ import annotations

import json
import math
from collections import deque

CENTER_BAND = (0.30, 0.70)
DIST_RANGE = (0.5, 1.5)
MIN_FRONT_FRAC = 0.35


class ArrivalVerifier:
    def __init__(self, maxlen=40):
        self.frames = deque(maxlen=maxlen)

    def on_msg(self, msg_data: str):
        self.frames.append(json.loads(msg_data))

    def check(self, cls: str, lm: dict, t_after: float):
        half = 0.5 * max(lm["extent"][0], lm["extent"][1]) if lm.get("extent") else 0.0
        for f in reversed(self.frames):
            if f["t"] < t_after:
                break
            for d in f["dets"]:
                if d["cls"] != cls:
                    continue
                if not (CENTER_BAND[0] <= d["cx_frac"] <= CENTER_BAND[1]):
                    continue
                if not (DIST_RANGE[0] <= d["dist"] <= DIST_RANGE[1]):
                    continue
                if d["front_frac"] < MIN_FRONT_FRAC:
                    continue
                if math.hypot(d["center"][0] - lm["center"][0], d["center"][1] - lm["center"][1]) > 1.0 + half:
                    continue
                return dict(d, t=f["t"])
        return None

    def latest_t(self):
        return self.frames[-1]["t"] if self.frames else None
