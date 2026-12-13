"""3D semantic object memory with multi-view fusion.

Ported from EmbodiedAgent ``laptop/slam/semantic_map.py`` (2D, ground-plane projection) and extended to 3D:
each detection arrives already back-projected with depth, as a 3D box (center + extent) in the map frame.

- class: confidence-weighted vote histogram (single-frame misclassifications are outvoted)
- geometry: per-landmark robust fusion (median of observation centers / extents)
- state: TENTATIVE until >= confirm_min_obs detections from >= confirm_min_viewpoints distinct viewpoints
- negative evidence: a landmark that should be visible (in FOV, in range, not occluded per the depth image)
  but is not detected gets a miss; CONFIRMED is demoted after miss_demote misses, TENTATIVE pruned after
  miss_prune misses or when stale
- extras over the 2D version: bbox size, support guess (floor / on <object> / wall-mounted),
  first_seen / last_seen, per-landmark view count, save/load JSON
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field

import numpy as np

TENTATIVE = "TENTATIVE"
CONFIRMED = "CONFIRMED"


@dataclass
class FusionConfig:
    gate_min_m: float = 0.45  # association radius (center distance), at least this ...
    gate_size_frac: float = 0.5  # ... or this fraction of the landmark's horizontal size
    max_observations: int = 40
    confirm_min_obs: int = 3
    confirm_min_viewpoints: int = 2
    viewpoint_min_dist_m: float = 0.3
    viewpoint_min_angle_rad: float = 0.35
    tentative_stale_sec: float = 60.0  # sim seconds
    miss_demote: int = 6
    miss_prune: int = 6
    max_range_m: float = 6.0  # detections farther than this are ignored
    visible_range_m: float = 4.0  # negative evidence only within this range
    occlusion_margin_m: float = 0.35
    # small, often adjacent instances (chairs around a table, chandeliers, plants): a fixed tight gate and no
    # footprint-overlap merging - the size-proportional gate otherwise snowballs (two chairs merge -> bigger box ->
    # bigger gate -> the next chair merges too)
    small_classes: tuple = ("chair", "lamp", "plant", "tv", "toilet")
    gate_small_m: float = 0.3
    merge_small_overlap: float = 0.7
    gate_max_m: float = 1.0
    # alternative confirmation paths (0 = off): >= confirm_alt_views distinct viewpoints (with >= 2 observations), or
    # >= confirm_strong observations from high-confidence (e.g. CLIP-verified) detections
    confirm_alt_views: int = 0
    confirm_strong: int = 0


@dataclass
class Observation:
    center: np.ndarray  # (3,) map frame
    extent: np.ndarray  # (3,) axis-aligned size in the map frame
    cls: str
    score: float
    cam_pose: tuple  # (x, y, z, yaw) of the camera
    t: float


@dataclass
class Landmark:
    id: int
    class_votes: dict = field(default_factory=dict)
    observations: list = field(default_factory=list)
    center: np.ndarray = field(default_factory=lambda: np.zeros(3))
    extent: np.ndarray = field(default_factory=lambda: np.zeros(3))
    state: str = TENTATIVE
    miss_count: int = 0
    hits: int = 0
    strong: int = 0  # observations from high-confidence detections (e.g. CLIP-verified)
    first_seen: float = 0.0
    last_seen: float = 0.0
    support: str = "unknown"

    @property
    def label(self) -> str:
        return max(self.class_votes, key=self.class_votes.get) if self.class_votes else "?"

    @property
    def confidence(self) -> float:
        tot = sum(self.class_votes.values())
        return self.class_votes[self.label] / tot if tot > 0 else 0.0

    @property
    def size_xy(self) -> float:
        return float(max(self.extent[0], self.extent[1]))


def _distinct(p, q, dmin, amin) -> bool:
    if math.hypot(p[0] - q[0], p[1] - q[1]) >= dmin:
        return True
    da = abs(math.atan2(math.sin(p[3] - q[3]), math.cos(p[3] - q[3])))
    return da >= amin


def count_viewpoints(poses, dmin, amin) -> int:
    reps = []
    for p in poses:
        if all(_distinct(p, r, dmin, amin) for r in reps):
            reps.append(p)
    return len(reps)


class SemanticMap3D:
    def __init__(self, config: FusionConfig | None = None):
        self.cfg = config or FusionConfig()
        self.landmarks: dict[int, Landmark] = {}
        self._next_id = 1
        self._updated: set[int] = set()

    # ---------------- ingest ----------------
    def add_detection(self, cls: str, score: float, center, extent, cam_pose, now: float | None = None,
                      strong: bool = False):
        """Fuse one detection (already a 3D box in the map frame). ``cam_pose`` = (x, y, z, yaw)."""
        now = time.time() if now is None else now
        center = np.asarray(center, float)
        extent = np.asarray(extent, float)
        if math.hypot(center[0] - cam_pose[0], center[1] - cam_pose[1]) > self.cfg.max_range_m:
            return None
        obs = Observation(center, extent, str(cls), float(score), tuple(cam_pose), now)
        lm = self._associate(center, cls)
        if lm is None:
            lm = Landmark(id=self._next_id, first_seen=now)
            self.landmarks[lm.id] = lm
            self._next_id += 1
        lm.observations.append(obs)
        if len(lm.observations) > self.cfg.max_observations:
            lm.observations.pop(0)
        lm.class_votes[obs.cls] = lm.class_votes.get(obs.cls, 0.0) + obs.score
        lm.hits += 1
        lm.strong += int(strong)
        lm.last_seen = now
        lm.miss_count = max(0, lm.miss_count - 1)
        self._refit(lm)
        self._updated.add(lm.id)
        return lm

    def _associate(self, center, cls):
        """Nearest landmark within its gate; a same-class candidate wins over a nearer other-class one only
        when both are inside the gate (keeps a chair next to a table separate, merges re-detections)."""
        best, best_d, best_same, best_same_d = None, 1e9, None, 1e9
        for lm in self.landmarks.values():
            if lm.label in self.cfg.small_classes or cls in self.cfg.small_classes:
                gate = self.cfg.gate_small_m
            else:
                gate = min(self.cfg.gate_max_m, max(self.cfg.gate_min_m, self.cfg.gate_size_frac * lm.size_xy))
            d = float(np.linalg.norm((lm.center - center)[:2]))
            dz = abs(lm.center[2] - center[2])
            if d > gate or dz > max(0.5, lm.extent[2]):
                continue
            if d < best_d:
                best, best_d = lm, d
            if lm.label == cls and d < best_same_d:
                best_same, best_same_d = lm, d
        return best_same or best

    def _refit(self, lm: Landmark):
        # Each view sees only part of a large object (its visible surface), so the fused box is the robust
        # union of the per-view boxes (20th / 80th percentile of their min / max corners), not the median center.
        lo = np.array([o.center - o.extent / 2 for o in lm.observations])
        hi = np.array([o.center + o.extent / 2 for o in lm.observations])
        if len(lm.observations) >= 3:
            blo, bhi = np.percentile(lo, 20, axis=0), np.percentile(hi, 80, axis=0)
        else:
            blo, bhi = np.median(lo, axis=0), np.median(hi, axis=0)
        bhi = np.maximum(bhi, blo + 0.05)
        lm.center = (blo + bhi) / 2
        lm.extent = bhi - blo
        n_views = count_viewpoints([o.cam_pose for o in lm.observations], self.cfg.viewpoint_min_dist_m,
                                   self.cfg.viewpoint_min_angle_rad)
        by_obs = len(lm.observations) >= self.cfg.confirm_min_obs and n_views >= self.cfg.confirm_min_viewpoints
        by_views = self.cfg.confirm_alt_views > 0 and n_views >= self.cfg.confirm_alt_views and len(lm.observations) >= 2
        by_strong = self.cfg.confirm_strong > 0 and lm.strong >= self.cfg.confirm_strong
        if lm.state == TENTATIVE and (by_obs or by_views or by_strong):
            lm.state = CONFIRMED
            lm.miss_count = 0

    # ---------------- per-frame bookkeeping ----------------
    def end_frame(self, T_map_cam: np.ndarray, K: np.ndarray, image_wh, depth: np.ndarray | None,
                  now: float | None = None):
        """Negative evidence + pruning. T_map_cam: 4x4 optical-frame pose (z forward). depth: HxW meters."""
        now = time.time() if now is None else now
        w, h = image_wh
        T_cam_map = np.linalg.inv(T_map_cam)
        for lm in list(self.landmarks.values()):
            if lm.id in self._updated:
                continue
            if self._expected_visible(lm, T_cam_map, K, w, h, depth):
                lm.miss_count += 1
            if lm.state == CONFIRMED and lm.miss_count >= self.cfg.miss_demote:
                lm.state = TENTATIVE
                lm.miss_count = 0
            elif lm.state == TENTATIVE and (lm.miss_count >= self.cfg.miss_prune
                                            or now - lm.last_seen > self.cfg.tentative_stale_sec):
                del self.landmarks[lm.id]
        self._updated.clear()
        self._merge_overlapping()
        self._update_support()

    def _merge_overlapping(self):
        """Merge same-class landmarks whose footprints overlap (a big object seen from different sides first
        creates several landmarks; they converge once their fused boxes grow into each other)."""
        changed = True
        while changed:
            changed = False
            lms = sorted(self.landmarks.values(), key=lambda l: -l.hits)
            for i, a in enumerate(lms):
                for b in lms[i + 1:]:
                    if a.label != b.label or b.id not in self.landmarks or a.id not in self.landmarks:
                        continue
                    ov = np.minimum(a.center + a.extent / 2, b.center + b.extent / 2) - \
                        np.maximum(a.center - a.extent / 2, b.center - b.extent / 2)
                    inter = max(0.0, ov[0]) * max(0.0, ov[1])
                    smaller = min(a.extent[0] * a.extent[1], b.extent[0] * b.extent[1])
                    thr = self.cfg.merge_small_overlap if a.label in self.cfg.small_classes else 0.3
                    if smaller > 0 and inter / smaller > thr and ov[2] > 0:
                        a.observations = (a.observations + b.observations)[-self.cfg.max_observations:]
                        for k, v in b.class_votes.items():
                            a.class_votes[k] = a.class_votes.get(k, 0.0) + v
                        a.hits += b.hits
                        a.first_seen = min(a.first_seen, b.first_seen)
                        a.last_seen = max(a.last_seen, b.last_seen)
                        a.state = CONFIRMED if CONFIRMED in (a.state, b.state) else a.state
                        del self.landmarks[b.id]
                        self._refit(a)
                        changed = True
                        break
                if changed:
                    break

    def _expected_visible(self, lm, T_cam_map, K, w, h, depth) -> bool:
        p = T_cam_map[:3, :3] @ lm.center + T_cam_map[:3, 3]
        if p[2] <= 0.2 or p[2] > self.cfg.visible_range_m:
            return False
        u, v = K[0, 0] * p[0] / p[2] + K[0, 2], K[1, 1] * p[1] / p[2] + K[1, 2]
        m = 0.1 * min(w, h)  # require some margin inside the image
        if not (m <= u < w - m and m <= v < h - m):
            return False
        if depth is not None:
            d = depth[int(v), int(u)]
            if np.isfinite(d) and d + self.cfg.occlusion_margin_m + 0.5 * lm.size_xy < p[2]:
                return False  # something is in front of it
        return True

    def _update_support(self):
        lms = list(self.landmarks.values())
        for lm in lms:
            bottom = lm.center[2] - lm.extent[2] / 2
            if bottom < 0.15:
                lm.support = "floor"
                continue
            best = None
            for o in lms:
                if o is lm:
                    continue
                top = o.center[2] + o.extent[2] / 2
                if abs(top - bottom) < 0.2 and np.all(np.abs((o.center - lm.center)[:2]) < o.extent[:2] / 2 + 0.1):
                    best = o
            lm.support = f"on {best.label} #{best.id}" if best else ("wall/hanging" if bottom > 1.2 else "elevated")

    # ---------------- output ----------------
    def snapshot(self, confirmed_only=False) -> list:
        out = []
        for lm in list(self.landmarks.values()):
            if confirmed_only and lm.state != CONFIRMED:
                continue
            out.append(dict(id=lm.id, label=lm.label, state=lm.state, confidence=round(lm.confidence, 3),
                            center=[round(float(v), 3) for v in lm.center],
                            extent=[round(float(v), 3) for v in lm.extent], support=lm.support,
                            hits=lm.hits, n_obs=len(lm.observations),
                            n_views=count_viewpoints([o.cam_pose for o in lm.observations],
                                                     self.cfg.viewpoint_min_dist_m, self.cfg.viewpoint_min_angle_rad),
                            first_seen=round(lm.first_seen, 2), last_seen=round(lm.last_seen, 2),
                            class_votes={k: round(v, 3) for k, v in lm.class_votes.items()}))
        return out

    def query(self, label: str, confirmed_only=True) -> list:
        return [d for d in self.snapshot(confirmed_only) if d["label"] == label]

    # ---------------- persistence ----------------
    def save(self, path: str):
        data = {"next_id": self._next_id, "landmarks": []}
        for lm in self.landmarks.values():
            data["landmarks"].append(dict(
                id=lm.id, class_votes=lm.class_votes, center=lm.center.tolist(), extent=lm.extent.tolist(),
                state=lm.state, miss_count=lm.miss_count, hits=lm.hits, first_seen=lm.first_seen,
                last_seen=lm.last_seen, support=lm.support,
                observations=[dict(center=o.center.tolist(), extent=o.extent.tolist(), cls=o.cls, score=o.score,
                                   cam_pose=list(o.cam_pose), t=o.t) for o in lm.observations]))
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=1)

    @classmethod
    def load(cls, path: str, config: FusionConfig | None = None) -> "SemanticMap3D":
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        m = cls(config)
        m._next_id = data.get("next_id", 1)
        for d in data.get("landmarks", []):
            lm = Landmark(id=d["id"], class_votes={k: float(v) for k, v in d["class_votes"].items()},
                          center=np.asarray(d["center"], float), extent=np.asarray(d["extent"], float),
                          state=d["state"], miss_count=d.get("miss_count", 0), hits=d.get("hits", 0),
                          first_seen=d.get("first_seen", 0.0), last_seen=d.get("last_seen", 0.0),
                          support=d.get("support", "unknown"),
                          observations=[Observation(np.asarray(o["center"], float), np.asarray(o["extent"], float),
                                                    o["cls"], o["score"], tuple(o["cam_pose"]), o["t"])
                                        for o in d.get("observations", [])])
            m.landmarks[lm.id] = lm
        return m


def _weighted_median(X: np.ndarray, w: np.ndarray) -> np.ndarray:
    out = np.empty(X.shape[1])
    for j in range(X.shape[1]):
        idx = np.argsort(X[:, j])
        cw = np.cumsum(w[idx])
        out[j] = X[idx[np.searchsorted(cw, cw[-1] / 2)], j]
    return out
