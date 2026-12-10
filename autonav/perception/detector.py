"""Open-vocabulary detector (Grounding DINO tiny via Hugging Face transformers) + depth back-projection."""
from __future__ import annotations

import numpy as np
import torch

# canonical class -> prompt phrases (Grounding DINO is prompted with all phrases; hits map back to the class)
CLASS_PROMPTS = {
    "chair": ["chair", "stool", "armchair"],
    "table": ["table", "dining table", "coffee table", "desk", "nightstand"],
    "sofa": ["sofa"],
    "bed": ["bed"],
    "cabinet": ["cabinet", "wardrobe", "cupboard", "dresser", "bookshelf"],
    "tv": ["television"],
    "plant": ["potted plant"],
    "lamp": ["lamp"],
    "toilet": ["toilet"],
    "refrigerator": ["refrigerator"],
    "washing_machine": ["washing machine"],
}


# stricter thresholds for classes with many look-alikes indoors (black glass door panels / mirrors -> "television")
CLASS_MIN_SCORE = {"tv": 0.55}


class GroundingDinoDetector:
    def __init__(self, model_id="IDEA-Research/grounding-dino-tiny", device="cuda", box_thr=0.35, text_thr=0.3):
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self.device = device
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(device).eval()
        self.box_thr, self.text_thr = box_thr, text_thr
        self.phrase_to_class = {p: c for c, ps in CLASS_PROMPTS.items() for p in ps}
        # longest phrases first so "dining table" wins over "table" when mapping labels back
        self.phrases = sorted(self.phrase_to_class, key=len, reverse=True)
        self.prompt = ". ".join(self.phrases) + "."

    def _to_class(self, text: str):
        text = text.strip().lower()
        for p in self.phrases:
            if p in text:
                return self.phrase_to_class[p]
        return None

    @torch.inference_mode()
    def __call__(self, rgb: np.ndarray):
        """rgb HxWx3 uint8 -> list of dict(cls, score, box=(x0,y0,x1,y1), phrase)."""
        h, w = rgb.shape[:2]
        inputs = self.processor(images=rgb, text=self.prompt, return_tensors="pt").to(self.device)
        out = self.model(**inputs)
        res = self.processor.post_process_grounded_object_detection(
            out, inputs.input_ids, threshold=self.box_thr, text_threshold=self.text_thr, target_sizes=[(h, w)]
        )[0]
        labels = res.get("text_labels", res.get("labels"))
        dets = []
        for box, score, lab in zip(res["boxes"].cpu().numpy(), res["scores"].cpu().numpy(), labels):
            cls = self._to_class(str(lab))
            if cls is None:
                continue
            x0, y0, x1, y1 = box
            if (x1 - x0) * (y1 - y0) > 0.85 * w * h:  # whole-image boxes are almost always wrong
                continue
            if score < CLASS_MIN_SCORE.get(cls, 0.0):
                continue
            dets.append(dict(cls=cls, score=float(score), box=(float(x0), float(y0), float(x1), float(y1)),
                             phrase=str(lab)))
        return _class_nms(dets)


def _iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def _class_nms(dets, thr=0.6):
    dets = sorted(dets, key=lambda d: -d["score"])
    keep = []
    for d in dets:
        if all(_iou(d["box"], k["box"]) < thr for k in keep if k["cls"] == d["cls"]):
            keep.append(d)
    return keep


def backproject_box(depth: np.ndarray, K: np.ndarray, box, T_map_cam: np.ndarray, max_range=6.0):
    """Back-project the object inside a 2D box to a 3D axis-aligned box in the map frame.

    Uses the depth pixels of the box's inner region, keeps the nearest depth cluster (the object, not the wall
    behind it), and returns (center(3), extent(3), n_points, info) or None; info = front_frac (share of the box
    covered by that cluster) and cam_dist (median depth of the object, m).
    """
    h, w = depth.shape
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    # inner 70% of the box to reduce background bleed
    u0, u1 = int(max(0, x0 + 0.15 * bw)), int(min(w, x1 - 0.15 * bw))
    v0, v1 = int(max(0, y0 + 0.15 * bh)), int(min(h, y1 - 0.15 * bh))
    if u1 - u0 < 3 or v1 - v0 < 3:
        return None
    step = max(1, int(np.sqrt((u1 - u0) * (v1 - v0) / 3000)))
    vv, uu = np.mgrid[v0:v1:step, u0:u1:step]
    d = depth[vv, uu]
    ok = np.isfinite(d) & (d > 0.1) & (d < max_range)
    if ok.sum() < 10:
        return None
    d, uu, vv = d[ok], uu[ok], vv[ok]
    # nearest cluster: within 0.6 m (or 25% of the distance) of the 20th percentile depth
    n_valid = len(d)
    d20 = np.percentile(d, 20)
    m = d < d20 + max(0.6, 0.25 * d20)
    d, uu, vv = d[m], uu[m], vv[m]
    front_frac = len(d) / max(1, n_valid)  # share of the box that is the object (vs. background behind it)
    if len(d) < 10:
        return None
    x = (uu - K[0, 2]) / K[0, 0] * d
    y = (vv - K[1, 2]) / K[1, 1] * d
    P = np.stack([x, y, d, np.ones_like(d)], axis=0)
    Pw = (T_map_cam @ P)[:3].T
    lo, hi = np.percentile(Pw, 5, axis=0), np.percentile(Pw, 95, axis=0)
    # the inner-box crop shrinks the extent; grow it back roughly
    ext = (hi - lo) / 0.7
    ctr = (lo + hi) / 2
    cam_dist = float(np.median(d))
    return ctr, np.maximum(ext, 0.05), int(len(d)), dict(front_frac=float(front_frac), cam_dist=cam_dist)
