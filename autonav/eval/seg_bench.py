#!/usr/bin/env python3
"""3D semantic mapping benchmark (plan step 3a): replay recorded RGB-D keyframes (autonav.ros.keyframe_recorder)
through a perception pipeline into a SemanticMap3D and score it against the scene GT (InteriorGS labels.json).

Reported: object-level precision / recall (@0.5 m, @1.0 m, box) and recall of *seen* GT objects (eval_memory), plus
per-detection precision vs. viewing distance (is the 3DGS close-range blur / far-range size the problem?).
Pipelines: "m2" = the M2 node (Grounding DINO tiny boxes + nearest-cluster depth back-projection + multi-view votes).
Further pipelines (stronger detectors, SAM2 masks, CLIP re-scoring, voxel fusion) plug in via PIPELINES.

    .venv/bin/python -m autonav.eval.seg_bench --kf outputs/pointnav/840873_M_memory/kf \
        --labels data/InteriorGS/0016_840873/labels.json --pipeline m2 --out outputs/seg_bench/840873_m2
"""
from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict

import cv2
import numpy as np

from autonav.eval.eval_memory import GT_MAP, evaluate, load_gt
from autonav.memory.semantic_map3d import SemanticMap3D

DIST_BINS = [(0.3, 1.0), (1.0, 2.0), (2.0, 3.0), (3.0, 4.5), (4.5, 8.0)]


def load_kf(kf_dir, stride=1):
    idx = [json.loads(ln) for ln in open(os.path.join(kf_dir, "index.jsonl"))][::stride]
    for r in idx:
        rgb = cv2.imread(os.path.join(kf_dir, r["name"] + ".jpg"))[:, :, ::-1].copy()
        d = cv2.imread(os.path.join(kf_dir, r["name"] + "_depth.png"), cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000.0
        d[d == 0] = np.nan
        yield r, rgb, d, np.array(r["T"]), np.array(r["K"])


class M2Pipeline:
    """the M2 perception node, offline."""

    def __init__(self, box_thr=0.35):
        from autonav.perception.detector import GroundingDinoDetector

        self.det = GroundingDinoDetector(box_thr=box_thr)

    def detect(self, rgb, depth, T, K):
        from autonav.perception.detector import backproject_box

        out = []
        for d in self.det(rgb):
            bp = backproject_box(depth, K, d["box"], T)
            if bp is None:
                continue
            ctr, ext, _, info = bp
            out.append(dict(cls=d["cls"], score=d["score"], box=d["box"], center=ctr, extent=ext, dist=info["cam_dist"],
                            front_frac=info["front_frac"]))
        return out


class GatedPipeline(M2Pipeline):
    """M2 + distance gating: only detections viewed from GATE metres (the 3DGS views are blurred close up, and objects
    are small far away; per-detection precision peaks at 2-4.5 m)."""

    GATE = (1.2, 4.5)

    def __init__(self, model_id="IDEA-Research/grounding-dino-tiny", box_thr=0.35):
        from autonav.perception.detector import GroundingDinoDetector

        self.det = GroundingDinoDetector(model_id=model_id, box_thr=box_thr)

    def detect(self, rgb, depth, T, K):
        return [d for d in super().detect(rgb, depth, T, K) if self.GATE[0] <= d["dist"] <= self.GATE[1]]


class BasePipeline(GatedPipeline):
    """Grounding DINO base instead of tiny (+ gating)."""

    def __init__(self):
        super().__init__(model_id="IDEA-Research/grounding-dino-base", box_thr=0.35)


class SamPipeline(BasePipeline):
    """Grounding DINO base boxes -> SAM2.1 masks -> 3D points of the mask only (no background bleed from the box)."""

    def __init__(self):
        super().__init__()
        import torch
        from transformers import Sam2Model, Sam2Processor

        self.torch = torch
        self.sp = Sam2Processor.from_pretrained("facebook/sam2.1-hiera-large")
        self.sm = Sam2Model.from_pretrained("facebook/sam2.1-hiera-large").to("cuda").eval()

    def detect(self, rgb, depth, T, K):
        dets = self.det(rgb)
        if not dets:
            return []
        torch = self.torch
        boxes = [[list(map(float, d["box"])) for d in dets]]
        with torch.inference_mode():
            inp = self.sp(images=rgb, input_boxes=boxes, return_tensors="pt").to("cuda")
            out = self.sm(**inp, multimask_output=False)
            masks = self.sp.post_process_masks(out.pred_masks.cpu(), inp["original_sizes"])[0][:, 0].numpy() > 0
        res = []
        h, w = depth.shape
        for d, m in zip(dets, masks):
            vv, uu = np.nonzero(m)
            if len(vv) < 30:
                continue
            sel = np.random.default_rng(0).choice(len(vv), min(3000, len(vv)), replace=False)
            vv, uu = vv[sel], uu[sel]
            z = depth[vv, uu]
            ok = np.isfinite(z) & (z > 0.1) & (z < 8.0)
            if ok.sum() < 20:
                continue
            z, vv, uu = z[ok], vv[ok], uu[ok]
            zm = np.median(z)
            keep = np.abs(z - zm) < max(0.5, 0.3 * zm)  # drop mask pixels on the wall behind (mask edges)
            z, vv, uu = z[keep], vv[keep], uu[keep]
            if len(z) < 20:
                continue
            x = (uu - K[0, 2]) / K[0, 0] * z
            y = (vv - K[1, 2]) / K[1, 1] * z
            Pw = (T @ np.stack([x, y, z, np.ones_like(z)]))[:3].T
            lo, hi = np.percentile(Pw, 3, axis=0), np.percentile(Pw, 97, axis=0)
            dist = float(np.median(z))
            if not (self.GATE[0] <= dist <= self.GATE[1]):
                continue
            res.append(dict(cls=d["cls"], score=d["score"], box=d["box"], center=(lo + hi) / 2,
                            extent=np.maximum(hi - lo, 0.05), dist=dist, front_frac=1.0, points=Pw,
                            clip_p=d.get("clip_p", 0.0)))
        return res


class SplitPromptDetector:
    """Grounding DINO with the class phrases split into short prompts (long prompts dilute the text attention ->
    lower recall), run once per group; results merged with class-wise NMS."""

    GROUPS = [["chair", "stool", "armchair", "sofa", "bed"],
              ["table", "dining table", "coffee table", "desk", "nightstand", "cabinet", "wardrobe", "cupboard",
               "dresser", "bookshelf"],
              ["television", "potted plant", "lamp", "toilet", "refrigerator", "washing machine"]]

    def __init__(self, model_id, box_thr):
        from autonav.perception.detector import GroundingDinoDetector

        self.dets = []
        for g in self.GROUPS:
            d = GroundingDinoDetector(model_id=model_id, box_thr=box_thr) if not self.dets else None
            if d is None:  # share the model, only the prompt differs
                d = object.__new__(type(self.dets[0]))
                d.__dict__.update(self.dets[0].__dict__)
            d.phrases = sorted(g, key=len, reverse=True)
            d.prompt = ". ".join(d.phrases) + "."
            self.dets.append(d)

    def __call__(self, rgb):
        from autonav.perception.detector import _class_nms

        out = []
        for d in self.dets:
            out += d(rgb)
        return _class_nms(out)


class SamLowThrSplit(SamPipeline):
    """base + SAM2 + gating, box threshold 0.25 and split prompts (recall)."""

    def __init__(self):
        super().__init__()
        self.det = SplitPromptDetector("IDEA-Research/grounding-dino-base", 0.25)


class ClipVerifier:
    """re-score a detection crop with CLIP against all classes + common distractors (walls, doors, paintings ...):
    keep it only if its own class wins (precision on top of the high-recall detector)."""

    DISTRACT = ["a wall", "a door", "a floor", "a window", "a painting on the wall", "a curtain", "a mirror",
                "a ceiling", "a rug", "a picture frame"]
    NAMES = {"chair": "a chair", "table": "a table", "sofa": "a sofa", "bed": "a bed", "cabinet": "a cabinet",
             "tv": "a television", "plant": "a potted plant", "lamp": "a lamp", "toilet": "a toilet",
             "refrigerator": "a refrigerator", "washing_machine": "a washing machine"}

    def __init__(self, model_id="openai/clip-vit-large-patch14"):
        import torch
        from transformers import CLIPModel, CLIPProcessor

        self.torch = torch
        self.proc = CLIPProcessor.from_pretrained(model_id)
        self.model = CLIPModel.from_pretrained(model_id).to("cuda").eval()
        self.classes = list(self.NAMES)
        texts = [f"a photo of {self.NAMES[c]}" for c in self.classes] + [f"a photo of {d}" for d in self.DISTRACT]
        with torch.inference_mode():
            ti = self.proc(text=texts, return_tensors="pt", padding=True).to("cuda")
            te = self.model.get_text_features(**ti)
            te = getattr(te, "pooler_output", te)  # transformers 5 returns a model output
            self.te = te / te.norm(dim=-1, keepdim=True)

    def keep(self, rgb, dets, pad=0.15):
        if not dets:
            return []
        from PIL import Image as PImage
        h, w = rgb.shape[:2]
        crops = []
        for d in dets:
            x0, y0, x1, y1 = d["box"]
            bw, bh = x1 - x0, y1 - y0
            crops.append(PImage.fromarray(rgb[int(max(0, y0 - pad * bh)):int(min(h, y1 + pad * bh)),
                                              int(max(0, x0 - pad * bw)):int(min(w, x1 + pad * bw))]))
        with self.torch.inference_mode():
            ii = self.proc(images=crops, return_tensors="pt").to("cuda")
            ie = self.model.get_image_features(**ii)
            ie = getattr(ie, "pooler_output", ie)
            ie = ie / ie.norm(dim=-1, keepdim=True)
            pr = (100.0 * ie @ self.te.T).softmax(-1).cpu().numpy()
        out = []
        for d, p in zip(dets, pr):
            k = self.classes.index(d["cls"]) if d["cls"] in self.classes else None
            if k is not None and int(np.argmax(p)) == k:
                d["clip_p"] = float(p[k])
                out.append(d)
        return out


class SamSplitClip(SamLowThrSplit):
    """high-recall detector (base, thr 0.25, split prompts) + CLIP verification + SAM2 masks + gating."""

    def __init__(self):
        super().__init__()
        self.clip = ClipVerifier()
        raw = self.det
        self.det = lambda rgb: self.clip.keep(rgb, raw(rgb))
        self._rgb = None


class OwlDetector:
    """OWLv2 open-vocabulary detector, same output format as GroundingDinoDetector."""

    def __init__(self, model_id="google/owlv2-base-patch16-ensemble", thr=0.2):
        import torch
        from transformers import Owlv2ForObjectDetection, Owlv2Processor

        from autonav.perception.detector import CLASS_PROMPTS

        self.torch = torch
        self.proc = Owlv2Processor.from_pretrained(model_id)
        self.model = Owlv2ForObjectDetection.from_pretrained(model_id).to("cuda").eval()
        self.phr = [(c, p) for c, ps in CLASS_PROMPTS.items() for p in ps]
        self.thr = thr

    def __call__(self, rgb):
        from autonav.perception.detector import _class_nms

        torch = self.torch
        h, w = rgb.shape[:2]
        with torch.inference_mode():
            inp = self.proc(text=[[f"a photo of a {p}" for _, p in self.phr]], images=rgb, return_tensors="pt").to("cuda")
            out = self.model(**inp)
            S = max(h, w)  # OWLv2 pads to a square
            pp = getattr(self.proc, "post_process_object_detection", None) or self.proc.post_process_grounded_object_detection
            res = pp(out, threshold=self.thr, target_sizes=[(S, S)])[0]
        dets = []
        for b, s, l in zip(res["boxes"].cpu().numpy(), res["scores"].cpu().numpy(), res["labels"].cpu().numpy()):
            x0, y0, x1, y1 = [float(v) for v in b]
            x1, y1 = min(x1, w), min(y1, h)
            if (x1 - x0) * (y1 - y0) > 0.85 * w * h or x1 <= x0 or y1 <= y0:
                continue
            dets.append(dict(cls=self.phr[int(l)][0], score=float(s), box=(x0, y0, x1, y1), phrase=self.phr[int(l)][1]))
        return _class_nms(dets)


class OwlSam(SamPipeline):
    """OWLv2 + SAM2 + gating."""

    def __init__(self):
        super().__init__()
        self.det = OwlDetector()


PIPELINES = {"gdb_sam_split": SamLowThrSplit, "gdb_sam_split_clip": SamSplitClip, "owl_sam": OwlSam, "m2": M2Pipeline, "m2_gate": GatedPipeline, "gdb_gate": BasePipeline, "gdb_sam_gate": SamPipeline}


class VoxelFusion:
    """mask-level multi-view fusion: every detection's 3D mask points vote (score) for their class in VOX-sized voxels,
    counted once per frame; objects = 26-connected components of voxels whose winning class was seen in >= MIN_FRAMES
    frames, with >= MIN_VOX voxels."""

    VOX, MIN_FRAMES, MIN_VOX = 0.10, 2, 4

    def __init__(self):
        self.votes = defaultdict(lambda: defaultdict(float))  # voxel -> cls -> score sum
        self.frames = defaultdict(lambda: defaultdict(set))  # voxel -> cls -> frame ids

    def add(self, det, frame):
        if "points" not in det:
            return
        for v in {tuple(k) for k in np.floor(det["points"] / self.VOX).astype(int)}:
            self.votes[v][det["cls"]] += det["score"]
            self.frames[v][det["cls"]].add(frame)

    def objects(self):
        from scipy.ndimage import label

        by_cls = defaultdict(list)
        for v, cv in self.votes.items():
            c = max(cv, key=cv.get)
            if len(self.frames[v][c]) >= self.MIN_FRAMES:
                by_cls[c].append(v)
        out, oid = [], 0
        for c, vs in by_cls.items():
            V = np.array(vs)
            lo = V.min(0)
            G = np.zeros(V.max(0) - lo + 1, bool)
            G[tuple((V - lo).T)] = True
            lab, n = label(G, structure=np.ones((3, 3, 3)))
            for k in range(1, n + 1):
                idx = np.argwhere(lab == k)
                if len(idx) < self.MIN_VOX:
                    continue
                P = (idx + lo + 0.5) * self.VOX
                out.append(dict(id=oid, class_votes={c: float(len(idx))}, center=P.mean(0).tolist(),
                                extent=(P.max(0) - P.min(0) + self.VOX).tolist(), state="CONFIRMED"))
                oid += 1
        return out


class InstanceFusion:
    """instance-level fusion by 3D point overlap (ConceptGraphs-like): every instance keeps the VOX voxels of its mask
    points; a detection joins the instance whose voxel set overlaps it most (overlap / smaller set >= OV_JOIN),
    regardless of centre distance (so adjacent chairs stay apart, a bed seen from two sides joins up); instances of the
    same class overlapping >= OV_MERGE are merged at the end. Kept: >= MIN_FRAMES frames and >= MIN_VOX voxels."""

    VOX, OV_JOIN, OV_MERGE, MIN_FRAMES, MIN_VOX = 0.05, 0.25, 0.5, 2, 20

    def __init__(self):
        self.inst = []  # dict(vox=set, votes={cls: score}, frames=set)

    def _ov(self, a, b):
        return len(a & b) / max(1, min(len(a), len(b)))

    def add(self, det, frame):
        if "points" not in det or len(det["points"]) < 10:
            return
        V = {tuple(k) for k in np.floor(det["points"] / self.VOX).astype(int)}
        best, bo = None, self.OV_JOIN
        for it in self.inst:
            o = self._ov(V, it["vox"])
            if o >= bo:
                best, bo = it, o
        if best is None:
            best = dict(vox=set(), votes=defaultdict(float), frames=set())
            self.inst.append(best)
        best["vox"] |= V
        best["votes"][det["cls"]] += det["score"]
        best["frames"].add(frame)

    def objects(self):
        changed = True
        while changed:
            changed = False
            for i, a in enumerate(self.inst):
                ca = max(a["votes"], key=a["votes"].get)
                for b in self.inst[i + 1:]:
                    if max(b["votes"], key=b["votes"].get) == ca and self._ov(a["vox"], b["vox"]) >= self.OV_MERGE:
                        a["vox"] |= b["vox"]
                        a["frames"] |= b["frames"]
                        for k, v in b["votes"].items():
                            a["votes"][k] += v
                        self.inst.remove(b)
                        changed = True
                        break
                if changed:
                    break
        out = []
        for k, it in enumerate(self.inst):
            if len(it["frames"]) < self.MIN_FRAMES or len(it["vox"]) < self.MIN_VOX:
                continue
            P = (np.array(list(it["vox"])) + 0.5) * self.VOX
            lo, hi = np.percentile(P, 5, axis=0), np.percentile(P, 95, axis=0)
            c = max(it["votes"], key=it["votes"].get)
            out.append(dict(id=k, class_votes={c: float(it["votes"][c])}, center=((lo + hi) / 2).tolist(),
                            extent=(hi - lo + self.VOX).tolist(), state="CONFIRMED"))
        return out


def nearest_gt(det, gt, thr=1.0):
    best = None
    for g in gt:
        if g["cls"] != det["cls"]:
            continue
        dd = float(np.linalg.norm(np.asarray(det["center"])[:2] - np.asarray(g["center"])[:2]))
        if dd <= thr and (best is None or dd < best[0]):
            best = (dd, g)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kf", required=True, nargs="+", help="one or more kf directories (same scene)")
    ap.add_argument("--labels", required=True)
    ap.add_argument("--pipeline", default="m2", choices=sorted(PIPELINES))
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--fusion", default="m2", choices=["m2", "voxel", "instance"], help="SemanticMap3D (M2) or voxel fusion")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    pipe = PIPELINES[a.pipeline]()
    mem = SemanticMap3D()
    vox = VoxelFusion() if a.fusion == "voxel" else (InstanceFusion() if a.fusion == "instance" else None)
    gt = load_gt(a.labels)
    kf_log, dets_log, t_det = [], [], []
    K0 = None
    for kd in a.kf:
        for r, rgb, depth, T, K in load_kf(kd, a.stride):
            K0 = K
            t0 = time.monotonic()
            dets = pipe.detect(rgb, depth, T, K)
            t_det.append(time.monotonic() - t0)
            fwd = T[:3, 2]
            cam_pose = (T[0, 3], T[1, 3], T[2, 3], float(np.arctan2(fwd[1], fwd[0])))
            for d in dets:
                if vox is not None:
                    vox.add(d, r["name"])
                mem.add_detection(d["cls"], d["score"], d["center"], d["extent"], cam_pose, now=r["t"])
                m = nearest_gt(d, gt)
                dets_log.append(dict(frame=r["name"], cls=d["cls"], score=round(d["score"], 3), dist=round(d["dist"], 2),
                                     center=[round(float(v), 3) for v in np.asarray(d["center"])[:3]],
                                     extent=[round(float(v), 3) for v in np.asarray(d["extent"])[:3]], t=r["t"],
                                     cam_pose=[round(float(v), 4) for v in cam_pose],
                                     box=[round(float(v), 1) for v in d["box"]],
                                     tp=m is not None, err=round(m[0], 3) if m else None))
            mem.end_frame(T, K, (rgb.shape[1], rgb.shape[0]), depth, now=r["t"])
            kf_log.append(dict(t=r["t"], T=T.tolist(),
                               depth_ds=np.nan_to_num(depth[::8, ::8], nan=-1).round(2).tolist()))
    mem.save(a.out + "_memory.json")
    if vox is not None:  # evaluate the voxel-fused objects instead
        json.dump(dict(next_id=0, landmarks=vox.objects()), open(a.out + "_memory.json", "w"))
    json.dump(dict(K=K0.tolist() if K0 is not None else None, keyframes=kf_log), open(a.out + "_keyframes.json", "w"))
    rows, summary, preds, gtv = evaluate(a.out + "_memory.json", a.labels, a.out + "_keyframes.json")
    # per-detection precision vs. distance
    by = defaultdict(lambda: [0, 0])
    for d in dets_log:
        for lo, hi in DIST_BINS:
            if lo <= d["dist"] < hi:
                by[(lo, hi)][0] += 1
                by[(lo, hi)][1] += d["tp"]
    lines = [f"pipeline {a.pipeline} fusion {a.fusion}: {len(kf_log)} keyframes, {len(dets_log)} detections, "
             f"{np.mean(t_det) * 1000:.0f} ms/frame",
             f"memory (confirmed): P@1.0 {summary.get('prec@1.0')}, R@1.0 {summary.get('rec@1.0')}, "
             f"R_seen@1.0 {summary.get('rec_seen@1.0')}, P@box {summary.get('prec@box')}, "
             f"R_seen@box {summary.get('rec_seen@box')}",
             "per-detection precision (same class GT within 1 m) vs. viewing distance:"]
    for lo, hi in DIST_BINS:
        n, tp = by[(lo, hi)]
        lines.append(f"  {lo:.1f}-{hi:.1f} m: {tp}/{n} = {tp / n:.0%}" if n else f"  {lo:.1f}-{hi:.1f} m: -")
    lines.append(f"{'class':>16} {'pred':>4} {'gt':>3} {'seen':>4} | {'P@1.0':>6} {'R_seen':>6}")
    for r in rows:
        lines.append(f"{r['cls']:>16} {r['n_pred']:4d} {r['n_gt']:3d} {r['n_gt_seen']:4d} | "
                     f"{str(r.get('prec@1.0')):>6} {str(r.get('rec_seen@1.0')):>6}")
    txt = "\n".join(lines)
    print(txt)
    open(a.out + "_summary.txt", "w").write(txt + "\n")
    json.dump(dict(summary=summary, rows=rows, detections=dets_log), open(a.out + "_metrics.json", "w"))


if __name__ == "__main__":
    main()
