"""Annotated video of a semantic-navigation run (CPU only).

Every frame: a banner (task number, the instruction, target class, elapsed time, state; after the task: the dog's
report and the verdict with its reason) over [follow cam | head RGB | nav map]. The nav map is the PointNav panel
(costmaps, plan, trajectory, L1 scan, local inset) plus the semantic memory as boxes:
  red    = the object the dog chose            green  = correct targets (dataset labels, for the viewer)
  orange = remembered objects of the asked class (and the anchor class)   grey = other remembered objects
and, after a report, a yellow arrow from the dog along the reported direction and distance.
Each task ends with a 2 s hold on its verdict.

  python -m autonav.semantic_nav.video outputs/semnav/840873_rep_cold_safeexplore [--memory_init M.json]

Own-memory runs show the run's final memory (perception/memory_snapshot.json) plus the pre-built memory; objects not
from the pre-built memory appear at their first_seen time. Objects pruned during the run are not shown (their chosen
centre is still the red star).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from autonav.pointnav import evaluate as E

FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
FONT_B = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
BANNER = 96
HOLD_S = 2.0
WHY = {"wrong_target": "认错物体", "not_found": "没找到（记忆里没有）", "report_error": "报告误差超限",
       "navigation": "导航失败", "fall": "摔倒", "timeout": "超时"}
CLS_ZH = {"cabinet": "柜子", "lamp": "灯", "plant": "绿植", "chair": "椅子", "table": "桌子", "bed": "床",
          "toilet": "马桶", "sofa": "沙发", "tv": "电视", "washing_machine": "洗衣机"}
STATE_ZH = {"navigating": "前往目标", "exploring": "探索中", "recovering": "脱困中", "claimed": "已到达并报告",
            "not_found": "报告：没找到"}


def _label(lm):
    if lm.get("label"):
        return lm["label"]
    v = lm.get("class_votes") or {}
    return max(v, key=v.get) if v else "?"


def _box(lm):
    if "lo" in lm and "hi" in lm:
        return lm["lo"][0], lm["lo"][1], lm["hi"][0], lm["hi"][1]
    cx, cy, ex, ey = lm["center"][0], lm["center"][1], lm["extent"][0], lm["extent"][1]
    return cx - ex / 2, cy - ey / 2, cx + ex / 2, cy + ey / 2


def load_memory(run_dir, tasks, memory_init=None):
    """list of dict(id, label, box, state, t_show) (t_show: sim time from which it is shown)"""
    if os.path.basename(run_dir.rstrip("/")).split("_", 1)[1].startswith("gt"):
        return [dict(id=str(l["id"]), label=_label(l), box=_box(l), state="CONFIRMED", t_show=-1.0)
                for l in tasks["memory_gt"]], True
    init = {}
    if memory_init and os.path.exists(memory_init):
        m = json.load(open(memory_init))
        for l in (m["landmarks"] if isinstance(m, dict) else m):
            init[str(l["id"])] = l
    snap = os.path.join(run_dir, "perception", "memory_snapshot.json")
    final = json.load(open(snap)) if os.path.exists(snap) else []
    out, seen = [], set()
    for l in final:
        i = str(l["id"])
        seen.add(i)
        out.append(dict(id=i, label=_label(l), box=_box(l), state=l.get("state", "CONFIRMED"),
                        t_show=-1.0 if i in init else float(l.get("first_seen", 0.0))))
    for i, l in init.items():
        if i not in seen:
            out.append(dict(id=i, label=_label(l), box=_box(l), state=l.get("state", "CONFIRMED"), t_show=-1.0))
    return out, False


class Annotator:
    def __init__(self, run_dir, tasks_file, memory_init=None):
        self.dir = run_dir
        self.tasks = json.load(open(tasks_file))
        self.task_by_id = {str(t["id"]): t for t in self.tasks["tasks"]}
        self.gt_by_id = {str(l["id"]): l for l in self.tasks["memory_gt"]}
        self.mem, self.is_gt = load_memory(run_dir, self.tasks, memory_init)
        ev = os.path.join(run_dir, "semnav_eval_strict.json")
        self.ev = {str(r["id"]): r for r in json.load(open(ev))} if os.path.exists(ev) else {}
        self.n = len(self.tasks["tasks"])
        self.f = ImageFont.truetype(FONT, 26)
        self.fb = ImageFont.truetype(FONT_B, 28)
        self.fs = ImageFont.truetype(FONT, 19)

    # ---------------------------------------------------------------- map overlay
    def _boxes(self, img, P, run, t, k, labels):
        task = self.task_by_id.get(str(run["id"]), {})
        cls, anchor = task.get("cls"), task.get("anchor")
        chosen = str(run.get("chosen")) if run.get("chosen") is not None and t >= run["t_start"] else None
        targets = [str(x) for x in task.get("targets", [])]

        def poly(b, col, th):
            pts = np.array([P(b[0], b[1]), P(b[2], b[1]), P(b[2], b[3]), P(b[0], b[3])], np.int32)
            cv2.polylines(img, [pts], True, col, th, cv2.LINE_AA)
            return pts

        hi = []
        for m in self.mem:
            if m["t_show"] > t or m["id"] == chosen:
                continue
            rel = m["label"] in (cls, anchor)
            if m["state"] != "CONFIRMED" and not rel:
                continue
            col = (0, 140, 255) if rel else (150, 150, 150)
            pts = poly(m["box"], col, (2 if rel else 1) * k)
            if rel:
                hi.append((pts, m["label"], col))
        for g in targets:  # correct targets (dataset labels), for the viewer
            if g in self.gt_by_id:
                pts = poly(_box(self.gt_by_id[g]), (0, 170, 0), max(1, k))
        if chosen is not None:
            lm = next((m for m in self.mem if m["id"] == chosen), None)
            if lm is not None:
                pts = poly(lm["box"], (0, 0, 230), 2 * k + 1)
                hi.append((pts, lm["label"] + " (chosen)", (0, 0, 230)))
        if labels:
            for pts, lab, col in hi:
                x, y = pts[:, 0].min(), pts[:, 1].min() - 3
                cv2.putText(img, lab, (int(x), int(max(y, 80))), cv2.FONT_HERSHEY_SIMPLEX, 0.35, col, 1, cv2.LINE_AA)
        rep = run.get("report")
        if rep and t >= run["t_end"] and rep.get("pose"):
            x, y, yaw = rep["pose"]
            a = yaw + math.radians(rep["bearing_deg"])
            cv2.arrowedLine(img, P(x, y), P(x + rep["dist_m"] * math.cos(a), y + rep["dist_m"] * math.sin(a)),
                            (0, 200, 255), 2 * k, cv2.LINE_AA, tipLength=0.2)

    def panel(self, mv, run, t, costlog):
        out = E.nav_panel(mv, run, t, costlog)
        H, W = out.shape[:2]
        out[:56] = 255  # drop the PointNav header (the banner replaces it)
        out[4:30] = self.legend(W)
        S, oy = min(600 / mv.W, (H - 70) / mv.H), 70

        def P(x, y):
            c, r = mv.px(x, y)
            return int((c + 0.5) * S), int((r + 0.5) * S) + oy

        tmp = out.copy()
        self._boxes(tmp, P, run, t, 1, True)
        out[oy:, :600] = tmp[oy:, :600]
        tr = [p for p in run["traj"] if p[0] <= t]
        if tr:
            pose = tr[-1][1:]
            half, IW = 1.6, 340
            ix0, iy0 = W - IW - 10, 70
            Z = IW / (2 * half / mv.s)
            cx, cy = mv.px(pose[0], pose[1])
            c0, r0 = int(cx - half / mv.s), int(cy - half / mv.s)

            def Q(x, y):
                c, r = mv.px(x, y)
                return int((c + 0.5 - c0) * Z) + ix0, int((r + 0.5 - r0) * Z) + iy0

            tmp = out.copy()
            self._boxes(tmp, Q, run, t, 2, False)
            out[iy0 + 1:iy0 + IW - 1, ix0 + 1:ix0 + IW - 1] = tmp[iy0 + 1:iy0 + IW - 1, ix0 + 1:ix0 + IW - 1]
        return out

    def legend(self, width):
        if getattr(self, "_leg", None) is None:
            img = Image.new("RGB", (width, 26), (255, 255, 255))
            d = ImageDraw.Draw(img)
            lx = 8
            for col, txt in (((230, 0, 0), "选中的物体"), ((0, 170, 0), "正确目标(标注)"), ((255, 140, 0), "同类记忆物体"),
                             ((150, 150, 150), "其他记忆"), ((255, 200, 0), "报告方向/距离")):
                d.rectangle((lx, 6, lx + 14, 20), fill=col)
                d.text((lx + 19, 0), txt, font=self.fs, fill=(60, 60, 60))
                lx += 30 + int(d.textlength(txt, font=self.fs))
            self._leg = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)
        return self._leg

    # ---------------------------------------------------------------- banner
    def banner(self, width, run, t, final):
        img = Image.new("RGB", (width, BANNER), (250, 250, 250))
        d = ImageDraw.Draw(img)
        task = self.task_by_id.get(str(run["id"]), {})
        cls, anchor = task.get("cls", "?"), task.get("anchor")
        kind = "关系" if task.get("kind") == "relation" else "物体"
        target = CLS_ZH.get(cls, cls) + (f"（在{CLS_ZH.get(anchor, anchor)}旁边）" if anchor else "")
        d.text((16, 8), f"任务 {int(run['id']) + 1}/{self.n}", font=self.fb, fill=(20, 20, 20))
        d.text((170, 8), f"[{kind}]  “{run.get('instruction', '')}”", font=self.fb, fill=(20, 20, 20))
        d.text((900, 10), f"要找：{target}", font=self.f, fill=(60, 60, 60))
        el = min(t, run["t_end"]) - run["t_start"]
        state = "navigating"
        for s in run["states"]:
            if s["t"] <= t:
                state = s["s"].split(" ")[0]
        d.text((1300, 10), f"t = {max(el, 0):5.1f} s", font=self.f, fill=(60, 60, 60))
        mem = "记忆：数据集标注（上限）" if self.is_gt else "记忆：狗自己建的"
        d.text((width - 420, 10), mem, font=self.f, fill=(60, 60, 60))
        y2 = 52
        if not final:
            cand = f"  → 候选 #{run['chosen']}" if run.get("chosen") is not None and state == "navigating" else ""
            d.text((16, y2), f"状态：{STATE_ZH.get(state, state)}{cand}", font=self.f, fill=(40, 40, 40))
        else:
            rep, ev = run.get("report"), self.ev.get(str(run["id"]), {})
            if run["result"] == "not_found" or not rep:
                txt = "报告：没找到目标"
            else:
                b = rep["bearing_deg"]
                side = "左" if b > 0 else "右"
                txt = f"报告：目标在{side}方 {abs(b):.0f}°、{rep['dist_m']:.2f} m 处"
            d.text((16, y2), txt, font=self.fb, fill=(20, 20, 20))
            r = ev.get("report") or {}
            err = f"（方向误差 {r['bear_err']:.0f}°，距离误差 {r['dist_err'] * 100:.0f} cm）" if r else ""
            if ev.get("success"):
                d.text((700, y2), f"判定：成功 {err}", font=self.fb, fill=(0, 140, 0))
            elif ev:
                why = WHY.get(ev.get("why"), ev.get("why"))
                if ev.get("why") == "wrong_target":
                    err = ""
                d.text((700, y2), f"判定：失败 — {why} {err}", font=self.fb, fill=(200, 0, 30))
        return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)


def make_video(run_dir, igs, tasks_file, out_path, memory_init=None, speed=2):
    A = Annotator(run_dir, tasks_file, memory_init)
    mv = E.MapView(f"data/InteriorGS/{igs}")
    costlog = E.CostLog(os.path.join(run_dir, "costmaps.jsonl"))
    runs = sorted(json.load(open(os.path.join(run_dir, "runs.json"))), key=lambda r: r["t_start"])
    for r in runs:
        r.setdefault("result", "claimed")
        r.setdefault("chosen", None)
    cap = cv2.VideoCapture(os.path.join(run_dir, "sim_view.mp4"))
    wr, i, k, held, last_f = None, -1, 0, set(), None
    hold_n = int(round(HOLD_S / E.CAM_DT))
    while True:
        ok, f = cap.read()
        if not ok:
            break
        i += 1
        if i % speed:
            continue
        t = (i + 1) * E.CAM_DT
        while k + 1 < len(runs) and t >= runs[k + 1]["t_start"] - 3.0:
            if k not in held:  # the task ended between two kept frames: hold on its last state first
                held.add(k)
                wr = _hold(wr, out_path, A, mv, costlog, runs[k], runs[k]["t_end"], last_f, hold_n)
            k += 1
        if t < runs[0]["t_start"] - 3.0 or t > runs[-1]["t_end"] + 3.0:
            last_f = f
            continue
        run = runs[k]
        if t >= run["t_end"] and k not in held:
            held.add(k)
            wr = _hold(wr, out_path, A, mv, costlog, run, t, f, hold_n)
        wr = _write(wr, out_path, _frame(A, mv, costlog, run, t, f, t >= run["t_end"]))
        last_f = f
    if k not in held and wr is not None:
        wr = _hold(wr, out_path, A, mv, costlog, runs[k], runs[k]["t_end"], last_f, hold_n)
    if wr is not None:
        wr.close()
    return wr is not None


def _frame(A, mv, costlog, run, t, f, final):
    rgb = f[:, :640].copy()
    E.draw_jambs_rgb(rgb, run, t)
    body = np.concatenate([f[:, 1280:1920], rgb, A.panel(mv, run, t, costlog)], axis=1)
    return np.concatenate([A.banner(body.shape[1], run, t, final), body], axis=0)


def _hold(wr, out_path, A, mv, costlog, run, t, f, n):
    fr = _frame(A, mv, costlog, run, max(t, run["t_end"]), f, True)
    for _ in range(n):
        wr = _write(wr, out_path, fr)
    return wr


def _write(wr, out_path, frame):
    if wr is None:
        wr = E._writer(out_path)
    wr.append_data(frame[:, :, ::-1])
    return wr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--tasks", default="")
    ap.add_argument("--memory_init", default="")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    name = os.path.basename(a.run_dir.rstrip("/"))
    scene, cfg = name.split("_", 1)
    igs = next(d for d in os.listdir("data/InteriorGS") if d.endswith("_" + scene))
    set2 = cfg.endswith("_set2")
    tasks = a.tasks or f"config/semnav_{scene}{'_set2' if set2 else ''}.json"
    mi = a.memory_init
    if not mi and re.match(r"rep_own", cfg):
        mi = f"outputs/seg_bench/{scene}_gdb_sam_split_clip_memory.json"
    out = a.out or os.path.join(a.run_dir, "clips", "all_tasks_2x_annotated.mp4")
    ok = make_video(a.run_dir, igs, tasks, out, mi or None)
    print(out if ok else "no video")


if __name__ == "__main__":
    main()
