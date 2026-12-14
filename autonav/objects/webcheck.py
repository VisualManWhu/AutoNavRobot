#!/usr/bin/env python3
"""Human review pages for the simulation segmentation, in the same form as the iPhone check pages
(iphone_captures/results/web: objects.html + photos.html + viewer.js, copied read-only; nothing changed there).

Per scene (0016h / 0013h hand-held by default) -> outputs/objects/web/<scene>/:
  scenes/scene.splat        InteriorGS 3DGS (3dgs_compressed.ply, PlayCanvas compressed format) decoded and moved
                            into the viewer frame: annotation -> world (x, y) -> (-x, -y) (SAGE-3D / InteriorGS
                            convention), world (z up) -> viewer (+Y up): (x, y, z) -> (x, z, -y).
  objects/<method>/         objects.json (viewer frame; iPhone fields + layer L1 / L2 / structure, hidden "gt"
                            match shown only with the page's switch), objects.bin (u16 object id per gaussian:
                            nearest fused surface point within 4 cm -> its object), palette.json, cards.json +
                            cards/ (3 keyframes per object, outline of its points), for method o3 (default) and s2.
                            Structure (floor / ceiling / wall / door-window from L0) is listed as structure records.
  photos/<method>/          ~120 keyframes, plain and with every object / structure overlaid, photos.json.
  objects.html, photos.html, annot.js (localStorage per scene + method, exported annotations.json:
  {scene: "scene_<id>", method, objects: {id: {verdict, correct, t}}, misses: [...]}), boxes.js, viewer.js.

    .venv/bin/python -m autonav.objects.webcheck --scenes 0016h 0013h
"""
from __future__ import annotations

import argparse
import json
import os
import shutil

import cv2
import numpy as np
from scipy.spatial import cKDTree

from autonav.objects.eval_obj import load_gt
from autonav.objects.scene import OUT, Scene
from autonav.objects.viz import best_frames
from autonav.objects.eval_obj import pred_layer
from autonav.semantic.eval3d import iou3d, to_class

IPHONE_WEB = "/home/admine/AutoNavRobot/iphone_captures/results/web"
SH_C0 = 0.28209479177387814
STRUCT = {1: ("floor", "地面"), 2: ("ceiling", "天花板"), 3: ("wall", "墙"), 4: ("door/window", "门窗")}


# ---------------- 3DGS
def read_compressed_ply(path):
    with open(path, "rb") as f:
        hdr = b""
        while not hdr.endswith(b"end_header\n"):
            hdr += f.readline()
        body = f.read()
    lines = hdr.decode().splitlines()
    elems, cur = [], None
    for l in lines:
        t = l.split()
        if t[:1] == ["element"]:
            cur = [t[1], int(t[2]), []]
            elems.append(cur)
        elif t[:1] == ["property"]:
            cur[2].append((t[2], t[1]))
    tmap = {"float": "<f4", "uint": "<u4", "uchar": "u1"}
    off, out = 0, {}
    for name, n, props in elems:
        dt = np.dtype([(p, tmap[t]) for p, t in props])
        out[name] = np.frombuffer(body, dt, count=n, offset=off)
        off += n * dt.itemsize
    return out


def unpack111011(v):
    return np.stack([((v >> 21) & 2047) / 2047.0, ((v >> 11) & 1023) / 1023.0, (v & 2047) / 2047.0], 1)


def decode(path):
    d = read_compressed_ply(path)
    ch, vx = d["chunk"], d["vertex"]
    ci = np.arange(len(vx)) // 256
    c = ch[ci]
    p = unpack111011(vx["packed_position"].astype(np.uint64))
    pos = np.stack([c["min_x"], c["min_y"], c["min_z"]], 1) + p * np.stack([c["max_x"] - c["min_x"], c["max_y"] - c["min_y"], c["max_z"] - c["min_z"]], 1)
    s = unpack111011(vx["packed_scale"].astype(np.uint64))
    smin = np.stack([c["min_scale_x"], c["min_scale_y"], c["min_scale_z"]], 1)
    smax = np.stack([c["max_scale_x"], c["max_scale_y"], c["max_scale_z"]], 1)
    scale = np.exp(smin + s * (smax - smin))
    col = vx["packed_color"].astype(np.uint64)
    rgba = np.stack([((col >> 24) & 255), ((col >> 16) & 255), ((col >> 8) & 255), (col & 255)], 1) / 255.0
    cmin = np.stack([c["min_r"], c["min_g"], c["min_b"]], 1)
    cmax = np.stack([c["max_r"], c["max_g"], c["max_b"]], 1)
    rgb = cmin + rgba[:, :3] * (cmax - cmin)  # already 0.5 + SH_C0 * f_dc
    alpha = rgba[:, 3]
    r = vx["packed_rotation"].astype(np.uint64)
    norm = 1.0 / (np.sqrt(2) * 0.5)
    a = (((r >> 20) & 1023) / 1023.0 - 0.5) * norm
    b = (((r >> 10) & 1023) / 1023.0 - 0.5) * norm
    cc = ((r & 1023) / 1023.0 - 0.5) * norm
    m = np.sqrt(np.clip(1 - a * a - b * b - cc * cc, 0, 1))
    big = (r >> 30).astype(int)
    q = np.zeros((len(vx), 4))
    for k, order in enumerate([(m, a, b, cc), (a, m, b, cc), (a, b, m, cc), (a, b, cc, m)]):
        sel = big == k
        q[sel] = np.stack([o[sel] for o in order], 1)
    return pos, scale, rgb, alpha, q  # q = (w, x, y, z)


def qmul(a, b):
    w1, x1, y1, z1 = a.T
    w2, x2, y2, z2 = b.T
    return np.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], 1)


def to_viewer(P):
    """world (z up) -> viewer (+Y up)"""
    P = np.asarray(P, float)
    return np.stack([P[..., 0], P[..., 2], -P[..., 1]], -1)


def write_splat(path, pos_v, scale, rgb, alpha, q_v):
    dt = np.dtype([("pos", "<f4", 3), ("scale", "<f4", 3), ("rgba", "u1", 4), ("rot", "u1", 4)])
    a = np.zeros(len(pos_v), dt)
    a["pos"], a["scale"] = pos_v, scale
    a["rgba"][:, :3] = np.clip(rgb * 255, 0, 255)
    a["rgba"][:, 3] = np.clip(alpha * 255, 0, 255)
    qn = q_v / np.linalg.norm(q_v, axis=1, keepdims=True)
    a["rot"] = np.clip(qn * 128 + 128, 0, 255)
    order = np.argsort(-(np.prod(scale, 1) * alpha))  # big / opaque first, like the antimatter15 exporter
    a[order].tofile(path)


def wall_segments(sc, lab, min_pts=1500):
    """wall points split into segments: one orientation (normal azimuth in 4 sectors, i.e. the two faces of a
    Manhattan wall pair apart) and spatially connected (5 cm); small pieces join their nearest segment"""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    N = np.load(os.path.join(sc.c["out"], "l0", "structure.npz"))["normals"]
    w = np.where(lab == 3)[0]
    if len(w) == 0:
        return []
    az = (np.degrees(np.arctan2(N[w, 1], N[w, 0])) + 45) % 180 // 90  # 2 orientation classes (x-ish / y-ish)
    segs = []
    for a in (0, 1):
        idx = w[az == a]
        if len(idx) == 0:
            continue
        pr = cKDTree(sc.points[idx]).query_pairs(0.05, output_type="ndarray")
        g = coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])), shape=(len(idx), len(idx)))
        n, l = connected_components(g, directed=False)
        segs += [idx[l == k] for k in range(n)]
    big = [x for x in segs if len(x) >= min_pts]
    small = np.concatenate([x for x in segs if len(x) < min_pts] or [np.zeros(0, np.int64)])
    if big and len(small):
        cent = np.concatenate(big)
        lab_b = np.concatenate([np.full(len(x), k) for k, x in enumerate(big)])
        _, j = cKDTree(sc.points[cent]).query(sc.points[small])
        for k in range(len(big)):
            big[k] = np.concatenate([big[k], small[lab_b[j] == k]])
    big.sort(key=lambda x: -len(x))
    return big


# ---------------- pages data
def colour(k):
    hsv = np.uint8([[[int(k * 37) % 180, 220, 255]]])
    b, g, r = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
    return (int(r), int(g), int(b))


def build(scene, methods, n_photos=120, web_dir="web", label=None):
    sc = Scene(scene)
    label = label or scene
    out = os.path.join(OUT, web_dir, label)
    os.makedirs(os.path.join(out, "scenes"), exist_ok=True)
    # 3DGS -> viewer frame
    if scene.startswith("i"):  # iPhone: the scene's own trained .splat (ARKit frame = viewer frame), copied as is
        from autonav.objects.iphone import ark_to_world, meta, world_to_ark
        im = meta(scene)
        src = os.path.join(im["job"], "scene.splat")
        shutil.copy(src, os.path.join(out, "scenes", "scene.splat"))
        dt = np.dtype([("pos", "<f4", 3), ("scale", "<f4", 3), ("rgba", "u1", 4), ("rot", "u1", 4)])
        pos = np.fromfile(src, dt)["pos"].astype(np.float64)
        pos_w = ark_to_world(pos, im)
        tv = lambda P: world_to_ark(P, im)  # noqa: E731
    else:
        ply = os.path.join(os.path.dirname(sc.c["labels"]), "3dgs_compressed.ply")
        pos, scale, rgb, alpha, q = decode(ply)
        pos_w = pos * np.array([-1, -1, 1])
        qz = np.array([[0.0, 0.0, 0.0, 1.0]])  # 180 deg about z
        qx = np.array([[np.cos(-np.pi / 4), np.sin(-np.pi / 4), 0.0, 0.0]])  # -90 deg about x
        q_v = qmul(np.repeat(qx, len(q), 0), qmul(np.repeat(qz, len(q), 0), q))
        write_splat(os.path.join(out, "scenes", "scene.splat"), to_viewer(pos_w), scale, rgb, alpha, q_v)
        tv = to_viewer
    d, _ = cKDTree(sc.points).query(pos_w, k=1, distance_upper_bound=0.5)
    print(f"[{scene}] {len(pos)} gaussians; median distance to the fused surface {np.median(d[np.isfinite(d)]):.3f} m "
          f"({np.mean(d < 0.04):.0%} within 4 cm)")
    tree = cKDTree(sc.points)
    gd, gi = tree.query(pos_w, k=1, distance_upper_bound=0.04)
    near = np.isfinite(gd)
    lab = np.load(os.path.join(sc.c["out"], "l0", "structure.npz"))["label"]
    gts = [g for g in load_gt(sc.c["labels"]) if g["layer"] in ("L1", "L2")] if sc.c["labels"] else []
    cam = sc.T[:, :3, 3]
    look = sc.T[0, :3, 2]
    home = np.asarray(tv(cam.mean(0))).round(3).tolist()
    lookv = (np.asarray(tv(cam[0] + look)) - np.asarray(tv(cam[0]))).round(3).tolist()
    for m in methods:
        J = json.load(open(os.path.join(sc.c["out"], m, "objects.json")))["objects"]
        zp = os.path.join(sc.c["out"], m, "objects_points.npz")
        Z = np.load(zp) if os.path.exists(zp) else None
        owner = np.zeros(len(sc.points), np.int32)
        recs = []
        for o in sorted(J, key=lambda o: -int(o.get("n_pts", 0) or 0)):
            ids = Z[str(o["id"])] if Z is not None and str(o["id"]) in Z.files else \
                np.where(np.all((sc.points >= o["lo"]) & (sc.points <= o["hi"]), 1))[0]
            ids = ids[lab[ids] == 0] if len(ids) else ids
            if len(ids) == 0:
                continue
            oid = len(recs) + 1
            owner[ids] = oid
            recs.append((oid, o, ids))
        n_obj = len(recs)
        # structure records: floor, ceiling, door / window, and the walls one record per segment (connected wall
        # points of one orientation); ids n+1 floor, n+2 ceiling, n+3 first wall segment, n+4 door / window, then
        # the other wall segments (keeps the ids of the earlier 4-record version)
        segs = wall_segments(sc, lab)
        srec = {1: (np.where(lab == 1)[0], "floor", "地面"), 2: (np.where(lab == 2)[0], "ceiling", "天花板"),
                4: (np.where(lab == 4)[0], "door/window", "门窗")}
        sid = {1: n_obj + 1, 2: n_obj + 2, 4: n_obj + 4}
        for k in (1, 2):
            ids, nm, zh = srec[k]
            recs.append((sid[k], dict(label=nm, label_zh=zh, layer="structure"), ids))
        for j, ids in enumerate(segs):
            oid = n_obj + 3 if j == 0 else n_obj + 4 + j
            recs.append((oid, dict(label="wall", label_zh=f"墙段 {j + 1}", layer="structure"), ids))
        ids, nm, zh = srec[4]
        recs.append((sid[4], dict(label=nm, label_zh=zh, layer="structure"), ids))
        for oid, o, ids in recs[n_obj:]:
            owner[ids] = oid
        objbin = np.zeros(len(pos), np.uint16)
        objbin[near] = owner[gi[near]]
        od = os.path.join(out, "objects", m)
        os.makedirs(os.path.join(od, "cards"), exist_ok=True)
        objbin.tofile(os.path.join(od, "objects.bin"))
        pal, objs, cards = {}, [], {}
        for oid, o, ids in recs:
            st = o.get("layer") == "structure"
            X = sc.points[ids]
            lo_w, hi_w = (np.percentile(X, 2, 0), np.percentile(X, 98, 0)) if len(X) else (np.zeros(3), np.zeros(3))
            C = tv(np.array([[x, y, z] for x in (lo_w[0], hi_w[0]) for y in (lo_w[1], hi_w[1]) for z in (lo_w[2], hi_w[2])]))
            olab = o.get("label") or "(未命名)"  # (not `label`: that is the page / scene name)
            zh = o.get("label_zh") or sc.vocab.get(olab, {}).get("zh", "")
            best = max(((iou3d(lo_w, hi_w, g["lo"], g["hi"]), g) for g in gts), key=lambda t: t[0], default=(0, None))
            layer = o.get("layer") if o.get("layer") in ("L1", "L2", "structure") else (pred_layer(to_class(o.get("label"))) or "-")
            rec = dict(id=oid, label=olab, label_zh=zh, level="structure" if st else layer, layer=layer,
                       src_id=o.get("id"), views=int(o.get("n_frames", 0) or 0), center=np.asarray(tv((lo_w + hi_w) / 2)).round(3).tolist(),
                       bbox=dict(min=C.min(0).round(3).tolist(), max=C.max(0).round(3).tolist()),
                       size=(hi_w - lo_w).round(3).tolist(), gaussian_count=int((objbin == oid).sum()),
                       support=o.get("support", "none") or "none",
                       gt=(dict(label=best[1]["label"], iou=round(best[0], 2)) if best[1] is not None and best[0] > 0 else None))
            objs.append(rec)
            key = ("结构:" + olab) if st else olab
            pal.setdefault(key, "#%02x%02x%02x" % colour(len(pal) + 1))
            sel = np.zeros(len(sc.points), bool)
            sel[ids] = True
            files = []
            sub = ids if len(ids) <= 20000 else ids[np.linspace(0, len(ids) - 1, 20000).astype(int)]
            for n, f in enumerate(best_frames(sc, sub, 3 if not st else 2, min_gap=15)):
                img = sc.rgb_image(f).copy()
                px = np.asarray(sc.pix[f])
                mk = np.where(px >= 0, sel[np.maximum(px, 0)], False).astype(np.uint8)
                if mk.sum() < 5:
                    continue
                mk = cv2.resize(mk, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
                mk = cv2.morphologyEx(mk, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
                cs, _ = cv2.findContours(mk, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                bgr = np.ascontiguousarray(img[:, :, ::-1])
                if st:  # structure: semi-transparent tint of its pixels
                    tint = bgr.copy()
                    tint[mk > 0] = (0, 200, 255)
                    bgr = cv2.addWeighted(tint, 0.45, bgr, 0.55, 0)
                cv2.drawContours(bgr, cs, -1, (0, 0, 0), 5)
                cv2.drawContours(bgr, cs, -1, (0, 255, 255), 2)
                name = f"{oid}_{n}.jpg"
                cv2.imwrite(os.path.join(od, "cards", name), bgr, [cv2.IMWRITE_JPEG_QUALITY, 82])
                files.append(dict(file=f"objects/{m}/cards/{name}", frame=int(f), visible_points=int(mk.sum())))
            cards[str(oid)] = files
        json.dump(dict(scene=f"scene_{label}", method=m, objects=objs), open(os.path.join(od, "objects.json"), "w"))
        json.dump(pal, open(os.path.join(od, "palette.json"), "w"))
        json.dump(cards, open(os.path.join(od, "cards.json"), "w"))
        # photos
        pd = os.path.join(out, "photos", m)
        os.makedirs(pd, exist_ok=True)
        sel_f = np.linspace(0, len(sc.names) - 1, n_photos).round().astype(int)
        meta = []
        recd = {oid: o for oid, o, _ in recs}
        SB = {"floor": (140, 110, 80), "ceiling": (200, 200, 215), "wall": (120, 150, 190), "door/window": (90, 210, 230)}
        for n, f in enumerate(sel_f):
            img = np.ascontiguousarray(sc.rgb_image(f)[:, :, ::-1])
            cv2.imwrite(os.path.join(pd, f"{n}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 82])
            px = np.asarray(sc.pix[f])
            ow = np.where(px >= 0, owner[np.maximum(px, 0)], 0)
            ow = cv2.resize(ow.astype(np.int32), (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
            fill, ov, labels = img.copy(), img.copy(), []
            for oid in np.unique(ow[ow > 0]):
                mk = (ow == oid).astype(np.uint8)
                if mk.sum() < 60:
                    continue
                if oid > n_obj:
                    fill[mk > 0] = SB[recd[oid]["label"]]
                    continue
                r, g, b = colour(oid)
                fill[mk > 0] = (b, g, r)
                cs, _ = cv2.findContours(mk, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(ov, cs, -1, (b, g, r), 2)
                ys, xs = np.nonzero(mk)
                labels.append((int(xs.mean()), int(ys.mean()), f"#{oid} {recd[oid].get('label') or '(未命名)'}"))
            ov = cv2.addWeighted(fill, 0.35, ov, 0.65, 0)
            for x, y, t in labels:
                cv2.putText(ov, t, (x - 30, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(ov, t, (x - 30, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.imwrite(os.path.join(pd, f"{n}_ov.jpg"), ov, [cv2.IMWRITE_JPEG_QUALITY, 82])
            meta.append(dict(n=n, frame=int(f), plain=f"photos/{m}/{n}.jpg", overlay=f"photos/{m}/{n}_ov.jpg",
                             objects=[t for _, _, t in labels]))
        json.dump(dict(width=640, height=480, photos=meta), open(os.path.join(pd, "photos.json"), "w"))
        print(f"[{scene}/{m}] {n_obj} objects + {len(recs) - n_obj} structure records, {sum(len(v) for v in cards.values())} card images, "
              f"{len(meta)} photos; {np.mean(objbin > 0):.0%} of gaussians carry an id")
    for fn in ("viewer.js", "boxes.js", "THIRD_PARTY_LICENSES.txt"):
        shutil.copy(os.path.join(IPHONE_WEB, fn), os.path.join(out, fn))
    tpl = os.path.join(os.path.dirname(__file__), "web")
    for fn in ("objects.html", "photos.html", "annot.js"):
        t = open(os.path.join(tpl, fn)).read()
        if web_dir != "web":  # iPhone pages: default method O3d, switch O3d / O3n
            t = t.replace('get("method") || "o3"', 'get("method") || "o3d"')
            t = t.replace('<a id="m-o3" href="#">O3（默认）</a> · <a id="m-s2" href="#">S2（对照）</a> · <a id="m-o3d" href="#">O3d（植物修复后）</a>',
                          '<a id="m-o3d" href="#">O3d（默认）</a> · <a id="m-o3n" href="#">O3n（VLM 补名）</a> · <a id="m-o3f" href="#">O3f（碎片合并）</a><a id="m-o3" hidden></a><a id="m-s2" hidden></a>')
            t = t.replace('document.getElementById("m-o3d").href = relink("o3d");',
                          'document.getElementById("m-o3d").href = relink("o3d");\n      document.getElementById("m-o3n").href = relink("o3n");\n      document.getElementById("m-o3f").href = relink("o3f");')
            t = t.replace('{ s2: "S2", o3d: "O3d" }[METHOD] || "O3"', '{ s2: "S2", o3d: "O3d", o3n: "O3n", o3f: "O3f" }[METHOD] || "O3"')
            t = t.replace('"方法 " + (METHOD === "s2" ? "S2" : "O3")', '"方法 " + METHOD.toUpperCase()')
        if web_dir != "web" and fn == "annot.js":  # iPhone pages: scene field scene_<id>_<method> (apart from v4.4's)
            t = t.replace('var SCENE = "scene___SCENE__";', 'var SCENE = "scene___SCENE___" + METHOD;')
        t = t.replace("__SCENE__", label).replace("__HOME__", ",".join(map(str, home))).replace("__LOOK__", ",".join(map(str, lookv)))
        open(os.path.join(out, fn), "w").write(t)
    return home, lookv


def main_iphone(keys, methods):
    links = []
    for k in keys:
        lab = k[1:]
        ms = [m for m in methods if os.path.exists(os.path.join(OUT, k, m, "objects.json"))]
        home, look = build(k, ms, web_dir="web_iphone", label=lab)
        links.append(f'<li>{lab}: <a href="{lab}/objects.html?scene=scenes/scene.splat&home={",".join(map(str, home))}&look={",".join(map(str, look))}">3D 物体页</a> · '
                     f'<a href="{lab}/photos.html">照片页</a>（O3n：链接后加 &amp;method=o3n / ?method=o3n）</li>')
    open(os.path.join(OUT, "web_iphone", "index.html"), "w").write(
        '<!doctype html><meta charset="utf-8"><title>iPhone 场景 · 新方法判读</title><body style="font:15px system-ui;margin:24px">'
        "<h2>iPhone 场景 · 新方法（O3d / O3n）人工判读</h2><ul>" + "".join(links) + "</ul>"
        "<p>默认 O3d；标注按场景+方法分别保存在浏览器里（scene 字段 scene_&lt;场景&gt;_&lt;方法&gt;，与 v4.4 的标注分开），用“导出标注 JSON”保存。</p></body>")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", nargs="+", default=["0016h", "0013h"])
    ap.add_argument("--methods", nargs="+", default=["o3", "s2", "o3d"])
    ap.add_argument("--iphone", nargs="*", help="iPhone scene keys (i2103 i1811 ib95) -> outputs/objects/web_iphone")
    a = ap.parse_args()
    if a.iphone is not None:
        main_iphone(a.iphone or ["i2103", "i1811", "ib95"], ["o3d", "o3n", "o3f"])
        return
    links = []
    for s in a.scenes:
        home, look = build(s, a.methods)
        links.append(f'<li>{s}: <a href="{s}/objects.html?scene=scenes/scene.splat&home={",".join(map(str, home))}&look={",".join(map(str, look))}">3D 物体页</a> · '
                     f'<a href="{s}/photos.html">照片页</a> (S2 对照：链接后加 &amp;method=s2 / ?method=s2)</li>')
    open(os.path.join(OUT, "web", "index.html"), "w").write(
        '<!doctype html><meta charset="utf-8"><title>仿真分割人工判读</title><body style="font:15px system-ui;margin:24px">'
        "<h2>仿真分割人工判读（手持 1.4 m 视角）</h2><ul>" + "".join(links) + "</ul>"
        "<p>默认方法 O3；每个场景、每个方法的标注各自存在浏览器里，用页面上的“导出标注 JSON”保存。</p></body>")


if __name__ == "__main__":
    main()
