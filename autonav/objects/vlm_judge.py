#!/usr/bin/env python3
"""Batch VLM judge: runs Recon3D's Qwen3-VL runner READ-ONLY (imports recon3d_vision.qwen.QwenRunner from
~/Recon3D/server/vision, changes nothing there). Must run with Recon3D's vision-sidecar interpreter.

Input jsonl lines {id, image, prompt}; output jsonl lines {id, answer, seconds}. Requests already answered in the
output file are skipped.

    ~/Recon3D/server/vision/.venv/bin/python autonav/objects/vlm_judge.py --req req.jsonl --out ans.jsonl
"""
import argparse
import json
import os
import sys
import time

R3D = os.path.expanduser("~/Recon3D/server")
sys.path[:0] = [os.path.join(R3D, "vision"), R3D]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--req", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
    a = ap.parse_args()
    reqs = [json.loads(l) for l in open(a.req)]
    done = set()
    if os.path.exists(a.out):
        done = {json.loads(l)["id"] for l in open(a.out)}
    todo = [r for r in reqs if r["id"] not in done]
    if not todo:
        print("nothing to do")
        return
    from recon3d_vision.qwen import QwenRunner

    t0 = time.time()
    q = QwenRunner(a.model, "cuda", four_bit=False)
    print(f"model loaded in {time.time() - t0:.0f} s", flush=True)
    with open(a.out, "a") as f:
        for r in todo:
            t = time.time()
            ans = q.ask([r["image"]], r["prompt"])
            f.write(json.dumps(dict(id=r["id"], answer=ans, seconds=round(time.time() - t, 2)), ensure_ascii=False) + "\n")
            f.flush()
            print(r["id"], ans, flush=True)
    q.close()


if __name__ == "__main__":
    main()
