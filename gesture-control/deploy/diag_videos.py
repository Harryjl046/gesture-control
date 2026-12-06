"""诊断：dump 动作视频的真实 conf/位移/间隔，供状态机调阈值。"""
from pathlib import Path

import cv2
import numpy as np

from gesture_pipeline import Detector, NAMES

VIDEOS = Path(__file__).resolve().parent.parent / "data" / "videos"


def main():
    det = Detector()
    for v in sorted(VIDEOS.glob("*.mp4")):
        action = v.stem.rsplit("_", 1)[0]
        if action == "idle":
            continue
        cap = cv2.VideoCapture(str(v))
        fps = cap.get(cv2.CAP_PROP_FPS)
        w, h = int(cap.get(3)), int(cap.get(4))
        seq, trail, i = [], [], 0
        best_mag = (0, 0)
        while True:
            ok, f = cap.read()
            if not ok:
                break
            t = i / fps
            dets = det(f)
            gest = [d for d in dets if d[0] in (1, 4, 5)]
            top = max(gest, key=lambda d: d[1]) if gest else None
            if top:
                if not seq or seq[-1][1] != top[0]:
                    seq.append((round(t, 2), top[0], round(top[1], 2)))
                if top[0] == 5:
                    trail.append((t, top[2], top[3]))
                    while trail and t - trail[0][0] > 0.6:
                        trail.pop(0)
                    if len(trail) >= 4:
                        dx = (trail[-1][1] - trail[0][1]) / w
                        dy = (trail[-1][2] - trail[0][2]) / h
                        horiz = abs(dx) >= abs(dy)
                        mag = abs(dx) if horiz else abs(dy)
                        steps = np.sign(np.diff([p[1] if horiz else p[2] for p in trail]))
                        mono = (steps == np.sign(dx if horiz else dy)).mean()
                        if mag > best_mag[0]:
                            best_mag = (round(mag, 3), round(mono, 2))
            i += 1
        cap.release()
        print(f"{v.stem:20s} maxmag={best_mag} seq=" +
              " ".join(f"{t}:{NAMES[c]}@{cf}" for t, c, cf in seq))


if __name__ == "__main__":
    main()