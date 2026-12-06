"""对比基线/E3v2：自采 val 逐类 AP + idle 帧误触发率。"""
import glob
from pathlib import Path

from ultralytics import YOLO

BASE = "/home/harry/lab/final/runs/yolo11n_640/weights/best.pt"
V2 = "/home/harry/lab/final/runs/e3_finetune_v2/weights/best.pt"
SELF_VAL = "/home/harry/lab/final/data/self_val.yaml"
NAMES = ["palm", "fist", "like", "dislike", "ok", "stop", "no_gesture"]
IDLE_VAL = "/home/harry/lab/final/data/selfcollected/images/val/idle_*.jpg"


def main() -> None:
    idle = sorted(glob.glob(IDLE_VAL))
    for tag, w in [("BASE", BASE), ("E3v2", V2)]:
        m = YOLO(w)
        r = m.val(data=SELF_VAL, device=0, verbose=False, plots=False)
        print(tag, "self-val AP50-95 per class:",
              dict(zip(NAMES, r.box.maps.round(3).tolist())), flush=True)
        fp = 0
        for p in idle:
            res = m.predict(p, conf=0.5, verbose=False, device=0)[0]
            if res.boxes is not None and any(int(c) < 6 for c in res.boxes.cls):
                fp += 1
        print(tag, f"idle val frames={len(idle)} gesture-misfire frames={fp} "
              f"rate={fp/len(idle):.3f}", flush=True)


if __name__ == "__main__":
    main()