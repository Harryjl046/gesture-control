"""在 PChbx 上用基线 best.pt 对自采帧做教师预测，输出 teacher_preds.csv。"""
import csv
import glob
from pathlib import Path

from ultralytics import YOLO

FRAMES = Path("/home/harry/lab/final/data/selfcollected/frames")
OUT = Path("/home/harry/lab/final/data/selfcollected/teacher_preds.csv")
WEIGHTS = "/home/harry/lab/final/runs/yolo11n_640/weights/best.pt"


def main() -> None:
    model = YOLO(WEIGHTS)
    paths = sorted(glob.glob(str(FRAMES / "*.jpg")))
    rows = []
    for p in paths:
        r = model.predict(p, conf=0.25, iou=0.5, verbose=False, device=0)[0]
        name = Path(r.path).name
        if r.boxes is None or len(r.boxes) == 0:
            rows.append([name, "", 0.0, 0.0, 0.0, 0.0, 0.0])
            continue
        for b in r.boxes:
            x, y, w, h = b.xywhn[0].tolist()
            rows.append([name, int(b.cls), round(float(b.conf), 4),
                         round(x, 5), round(y, 5), round(w, 5), round(h, 5)])
    with open(OUT, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "cls", "conf", "cx", "cy", "bw", "bh"])
        w.writerows(rows)
    print("frames:", len(paths), "detections:", len(rows))


if __name__ == "__main__":
    main()