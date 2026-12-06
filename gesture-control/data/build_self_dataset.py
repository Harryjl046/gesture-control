"""按教师预测+动作先验生成自采 YOLO 数据集，按视频号切 train/val 防泄漏。"""
import csv
import shutil
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
FRAMES = HERE / "selfcollected" / "frames"
PREDS = HERE / "selfcollected" / "teacher_preds.csv"
OUT = HERE / "selfcollected"

STOP, FIST, OK, NOGEST = 5, 1, 4, 6
RULES = {
    "swipe": ({STOP}, 0.6),
    "click_left": ({STOP, FIST}, 0.6),
    "double_click": ({STOP, FIST}, 0.6),
    "click_right": ({STOP, OK}, 0.5),
}
IDLE_TRAIN_CLIPS = 3
ACTION_TRAIN_CLIPS = 4
# 逐帧复核的单手捏圈保持段；保留教师给出的手框坐标。
REVIEWED_OK_FRAMES = {f"click_right_04_f{i:04d}" for i in (28, 32, 36, 40, 44, 48)}


def main() -> None:
    dets = defaultdict(list)
    nodet = set()
    for row in csv.DictReader(open(PREDS)):
        if row["cls"] == "":
            nodet.add(row["frame"])
        else:
            dets[row["frame"]].append(
                (int(row["cls"]), float(row["conf"]),
                 row["cx"], row["cy"], row["bw"], row["bh"]))

    counts = defaultdict(lambda: defaultdict(int))
    for jpg in sorted(FRAMES.glob("*.jpg")):
        stem = jpg.stem                      # swipe_up_01_f0000
        action_clip, fidx = stem.rsplit("_f", 1)
        action, clip = action_clip.rsplit("_", 1)
        grp = "swipe" if action.startswith("swipe") else action
        clip = int(clip)
        if grp == "idle":
            split = "train" if clip <= IDLE_TRAIN_CLIPS else "val"
            if stem + ".jpg" in nodet:
                lines = []
                counts[grp]["negative"] += 1
            else:
                lines = [f"{NOGEST} {x} {y} {w} {h}"
                         for c, cf, x, y, w, h in dets[stem + ".jpg"] if cf >= 0.4]
                if not lines:
                    continue
                counts[grp]["no_gesture"] += 1
        else:
            allowed, thr = RULES[grp]
            split = "train" if clip <= ACTION_TRAIN_CLIPS else "val"
            lines = [f"{c} {x} {y} {w} {h}"
                     for c, cf, x, y, w, h in dets[stem + ".jpg"]
                     if c in allowed and cf >= thr]
            if split == "train" and stem in REVIEWED_OK_FRAMES:
                if len(lines) != 1:
                    raise ValueError(f"{stem} 的手框数量已变化，需要重新核对人工标注")
                lines = [f"{OK} {lines[0].split(' ', 1)[1]}"]
            if not lines:
                counts[grp]["discarded"] += 1
                continue
            for ln in lines:
                counts[grp][ln.split()[0]] += 1
        img_dir = OUT / "images" / split
        lbl_dir = OUT / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(jpg, img_dir / jpg.name)
        (lbl_dir / (stem + ".txt")).write_text("\n".join(lines) + "\n")

    for grp, cc in counts.items():
        print(grp, dict(cc))
    for split in ("train", "val"):
        n = len(list((OUT / "images" / split).glob("*.jpg")))
        print(split, n, "images")


if __name__ == "__main__":
    main()
