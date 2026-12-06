"""从录制视频抽帧：动作 5fps、idle 2fps，缩到 640x360，存 selfcollected/frames/。"""
from pathlib import Path

import cv2

HERE = Path(__file__).resolve().parent
VIDEO_DIR = HERE / "videos"
OUT_DIR = HERE / "selfcollected" / "frames"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    total = 0
    for v in sorted(VIDEO_DIR.glob("*.mp4")):
        fps_target = 2.0 if v.stem.startswith("idle") else 5.0
        cap = cv2.VideoCapture(str(v))
        src_fps = cap.get(cv2.CAP_PROP_FPS)
        step = max(round(src_fps / fps_target), 1)
        i = kept = 0
        while True:
            ok, f = cap.read()
            if not ok:
                break
            if i % step == 0:
                f = cv2.resize(f, (640, 360))
                cv2.imwrite(str(OUT_DIR / f"{v.stem}_f{i:04d}.jpg"), f,
                            [cv2.IMWRITE_JPEG_QUALITY, 85])
                kept += 1
            i += 1
        cap.release()
        total += kept
        print(f"{v.stem:20s} {kept:4d} frames")
    print("total:", total)


if __name__ == "__main__":
    main()