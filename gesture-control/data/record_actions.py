"""按数字键选动作，空格开始/停止录制，q 退出。视频存到 videos/<动作名>_<序号>.mp4。"""
import argparse
import time
from pathlib import Path

import cv2

HERE = Path(__file__).resolve().parent
VIDEO_DIR = HERE / "videos"

ACTIONS = {
    ord("1"): "idle",          # 静止/无手/随意活动
    ord("2"): "swipe_up",      # palm 上滑
    ord("3"): "swipe_down",    # palm 下滑
    ord("4"): "swipe_left",    # palm 左滑
    ord("5"): "swipe_right",   # palm 右滑
    ord("6"): "click_left",    # palm->fist->palm 单击
    ord("7"): "click_right",   # ok 姿势右键
    ord("8"): "double_click",  # 两次快速握拳
}


def next_index(action: str) -> int:
    existing = list(VIDEO_DIR.glob(f"{action}_*.mp4"))
    nums = []
    for p in existing:
        tail = p.stem.rsplit("_", 1)[-1]
        if tail.isdigit():
            nums.append(int(tail))
    return max(nums, default=0) + 1


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exposure", type=float, default=-5.0,
                        help="手动曝光档位，画面太暗调大(如-4)、太亮调小(如-6)")
    args = parser.parse_args()

    VIDEO_DIR.mkdir(exist_ok=True)
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise SystemExit("打不开摄像头 0，检查是否被其他程序占用")
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0)
    cap.set(cv2.CAP_PROP_EXPOSURE, args.exposure)
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps != fps or fps <= 1:
        t0 = time.time()
        n = 0
        while time.time() - t0 < 1.0:
            if cap.read()[0]:
                n += 1
        fps = max(n / (time.time() - t0), 5.0)
        print(f"摄像头不报帧率，实测 {fps:.1f}fps")
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"摄像头 {w}x{h} @ {fps:.1f}fps，视频保存到 {VIDEO_DIR}")

    action = "idle"
    writer = None
    rec_start = 0.0
    rec_path = None
    counts = {a: next_index(a) - 1 for a in ACTIONS.values()}

    while True:
        ok, frame = cap.read()
        if not ok:
            print("读帧失败，退出")
            break

        if writer is not None:
            writer.write(frame)

        view = frame.copy()
        elapsed = time.time() - rec_start if writer is not None else 0.0
        status = f"REC {elapsed:4.1f}s" if writer is not None else "READY"
        color = (0, 0, 255) if writer is not None else (0, 200, 0)
        cv2.rectangle(view, (0, 0), (w, 64), (30, 30, 30), -1)
        cv2.putText(view, f"[{action}] {status}  clips:{counts[action]}",
                    (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        cv2.putText(view, "1-8:action  SPACE:rec/stop  Q:quit  (preview NOT mirrored)",
                    (10, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1)
        legend = "  ".join(f"{chr(k)}:{v}" for k, v in ACTIONS.items())
        cv2.rectangle(view, (0, h - 30), (w, h), (30, 30, 30), -1)
        cv2.putText(view, legend, (10, h - 9),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
        cv2.imshow("gesture recorder", view)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if key in ACTIONS:
            if writer is not None:
                writer.release()
                writer = None
                print(f"已保存 {rec_path} ({elapsed:.1f}s)")
            action = ACTIONS[key]
        elif key == ord(" "):
            if writer is None:
                idx = next_index(action)
                rec_path = VIDEO_DIR / f"{action}_{idx:02d}.mp4"
                writer = cv2.VideoWriter(str(rec_path),
                                         cv2.VideoWriter_fourcc(*"mp4v"),
                                         fps, (w, h))
                if not writer.isOpened():
                    raise SystemExit("VideoWriter 打不开，编码器 mp4v 不可用")
                rec_start = time.time()
                counts[action] = idx
                print(f"开始录制 {rec_path.name}")
            else:
                writer.release()
                writer = None
                print(f"已保存 {rec_path} ({time.time() - rec_start:.1f}s)")

    if writer is not None:
        writer.release()
        print(f"已保存 {rec_path}")
    cap.release()
    cv2.destroyAllWindows()
    print("各动作段数:", {a: c for a, c in counts.items() if c})


if __name__ == "__main__":
    main()