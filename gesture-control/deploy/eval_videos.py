"""用录制视频考状态机：每段期望动作 vs 实际事件，idle 统计误触发次/分钟。"""
import sys
import time
from pathlib import Path

import cv2

from gesture_pipeline import Detector, StateMachine

VIDEOS = Path(__file__).resolve().parent.parent / "data" / "videos"


def main():
    det = Detector(sys.argv[1], int(sys.argv[2])) if len(sys.argv) > 2 else Detector()
    rows = []
    idle_events, idle_secs = 0, 0.0
    t_start = time.time()
    for v in sorted(VIDEOS.glob("*.mp4")):
        action = v.stem.rsplit("_", 1)[0]
        cap = cv2.VideoCapture(str(v))
        fps = cap.get(cv2.CAP_PROP_FPS)
        w, h = int(cap.get(3)), int(cap.get(4))
        sm = StateMachine(w, h)
        stride = 2 if action == "idle" else 1
        events, i = [], 0
        while True:
            ok, f = cap.read()
            if not ok:
                break
            if i % stride == 0:
                events += sm.update(i / fps, det(f))
            i += 1
        cap.release()
        dur = i / fps
        events += sm.update(dur + 1.0, [])
        if action == "idle":
            idle_events += len(events)
            idle_secs += dur
            rows.append((v.stem, "no_event", events, dur))
        else:
            rows.append((v.stem, action, events, dur))
    good = 0
    for name, expect, events, dur in rows:
        if expect == "no_event":
            ok = len(events) == 0
            print(f"{name:20s} expect=no_event   got={events} ({dur:.0f}s)")
        else:
            ok = events == [expect]
            print(f"{name:20s} expect={expect:13s} got={events} {'OK' if ok else '<<< MISS'}")
        good += ok
    print(f"\nclips correct: {good}/{len(rows)}")
    print(f"idle misfire: {idle_events} events / {idle_secs/60:.1f} min "
          f"= {idle_events/(idle_secs/60):.2f} per min")
    print(f"elapsed {time.time()-t_start:.0f}s")


if __name__ == "__main__":
    main()