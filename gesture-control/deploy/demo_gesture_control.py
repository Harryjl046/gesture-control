"""实时手势操控 demo：摄像头 -> ONNX 检测 -> 状态机 -> 鼠标动作（--control 开启）。"""
import argparse
import csv
import ctypes
import math
import time
from pathlib import Path

import cv2

from gesture_pipeline import FIST, NAMES, OK, STOP, Detector, StateMachine

WHEEL_DELTA = 120  # Windows 一格滚轮的输入单位，本机 PyAutoGUI 后端直接透传该值。

class PalmPointer:
    """以每次重新张掌的位置为起点，按屏幕比例输出相对位移。"""

    def __init__(self, sensitivity):
        self.sensitivity = sensitivity
        self.anchor = None

    def update(self, palm, w, h, screen):
        if palm is None:
            self.anchor = None
            return 0, 0
        x, y = palm[2] / w, palm[3] / h
        if self.anchor is None:
            self.anchor = self.filtered = (x, y)
            self.sent = (0, 0)
            return 0, 0
        fx, fy = self.filtered
        self.filtered = fx + 0.55 * (x - fx), fy + 0.55 * (y - fy)
        fx, fy = self.filtered
        target_x = round((self.anchor[0] - fx) * screen[0] * self.sensitivity)
        target_y = round((fy - self.anchor[1]) * screen[1] * self.sensitivity)
        dx, dy = target_x - self.sent[0], target_y - self.sent[1]
        # 用累计位移判断微抖，缓慢移动仍可越过死区。
        if max(abs(dx) / screen[0], abs(dy) / screen[1]) < 0.002 * self.sensitivity:
            return 0, 0
        self.sent = target_x, target_y
        return dx, dy


class PalmScroll:
    """按掌心相对起始高度的偏移控制速度，单位为滚轮格/秒。"""

    def __init__(self):
        self.center = None
        self.last_time = None
        self.rate = 0.0
        self.remainder = 0.0

    def update(self, y, now):
        if self.center is None or y is None:
            self.center = y
            self.last_time = now
            self.rate = self.remainder = 0.0
            return 0
        offset = self.center - y
        rate = math.copysign(min(24.0, max(0.0, abs(offset) - 0.06) * 100), offset)
        if rate * self.rate <= 0:
            self.remainder = 0.0
        # 按实耗时间累计；窗口或推理卡顿后不补发一串滚轮。
        dt = min(0.15, max(0.0, now - self.last_time))
        self.last_time, self.rate = now, rate
        self.remainder += rate * dt
        ticks = math.trunc(self.remainder)
        self.remainder -= ticks
        return ticks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--control", action="store_true", help="真实控制鼠标（默认只演示不控制）")
    ap.add_argument("--exposure", type=float, default=-5.0)
    ap.add_argument("--record", default=None, help="把带框和事件字幕的画面存成 mp4 的路径")
    ap.add_argument("--control-log", "--swipe-log", type=Path, help="逐帧保存光标、滚轮和点击诊断 CSV")
    ap.add_argument("--pointer-mode", choices=("track",), help=argparse.SUPPRESS)
    ap.add_argument("--sensitivity", type=float, default=2.0, help="跟手模式的屏幕位移倍率")
    ap.add_argument("--preview-size", choices=("test", "demo"), default="test",
                    help="test 使用大预览，demo 使用原来的小窗口")
    args = ap.parse_args()
    if not math.isfinite(args.sensitivity) or args.sensitivity <= 0:
        ap.error("--sensitivity 必须是正的有限数")
    if args.control_log:
        with args.control_log.open("x", encoding="utf-8", newline="") as log:
            print(f"控制诊断: {args.control_log.resolve()}")
            run_demo(args, log)
    else:
        run_demo(args)


def run_demo(args, log=None):
    if args.control:
        import pyautogui
        pyautogui.FAILSAFE = True

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0)
    cap.set(cv2.CAP_PROP_EXPOSURE, args.exposure)
    w, h = int(cap.get(3)), int(cap.get(4))
    det = Detector()
    sm = StateMachine(w, h)
    pointer = PalmPointer(args.sensitivity)
    # 纯预览以摄像头画布模拟屏幕，无需载入鼠标控制库。
    screen = pyautogui.size() if args.control else (w, h)
    window = "gesture control demo"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    factor = 3 if args.preview_size == "test" else 1
    cv2.resizeWindow(window, factor * round(w * 2 / 3), factor * round(h * 2 / 3))
    last_event, last_t = "", 0.0
    writer, rec_buf, rec_t0 = None, [], time.time()
    csv_writer = None
    frame_no = 0
    scrolling = False
    wheel = PalmScroll()
    # Windows 全局读取 F8，浏览器或文档获得焦点后仍可切回。
    key_state = ctypes.windll.user32.GetAsyncKeyState
    f8_down = bool(key_state(0x77) & 0x8000)
    print(f"demo {w}x{h}, control={args.control}, F8 切换光标/滚轮，q 退出")

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = time.time()
        dets = det(frame)
        pressed = bool(key_state(0x77) & 0x8000)
        if pressed and not f8_down:
            scrolling = not scrolling
            wheel = PalmScroll()
            pointer.anchor = None
        f8_down = pressed
        trace = {} if log is not None else None
        events = sm.update(t, dets, trace)
        dx = dy = ticks = 0
        palm = None
        events = [ev for ev in events if not ev.startswith("swipe_")]
        palms = [d for d in dets if d[0] == STOP]
        clicking = events or sm.in_fist or sm.pending_single is not None or sm.ok_active
        if (not clicking and sm.stable >= 2 and len(palms) == 1
                and not any(d[0] in (FIST, OK) for d in dets)):
            palm = palms[0]
        if scrolling:
            ticks = wheel.update(palm[3] / h if palm is not None else None, time.monotonic())
            if args.control and ticks:
                pyautogui.scroll(ticks * WHEEL_DELTA, _pause=False)
        else:
            dx, dy = pointer.update(palm, w, h, screen)
            if args.control and (dx or dy):
                pyautogui.moveRel(dx, dy, _pause=False)
        if trace is not None:
            trace.update(control_mode="scroll" if scrolling else "track",
                         tracking=palm is not None, pointer_dx=dx, pointer_dy=dy, scroll_ticks=ticks,
                         scroll_center=wheel.center, scroll_rate=wheel.rate)
            row = dict(frame=frame_no, elapsed_s=t - rec_t0, **trace, events="|".join(events))
            if csv_writer is None:
                csv_writer = csv.DictWriter(log, fieldnames=list(row))
                csv_writer.writeheader()
            csv_writer.writerow(row)
            frame_no += 1
        for ev in events:
            last_event, last_t = ev, t
            print(f"[{t:.1f}] {ev}")
            if args.control:
                if ev == "click_left":
                    pyautogui.click()
                elif ev == "click_right":
                    pyautogui.rightClick()
                elif ev == "double_click":
                    pyautogui.doubleClick()

        for c, cf, cx, cy, bw, bh in dets:
            x, y = int(cx - bw / 2), int(cy - bh / 2)
            cv2.rectangle(frame, (x, y), (x + int(bw), y + int(bh)), (0, 200, 0), 2)
            cv2.putText(frame, f"{NAMES[c]} {cf:.2f}", (x, y - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 0), 2)
        if t - last_t < 1.0 and last_event:
            cv2.putText(frame, last_event, (20, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 255), 3)
        if scrolling:
            status = "SCROLL PAUSED" if palm is None else "SCROLL STOP"
            if wheel.rate:
                status = "SCROLL UP" if wheel.rate > 0 else "SCROLL DOWN"
        else:
            status = "TRACKING" if pointer.anchor is not None else "PAUSED"
        cv2.rectangle(frame, (10, 78), (425, 144), (24, 24, 24), -1)
        cv2.putText(frame, status, (22, 126), cv2.FONT_HERSHEY_SIMPLEX,
                    1.4, (130, 255, 140) if status in ("SCROLL", "TRACKING")
                    else (75, 215, 255), 3, cv2.LINE_AA)
        cv2.putText(frame, f"F8: cursor/scroll   control={args.control}  q=quit", (20, h - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220, 220, 220), 1)
        if args.record:
            if writer is None:
                rec_buf.append(frame.copy())
                if len(rec_buf) >= 30:
                    fps_rec = len(rec_buf) / (time.time() - rec_t0)
                    writer = cv2.VideoWriter(args.record,
                                             cv2.VideoWriter_fourcc(*"mp4v"),
                                             fps_rec, (w, h))
                    for bf in rec_buf:
                        writer.write(bf)
                    rec_buf = []
            else:
                writer.write(frame)
        cv2.imshow(window, frame)
        if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
            break
    cap.release()
    if writer is not None:
        writer.release()
        print(f"演示视频已保存: {args.record}")
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
