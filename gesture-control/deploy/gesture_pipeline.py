"""本机 CPU 推理：ONNX YOLO11 + 时序状态机。检测器只认单帧姿势，动作由状态机识别。"""
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

HERE = Path(__file__).resolve().parent
ONNX = HERE / "gesture_e3v2.onnx"
NAMES = ["palm", "fist", "like", "dislike", "ok", "stop", "no_gesture"]
FIST, OK, STOP = 1, 4, 5
CONF = 0.4


class Detector:
    def __init__(self, path=ONNX, imgsz=640):
        self.sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()[0].name
        self.imgsz = imgsz

    def __call__(self, frame):
        h, w = frame.shape[:2]
        s = self.imgsz / max(h, w)
        nw, nh = int(w * s), int(h * s)
        px, py = (self.imgsz - nw) // 2, (self.imgsz - nh) // 2
        img = cv2.resize(frame, (nw, nh))
        canvas = np.full((self.imgsz, self.imgsz, 3), 114, np.uint8)
        canvas[py:py + nh, px:px + nw] = img
        blob = canvas.transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        out = self.sess.run(None, {self.inp: blob})[0][0].T   # (8400, 4+nc)
        scores = out[:, 4:]
        conf = scores.max(axis=1)
        keep = conf >= CONF
        out, conf = out[keep], conf[keep]
        if len(out) == 0:
            return []
        cls = scores[keep].argmax(axis=1)
        cx, cy, bw, bh = out[:, 0], out[:, 1], out[:, 2], out[:, 3]
        x = (cx - bw / 2 - px) / s
        y = (cy - bh / 2 - py) / s
        boxes = np.stack([x, y, bw / s, bh / s], axis=1).tolist()
        idx = cv2.dnn.NMSBoxes(boxes, conf.tolist(), CONF, 0.45)
        res = []
        for i in np.array(idx).flatten():
            bx, by, bw2, bh2 = boxes[i]
            res.append((int(cls[i]), float(conf[i]),
                        bx + bw2 / 2, by + bh2 / 2, bw2, bh2))
        return res


class StateMachine:
    """输入逐帧 (t, dets)，输出动作事件。坐标为画面坐标（不镜像）。"""

    def __init__(self, frame_w, frame_h):
        self.W, self.H = frame_w, frame_h
        self.last_cls, self.stable = None, 0
        self.reset_swipe()
        self.in_fist = False
        self.palm_between_fists = False
        self.last_fist_onset = None
        self.suppress_release = False
        self.saw_ok = False
        self.pending_single = None
        self.ok_active = False
        self.ok_gone = 0

    def reset_swipe(self):
        """切换控制方式时丢弃旧滑动轨迹，点击计时独立保留。"""
        self.trail = deque()
        self.swipe_locked = False
        self.release_start = None
        self.release_frames = 0
        self.last_stop_size = None
        self.horizontal_gap = None
        self.cooldown = 0.0
        self.armed, self.rest, self.prev_stop = False, 0, None

    def _stable_cls(self, dets):
        gest = [d for d in dets if d[0] in (FIST, OK, STOP)]
        c = max(gest, key=lambda d: d[1])[0] if gest else None
        if c == self.last_cls:
            self.stable += 1
        else:
            self.last_cls, self.stable = c, 1
        return c if self.stable >= 2 else None

    def update(self, t, dets, swipe_trace=None):
        events = []
        c = self._stable_cls(dets)
        stop = max((d for d in dets if d[0] == STOP), key=lambda d: d[1], default=None)
        # 转掌回位：持续看不到正面张掌后，才允许下一次张掌停稳并移动。
        if self.swipe_locked:
            if stop is None:
                if self.release_start is None:
                    self.release_start = t
                self.release_frames += 1
                if self.release_frames >= 4 and t - self.release_start >= 0.55:
                    self.swipe_locked = False
            else:
                self.release_start = None
                self.release_frames = 0
        joined = False
        # 只挂起已经开始横移的最后两点。握拳、捏圈或换轴均走原来的流程。
        if self.horizontal_gap is None and not stop and self.last_cls is None and len(self.trail) >= 2:
            a, b = self.trail[-2], self.trail[-1]
            dx = (b[1] - a[1]) / self.W
            dy = (b[2] - a[2]) / self.H
            if abs(dx) > max(0.002, abs(dy)) and self.armed:
                self.horizontal_gap = (a, b, self.last_stop_size)
        if self.horizontal_gap is not None:
            a, b, size = self.horizontal_gap
            if self.last_cls not in (None, STOP) or t - b[0] > 0.55:
                self.horizontal_gap = None
            elif stop:
                dx = (stop[2] - b[1]) / self.W
                dy = (stop[3] - b[2]) / self.H
                same_size = all(0.6 <= new / max(old, 1) <= 1.65
                                for new, old in zip(stop[4:6], size))
                if not (same_size and dx * (b[1] - a[1]) > 0 and abs(dx) > 2 * abs(dy)
                        and abs(dy) <= 0.12 and abs(dx) <= 0.45):
                    self.horizontal_gap = None
                elif self.stable >= 2:
                    # 第二个实测点也要沿原方向运动。补回首个恢复点后再做完整轨迹判定。
                    if self.prev_stop and (stop[2] - self.prev_stop[1]) * dx > 0:
                        self.trail.clear()
                        self.trail.extend((a, b, self.prev_stop))
                        joined = True
                    self.horizontal_gap = None
        if stop:
            self.last_stop_size = stop[4:6]
        if swipe_trace is not None:
            swipe_trace.update(horizontal_join=joined, stop_w=stop[4] if stop else "",
                               stop_h=stop[5] if stop else "",
                               raw_pose=NAMES[self.last_cls] if self.last_cls is not None else "",
                               stable_frames=self.stable, stable_stop=c == STOP,
                               stop_conf=stop[1] if stop else "", x=stop[2] / self.W if stop else "",
                               y=stop[3] / self.H if stop else "", rest_speed="", rest_count=self.rest,
                               cooldown_s=max(0.0, self.cooldown - t), points=0,
                               dx="", dy="", speed="", monotonic="")

        if self.pending_single is not None and t - self.pending_single > 0.6:
            events.append("click_left")
            self.pending_single = None
            self.last_fist_onset = None

        if stop is not None:
            if self.prev_stop is not None and not self.armed and not self.swipe_locked:
                dt = max(t - self.prev_stop[0], 1e-3)
                speed = max(abs(stop[2] - self.prev_stop[1]) / self.W,
                            abs(stop[3] - self.prev_stop[2]) / self.H) / dt
                self.rest = self.rest + 1 if speed < 0.06 else 0
                if swipe_trace is not None:
                    swipe_trace.update(rest_speed=speed, rest_count=self.rest)
                if self.rest >= 5:
                    self.armed, self.rest = True, 0
                    self.trail.clear()
            self.prev_stop = (t, stop[2], stop[3])
        else:
            self.prev_stop = None

        if swipe_trace is not None:
            swipe_trace["armed"] = self.armed
            if self.swipe_locked:
                swipe_trace["gate"] = "waiting_for_release"
            elif c != STOP:
                swipe_trace["gate"] = "unstable_or_other_pose" if stop else "no_stop"
            elif not self.armed:
                swipe_trace["gate"] = "waiting_for_rest"
            elif t < self.cooldown:
                swipe_trace["gate"] = "cooldown"
            else:
                swipe_trace["gate"] = "collecting_points"
        if c == STOP and stop is not None and self.armed and t >= self.cooldown:
            self.trail.append((t, stop[2], stop[3]))
            while self.trail and t - self.trail[0][0] > 0.6:
                self.trail.popleft()
            if swipe_trace is not None:
                swipe_trace["points"] = len(self.trail)
            if len(self.trail) >= 4:
                t0, x0, y0 = self.trail[0]
                dx, dy = stop[2] - x0, stop[3] - y0
                horiz = abs(dx) / self.W >= abs(dy) / self.H
                mag = abs(dx) / self.W if horiz else abs(dy) / self.H
                span = max(t - t0, 1e-3)
                if swipe_trace is not None:
                    swipe_trace.update(dx=dx / self.W, dy=dy / self.H, speed=mag / span,
                                       gate="distance" if mag < 0.08 else "speed")
                if mag >= 0.08 and mag / span >= 0.15:
                    steps = np.sign(np.diff([p[1] if horiz else p[2] for p in self.trail]))
                    want = np.sign(dx if horiz else dy)
                    monotonic = (steps == want).mean()
                    if swipe_trace is not None:
                        swipe_trace.update(monotonic=monotonic, gate="direction_consistency")
                    if monotonic >= 0.9:
                        if horiz:
                            events.append("swipe_left" if dx > 0 else "swipe_right")
                        else:
                            events.append("swipe_up" if dy < 0 else "swipe_down")
                        self.cooldown = t + 0.8
                        if swipe_trace is not None:
                            swipe_trace["gate"] = "triggered"
                        self.armed, self.rest = False, 0
                        self.swipe_locked = True
                        self.release_start = None
                        self.release_frames = 0
                        self.trail.clear()
        elif c != STOP:
            self.trail.clear()

        # 首拳后的一帧张掌可分隔两拳；仅丢框不分隔，也不提前结算单击。
        if self.in_fist and self.last_cls == STOP:
            self.palm_between_fists = True
        if c == FIST:
            quick_second = (self.palm_between_fists and not self.saw_ok
                            and self.last_fist_onset is not None
                            and t - self.last_fist_onset <= 1.2)
            if not self.in_fist or quick_second:
                self.palm_between_fists = False
                self.in_fist = True
                self.saw_ok = False
                if self.last_fist_onset is not None and t - self.last_fist_onset <= 1.2:
                    events.append("double_click")
                    self.pending_single = None
                    self.last_fist_onset = None
                    self.suppress_release = True
                else:
                    self.last_fist_onset = t
        elif self.in_fist and c == STOP:
            self.in_fist = False
            self.palm_between_fists = False
            if self.suppress_release:
                self.suppress_release = False
            elif not self.saw_ok:
                self.pending_single = t
        ok_det = max((d for d in dets if d[0] == OK), key=lambda d: d[1], default=None)
        c_ok = c == OK or (ok_det is not None and ok_det[1] >= 0.55)
        if c_ok:
            self.saw_ok = True

        if c_ok:
            self.ok_gone = 0
            if not self.ok_active:
                self.ok_active = True
                events.append("click_right")
        elif self.ok_active:
            self.ok_gone += 1
            if self.ok_gone >= 6:
                self.ok_active = False
        return events
