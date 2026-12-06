# 基于目标检测的手势操控

Windows 摄像头鼠标。YOLO11n 检测手型，时序程序将张掌、握拳、捏圈转换为连续光标、滚轮和点击。仓库内附 v2/640 的 CPU 推理模型，可以直接运行演示。[实验报告](PB23071421_王杰林_基于目标检测的手势操控.pdf) 介绍数据划分、训练设置和版本比较。

## 在 Windows 上运行

在仓库根目录打开 PowerShell，使用 Python 3.12 和可用的摄像头。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe gesture-control/deploy/demo_gesture_control.py --control --preview-size demo --sensitivity 1.2 --exposure -5
```

张掌移动光标，侧掌回位；握拳后张掌触发单击，快速连续两拳触发双击，捏圈触发右键。在手处于中央时按 F8 切换到滚轮，上抬或下放后保持可持续滚动，回中停止；再次按 F8 返回跟手。预览窗口获得焦点时按 Q 退出。去掉 `--control` 可只观察识别结果。

## 数据与实验

- `gesture-control/data/` 包含 HaGRIDv2 子集准备、个人录像采集、抽帧和标注脚本。公开数据来源见报告；个人录像及逐帧诊断保存在实验机。
- `gesture-control/train/train.py` 是公开数据训练入口。在 GPU 机器安装与硬件匹配的 PyTorch（实验使用 2.11.0+cu128）并安装 `requirements-train.txt`。准备好 YOLO 数据后运行 `python gesture-control/train/train.py --data /path/to/data.yaml --model n --imgsz 640 --batch 32`。混合微调入口为 `gesture-control/data/train_e3.py`；其路径常量及数据 YAML 对应原训练机，迁移时须指向实际数据和基线权重。
- `gesture-control/deploy/gesture_e3v2.onnx` 是正式 v2/640 模型。运行 Demo 只需推理依赖。训练汇总在 `gesture-control/report/results/`。
- 在实验机将带动作名的录像放入 `gesture-control/data/videos/`（含 idle 静止段）后，运行 `python gesture-control/deploy/eval_videos.py`。原 46 段在 v2/640 上通过 46/46，静止约 7.82 分钟零误触发；连续跟手和滚轮另做桌面实测。
