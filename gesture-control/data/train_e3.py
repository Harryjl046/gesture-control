"""E3：自采帧混入 gesture7 微调，前后对比 HaGRID val 与自采 val。"""
from ultralytics import YOLO

BASE = "/home/harry/lab/final/runs/yolo11n_640/weights/best.pt"
MIX = "/home/harry/lab/final/data/mix_e3.yaml"
SELF_VAL = "/home/harry/lab/final/data/self_val.yaml"
RUNS = "/home/harry/lab/final/runs"


def main() -> None:
    base = YOLO(BASE)
    m0 = base.val(data=SELF_VAL, device=0, verbose=False)
    print(f"BASELINE self-val mAP50={m0.box.map50:.4f} mAP50-95={m0.box.map:.4f}", flush=True)

    model = YOLO(BASE)
    model.train(data=MIX, epochs=30, patience=10, imgsz=640, batch=16,
                lr0=0.001, project=RUNS, name="e3_finetune_v2", device=0,
                exist_ok=True)

    best = YOLO(f"{RUNS}/e3_finetune_v2/weights/best.pt")
    m1 = best.val(data=MIX, device=0, verbose=False)
    m2 = best.val(data=SELF_VAL, device=0, verbose=False)
    print(f"E3 hagrid-val mAP50={m1.box.map50:.4f} mAP50-95={m1.box.map:.4f}", flush=True)
    print(f"E3 self-val  mAP50={m2.box.map50:.4f} mAP50-95={m2.box.map:.4f}", flush=True)


if __name__ == "__main__":
    main()