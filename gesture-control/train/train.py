"""Train a YOLO11 detector on the gesture subset with Ultralytics (run on PChbx GPU).

Example:
  python train.py --model n --imgsz 640 --epochs 100 --batch 32
Results go to ../runs/<name>/ (weights, results.csv, curves, PR/confusion plots).
"""
import argparse
from pathlib import Path

from ultralytics import YOLO

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(HERE.parent / "datasets/hagrid/gesture7/data.yaml"))
    ap.add_argument("--model", default="n", choices=["n", "s", "m", "l", "x"])
    ap.add_argument("--weights", default=None, help="explicit .pt path; default yolo11<model>.pt (COCO pretrained)")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="0")
    ap.add_argument("--name", default=None, help="run name; default yolo11<model>_<imgsz>")
    ap.add_argument("--extra", nargs="*", default=[], help="extra key=value overrides passed to model.train")
    args = ap.parse_args()

    name = args.name or f"yolo11{args.model}_{args.imgsz}"
    overrides = dict(kv.split("=", 1) for kv in args.extra)
    model = YOLO(args.weights or str(HERE / f"yolo11{args.model}.pt"))
    model.train(
        data=args.data, imgsz=args.imgsz, epochs=args.epochs, batch=args.batch, patience=args.patience,
        workers=args.workers, seed=args.seed, device=args.device, project=str(HERE.parent / "runs"),
        name=name, exist_ok=True, plots=True, **overrides,
    )


if __name__ == "__main__":
    main()
