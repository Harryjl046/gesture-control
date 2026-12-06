"""Build a filtered YOLO detection subset from the extracted HaGRIDv2 `yolo_format` tree.

Keeps only images that contain at least one box of the selected classes, re-indexes those classes
to 0..K-1 (in the order given), caps the number of images per class in train, copies images/labels
into --out, and writes data.yaml plus per-split class statistics (CSV + bar chart).

Example:
  python prepare_subset.py --src datasets/hagrid/raw/yolo_format --out datasets/hagrid/gesture7 \
      --classes palm fist like dislike ok stop no_gesture --cap 4000
"""
import argparse
import csv
import random
import shutil
from collections import Counter
from pathlib import Path

SPLITS = ("train", "val", "test")
IMG_EXTS = (".jpg", ".jpeg", ".png")


def read_names(data_yaml: Path) -> dict[int, str]:
    names, inside = {}, False
    for line in data_yaml.read_text(encoding="utf-8").splitlines():
        if line.startswith("names:"):
            inside = True
            continue
        if inside:
            if not line.startswith(" "):
                break
            key, value = line.split(":", 1)
            names[int(key.strip())] = value.strip()
    return names


def read_labels(path: Path) -> list[tuple[int, list[str]]]:
    rows = []
    for line in path.read_text().splitlines():
        parts = line.split()
        if len(parts) >= 5:
            rows.append((int(parts[0]), parts[1:5]))
    return rows


def find_image(img_dir: Path, stem: str) -> Path | None:
    for ext in IMG_EXTS:
        p = img_dir / (stem + ext)
        if p.exists():
            return p
    return None


def process_split(src: Path, out: Path, split: str, keep: dict[int, int], cap: int, seed: int):
    img_dir, lbl_dir = src / "images" / split, src / "labels" / split
    if not img_dir.is_dir():
        return [], Counter(), Counter(), 0

    items, missing = [], 0
    for lbl in sorted(lbl_dir.glob("*.txt")):
        kept = [(keep[c], box) for c, box in read_labels(lbl) if c in keep]
        if not kept:
            continue
        img = find_image(img_dir, lbl.stem)
        if img is None:
            missing += 1
            continue
        items.append((img, lbl, kept))

    random.Random(seed).shuffle(items)
    chosen, img_count, box_count = [], Counter(), Counter()
    for img, lbl, kept in items:
        classes = {c for c, _ in kept}
        if split == "train" and any(img_count[c] >= cap for c in classes):
            continue
        chosen.append((img, lbl, kept))
        img_count.update(classes)
        box_count.update(c for c, _ in kept)

    (out / "images" / split).mkdir(parents=True, exist_ok=True)
    (out / "labels" / split).mkdir(parents=True, exist_ok=True)
    for img, lbl, kept in chosen:
        shutil.copy2(img, out / "images" / split / img.name)
        (out / "labels" / split / lbl.name).write_text("".join(f"{c} {' '.join(box)}\n" for c, box in kept))

    print(f"[{split}] candidates={len(items)} missing_images={missing} kept_images={len(chosen)} "
          f"boxes={sum(box_count.values())}")
    return chosen, img_count, box_count, missing


def plot_stats(rows: list[dict], classes: list[str], out_png: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    splits = [s for s in SPLITS if any(r["split"] == s for r in rows)]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    width = 0.8 / len(splits)
    for i, split in enumerate(splits):
        vals = [next((r["images"] for r in rows if r["split"] == split and r["class"] == c), 0) for c in classes]
        bars = ax.bar([x + i * width for x in range(len(classes))], vals, width, label=split)
        ax.bar_label(bars, fontsize=7, padding=1)
    ax.set_xticks([x + width * (len(splits) - 1) / 2 for x in range(len(classes))])
    ax.set_xticklabels(classes, rotation=20)
    ax.set_ylabel("images")
    ax.set_title("Images per class per split")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="extracted yolo_format directory")
    ap.add_argument("--out", required=True, help="output dataset directory")
    ap.add_argument("--classes", nargs="+", required=True, help="class names to keep, in order")
    ap.add_argument("--cap", type=int, default=4000, help="max images per class in train")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    src, out = Path(args.src), Path(args.out).resolve()
    src_names = read_names(src / "data.yaml")
    missing_names = [c for c in args.classes if c not in src_names.values()]
    if missing_names:
        raise SystemExit(f"classes not in source data.yaml: {missing_names}")
    keep = {src_id: new_id for new_id, c in enumerate(args.classes) for src_id, n in src_names.items() if n == c}
    print(f"source classes: {len(src_names)}  keeping: {keep}")

    rows, total_missing = [], 0
    for split in SPLITS:
        _, img_count, box_count, missing = process_split(src, out, split, keep, args.cap, args.seed)
        total_missing += missing
        for c, name in enumerate(args.classes):
            rows.append({"split": split, "class_id": c, "class": name,
                         "images": img_count.get(c, 0), "boxes": box_count.get(c, 0)})

    with open(out / "class_stats.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    plot_stats(rows, args.classes, out / "class_stats.png")

    yaml = [f"path: {out.as_posix()}", "train: images/train", "val: images/val", "test: images/test", "names:"]
    yaml += [f"  {i}: {c}" for i, c in enumerate(args.classes)]
    (out / "data.yaml").write_text("\n".join(yaml) + "\n", encoding="utf-8")
    print(f"\nlabels without image: {total_missing}")
    print(f"wrote {out / 'data.yaml'}, class_stats.csv, class_stats.png")
    for split in SPLITS:
        n_img = len(list((out / "images" / split).glob("*"))) if (out / "images" / split).is_dir() else 0
        n_lbl = sum(r["images"] for r in rows if r["split"] == split)
        print(f"  {split:5s} images={n_img}  class-image memberships={n_lbl}")


if __name__ == "__main__":
    main()
