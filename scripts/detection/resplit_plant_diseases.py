"""Re-split New Plant Diseases Dataset (Augmented) into leak-free train/valid/test splits.

Groups augmented variants (_90deg, _180deg, _270deg, _flipLR, _flipTB, _new...) by original
image ID so every variant of an image lands in the same split, preventing data leakage.
Creates hardlinks by default (fast, zero extra disk space, original dataset untouched).
"""

from __future__ import annotations

import argparse
import csv
import os
import random
import re
import shutil
from collections import defaultdict
from pathlib import Path

AUG_SUFFIX_RE = re.compile(
    r"_(?:90deg|180deg|270deg|flipLR|flipTB|new[A-Za-z0-9]+)$",
    re.IGNORECASE,
)


def sanitize_filename(filename: str) -> str:
    p = Path(filename)
    stem = p.stem.strip()
    suffix = p.suffix.strip()
    return f"{stem}{suffix}"


def extract_base_id(filename: str) -> str:
    stem = Path(filename).stem.strip()
    if "___" in stem:
        return stem.split("___", 1)[0]
    return AUG_SUFFIX_RE.sub("", stem)


def link_or_copy(src: Path, dst: Path, mode: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if mode == "hardlink":
        try:
            os.link(src, dst)
            return
        except OSError:
            pass
    shutil.copy2(src, dst)


def resplit_dataset(
    src_root: Path,
    dst_root: Path,
    train_ratio: float = 0.70,
    valid_ratio: float = 0.15,
    seed: int = 42,
    mode: str = "hardlink",
) -> None:
    if dst_root.exists() and any(dst_root.iterdir()):
        raise SystemExit(f"Output directory already exists and is not empty: {dst_root}")

    source_splits = [d for d in ("train", "valid", "val", "test") if (src_root / d).is_dir()]
    if not source_splits:
        raise SystemExit(f"No train/valid folders found inside: {src_root}")

    # Collect all images grouped by class_name -> base_id -> list[Path]
    by_class: dict[str, dict[str, list[Path]]] = defaultdict(lambda: defaultdict(list))
    seen_names: set[tuple[str, str]] = set()
    duplicates_skipped = 0

    for split_name in source_splits:
        split_dir = src_root / split_name
        for cls_dir in sorted(d for d in split_dir.iterdir() if d.is_dir()):
            cls_name = cls_dir.name
            for img_path in cls_dir.iterdir():
                if not img_path.is_file():
                    continue
                clean_name = sanitize_filename(img_path.name)
                key = (cls_name, clean_name)
                if key in seen_names:
                    duplicates_skipped += 1
                    continue
                seen_names.add(key)
                base_id = extract_base_id(clean_name)
                by_class[cls_name][base_id].append(img_path)

    rng = random.Random(seed)
    dst_root.mkdir(parents=True, exist_ok=True)

    split_file_counts = defaultdict(int)
    split_group_counts = defaultdict(int)
    split_ids: dict[str, set[tuple[str, str]]] = defaultdict(set)
    manifest_rows: list[tuple[str, str, str, str, str]] = []

    for cls_name in sorted(by_class):
        groups = by_class[cls_name]
        base_ids = sorted(groups.keys())
        rng.shuffle(base_ids)

        n = len(base_ids)
        n_train = max(1, int(round(n * train_ratio)))
        n_valid = max(1, int(round(n * valid_ratio)))
        if n_train + n_valid >= n:
            n_train = max(1, n - 2)
            n_valid = 1

        assignments = {
            "train": base_ids[:n_train],
            "valid": base_ids[n_train : n_train + n_valid],
            "test": base_ids[n_train + n_valid :],
        }

        for split_name, ids in assignments.items():
            for bid in ids:
                split_group_counts[split_name] += 1
                split_ids[split_name].add((cls_name, bid))
                for src_path in sorted(groups[bid], key=lambda p: p.name):
                    clean_name = sanitize_filename(src_path.name)
                    dst_path = dst_root / split_name / cls_name / clean_name
                    link_or_copy(src_path, dst_path, mode=mode)
                    split_file_counts[split_name] += 1
                    rel = f"{split_name}/{cls_name}/{clean_name}"
                    manifest_rows.append((split_name, cls_name, bid, clean_name, rel))

    # Verify zero leakage across splits
    tv_overlap = split_ids["train"] & split_ids["valid"]
    tt_overlap = split_ids["train"] & split_ids["test"]
    vt_overlap = split_ids["valid"] & split_ids["test"]
    assert not (tv_overlap or tt_overlap or vt_overlap), "Data leakage detected across splits!"

    manifest_path = dst_root / "manifest.csv"
    with manifest_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["split", "class_name", "base_id", "filename", "rel_path"])
        writer.writerows(manifest_rows)

    total_files = sum(split_file_counts.values())
    total_groups = sum(split_group_counts.values())
    print(f"Done! Output: {dst_root}")
    print(f"Classes: {len(by_class)} | Duplicates skipped: {duplicates_skipped}")
    for s in ("train", "valid", "test"):
        f_cnt = split_file_counts[s]
        g_cnt = split_group_counts[s]
        print(
            f"  {s:5s}: {f_cnt:6,d} files ({f_cnt / total_files:5.1%}) | "
            f"{g_cnt:5,d} original IDs ({g_cnt / total_groups:5.1%})"
        )
    print("Leakage check (train/valid/test overlap): 0 (PASS)")
    print(f"Manifest saved: {manifest_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Leak-free train/valid/test resplitter.")
    parser.add_argument(
        "--src",
        type=Path,
        default=Path(
            r"C:\Users\Tuan\Pictures\archive\New Plant Diseases Dataset(Augmented)\New Plant Diseases Dataset(Augmented)"
        ),
    )
    parser.add_argument(
        "--dst",
        type=Path,
        default=Path(r"C:\Users\Tuan\Pictures\archive\plant_diseases_resplit"),
    )
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--valid-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mode", choices=("hardlink", "copy"), default="hardlink")
    args = parser.parse_args()
    resplit_dataset(
        src_root=args.src,
        dst_root=args.dst,
        train_ratio=args.train_ratio,
        valid_ratio=args.valid_ratio,
        seed=args.seed,
        mode=args.mode,
    )


if __name__ == "__main__":
    main()
