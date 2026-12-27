"""Export a YOLO dataset with clear leaf backgrounds replaced by neutral gray."""
import argparse
import csv
import hashlib
import json
import os
import shutil
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import yaml
from PIL import Image, ImageOps

from plant_expert.data.image_background import BACKGROUND_METHOD, remove_leaf_background


def link_or_copy(source, target):
    try:
        os.link(source, target)
    except OSError:
        shutil.copyfile(source, target)


def export(dataset, output):
    dataset = dataset.resolve(strict=True)
    output = output.resolve()
    if output.exists() or output.is_relative_to(dataset):
        raise ValueError("Choose a new dataset directory outside the input dataset.")
    config = yaml.safe_load((dataset / "dataset.yaml").read_text(encoding="utf-8"))
    audit = json.loads((dataset / "audit.json").read_text(encoding="utf-8"))
    if audit.get("background_removal"):
        raise ValueError("Use the original YOLO dataset as input for background removal.")
    cv2.setNumThreads(1)
    counts = Counter()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="leaf-background-", dir=output.parent) as temporary:
        staged = Path(temporary) / "dataset"
        staged.mkdir()
        with (dataset / "manifest.csv").open(encoding="utf-8-sig", newline="") as source, (
            staged / "manifest.csv"
        ).open("w", encoding="utf-8", newline="") as destination:
            rows = csv.DictReader(source)
            writer = csv.DictWriter(destination, fieldnames=[*rows.fieldnames, "background_removed", "input_sha256"])
            writer.writeheader()
            for index, row in enumerate(rows, start=1):
                entry = Path(row["dataset_image"])
                split = row["split"]
                src_image = dataset / entry
                src_label = dataset / "labels" / split / entry.with_suffix(".txt").name
                with Image.open(src_image) as image:
                    oriented = ImageOps.exif_transpose(image).convert("RGB")
                    processed, changed = remove_leaf_background(oriented)

                target_entry = entry.with_suffix(".png") if changed else entry
                target = staged / target_entry
                label = staged / "labels" / split / target_entry.with_suffix(".txt").name
                target.parent.mkdir(parents=True, exist_ok=True)
                label.parent.mkdir(parents=True, exist_ok=True)
                row["input_sha256"] = row.get("sha256", "")
                if changed:
                    processed.save(target, compress_level=1)
                    row["sha256"] = hashlib.sha256(target.read_bytes()).hexdigest()
                    if row.get("pixel_sha256"):
                        row["pixel_sha256"] = hashlib.sha256(
                            repr(processed.size).encode() + processed.tobytes()
                        ).hexdigest()
                else:
                    link_or_copy(src_image, target)
                shutil.copyfile(src_label, label)
                writer.writerow({**row, "dataset_image": target_entry.as_posix(), "background_removed": int(changed)})
                counts[split, "masked" if changed else "unchanged"] += 1
                if index % 5000 == 0:
                    print(f"Processed {index:,} images", flush=True)

        config["path"] = output.as_posix()
        (staged / "dataset.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        audit["background_removal"] = {
            "method": BACKGROUND_METHOD,
            "source_dataset": str(dataset),
            "source_manifest_sha256": hashlib.sha256((dataset / "manifest.csv").read_bytes()).hexdigest(),
            "counts": {split: {status: total for (group, status), total in counts.items() if group == split}
                       for split in dict.fromkeys(group for group, _ in counts)},
        }
        (staged / "audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
        staged.rename(output)
    print(json.dumps(audit["background_removal"], indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="Original directory containing dataset.yaml")
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    export(arguments.dataset, arguments.output)
