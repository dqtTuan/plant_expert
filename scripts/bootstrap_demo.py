"""Create an untrained checkpoint to exercise the app locally."""
import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from plant_expert.kg import CLASSES
from plant_expert.vision import build_model


def generate_artifacts(art_dir: Path, tau: float = 1.55) -> None:
    if any((art_dir / name).exists() for name in ("model.pt", "config.json")):
        raise SystemExit(f"Found an existing checkpoint in {art_dir}. Use --output-dir to choose another location.")
    art_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    model = build_model(len(CLASSES), p_drop=0.3, pretrained=False)
    torch.save(model.state_dict(), art_dir / "model.pt")
    cfg = {
        "classes": CLASSES,
        "tau": tau,
        "p_drop": 0.3,
        "img_size": 224,
        "mean": [0.485, 0.456, 0.406],
        "std": [0.229, 0.224, 0.225],
        "T": 20,
        "bootstrap": True,
    }
    (art_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts")
    args = parser.parse_args()
    generate_artifacts(args.output_dir)
    print(f"Created an untrained demo checkpoint in {args.output_dir}")
