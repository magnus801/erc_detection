#!/usr/bin/env python3
"""
export_engine.py  –  Convert a trained YOLO‑v11 segmentation .pt file
                     to a TensorRT .engine on Jetson AGX Orin.

USAGE
    python3 export_engine.py \
        --weights /home/strix-0/Yolo_models/final.pt \
        --imgsz 896 768             # (width height)
    # ‑‑imgsz defaults to 896 768 if omitted
"""

import argparse
from pathlib import Path
from ultralytics import YOLO


def export_to_engine(weights: Path, imgsz: tuple[int, int]):
    """
    Build a fixed‑shape FP16 TensorRT engine that lives next to the .pt file.
    """
    weights = Path(weights).expanduser().resolve()
    assert weights.exists(), f"weights not found: {weights}"

    print(f"[ℹ] Exporting {weights.name} → TensorRT .engine …")
    YOLO(weights).export(
        task="segment",         # your model is segmentation
        format="engine",        # TensorRT engine output
        imgsz=imgsz,            # (width, height)
        half=True,              # FP16
        device="cuda:0",        # GPU on AGX Orin
        dynamic=False           # fixed shape = fastest
    )
    engine_path = weights.with_suffix(".engine")
    print(f"[✅] Done. Engine saved at {engine_path}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="YOLO‑v11 .pt → .engine exporter")
    p.add_argument("--weights", required=True,
                   help="Path to trained .pt file")
    p.add_argument("--imgsz", nargs=2, type=int, default=[896, 768],
                   metavar=("WIDTH", "HEIGHT"),
                   help="Inference resolution (default: 896 768)")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    export_to_engine(Path(args.weights), tuple(args.imgsz))

