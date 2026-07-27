"""
detect.py — Run object detection on any image from the command line.

Usage:
    python detect.py <image_path> [--save]

Options:
    --save   Save the annotated image as detect_output.jpg

Example:
    python detect.py my_bag.jpg --save
"""

import sys
import argparse
import os
import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "yolov8n.pt")


def detect(image_path: str, save: bool = False):
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Input image not found: {image_path}")

    model = YOLO(MODEL_PATH)

    image = Image.open(image_path).convert("RGB")
    image_np = np.array(image)

    results = model(image_np, verbose=False)[0]

    if len(results.boxes) == 0:
        print("No objects detected.")
        return

    print(f"\nDetected {len(results.boxes)} object(s) in '{image_path}':\n")
    print(f"{'#':<4} {'Label':<20} {'Confidence':<12} {'Bounding Box'}")
    print("-" * 60)

    for i, box in enumerate(results.boxes):
        cls_id = int(box.cls[0].item())
        label = results.names[cls_id]
        conf  = float(box.conf[0].item())
        bbox  = [int(v) for v in box.xyxy[0].tolist()]
        print(f"{i+1:<4} {label:<20} {conf:<12.2%} {bbox}")

        x1,y1,x2,y2 = bbox
        cv2.rectangle(image_np, (x1,y1), (x2,y2), (0,200,100), 2)
        text = f"{label} {conf:.0%}"
        (tw,th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(image_np, (x1,y1-th-8), (x1+tw+4,y1), (0,200,100), -1)
        cv2.putText(image_np, text, (x1+2,y1-4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255,255,255), 1)

    if save:
        out = "detect_output.jpg"
        cv2.imwrite(out, cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR))
        print(f"\nAnnotated image saved as '{out}'")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="YOLOv8 object detector")
    parser.add_argument("image", help="Path to input image")
    parser.add_argument("--save", action="store_true", help="Save annotated output")
    args = parser.parse_args()
    try:
        detect(args.image, args.save)
    except Exception as exc:
        print(f"Error: {exc}")
        sys.exit(1)