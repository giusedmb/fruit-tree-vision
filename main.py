"""Part 1: find the fruits in each image with a fine-tuned YOLO segmentation model.

    python main.py detect --input <input folder> --output <predictions file> --device cuda
"""

import argparse
import json
import os
import time
from pathlib import Path

# No internet and we can only write to /tmp, so set these before importing Ultralytics
os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/yolo_config")
os.environ.setdefault("YOLO_OFFLINE", "1")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import numpy as np
import torch
from pycocotools import mask as mask_utils
from ultralytics import YOLO

WEIGHTS = Path(__file__).resolve().parent / "weights" / "best.pt"  # the last weights of stage 2, see README.md
SIZES = [3616, 3200, 2880, 2240]  # biggest to smallest, multiples of 32. Training tiles come from images enlarged x2.5 (3200 px wide)
# 2240 is the size of our first submission, which ran fine on the 6 GB test GPU
TIME_LIMIT = 17 * 60  # seconds, the limit is 20 minutes so we keep 3 free
MAX_DETS = 300  # the scorer keeps at most 300 detections per image


def to_rle(mask):
    rle = mask_utils.encode(np.asfortranarray(mask.astype(np.uint8)))
    rle["counts"] = rle["counts"].decode("ascii")
    return rle


def detect(model, image_path, device, imgsz):
    """Run the model on one image and return COCO-style detections."""
    result = model.predict(str(image_path), imgsz=imgsz, conf=0.001, max_det=MAX_DETS,
                           retina_masks=True, device=device, verbose=False)[0]  # retina_masks: masks at full image size
    if result.masks is None:
        return []
    masks = result.masks.data.cpu().numpy() > 0.5
    classes = result.boxes.cls.cpu().numpy().astype(int) + 1  # model classes start at 0, the scorer starts at 1
    scores = result.boxes.conf.cpu().numpy()
    return [{"category_id": int(c), "score": float(s), "segmentation": to_rle(m)}
            for m, c, s in zip(masks, classes, scores)]


def detect_safely(model, image_path, device, level):
    """Like detect, but never stops the program. Returns the detections and the index in SIZES that worked."""
    for k in range(level, len(SIZES)):  # this size, then the smaller ones
        try:
            return detect(model, image_path, device, SIZES[k]), k
        except Exception as error:  # usually out of GPU memory
            print(f"  size {SIZES[k]} failed ({type(error).__name__}), trying a smaller one", flush=True)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    try:  # last chance: the smallest size on the CPU, slow but with much more memory
        return detect(model, image_path, "cpu", SIZES[-1]), len(SIZES) - 1
    except Exception as error:
        print(f"  skipped, the CPU failed too ({type(error).__name__})", flush=True)
        return [], len(SIZES) - 1


def main():
    start = time.time()
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=["detect"])
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    args = parser.parse_args()

    device = 0 if args.device == "cuda" else "cpu"
    model = YOLO(str(WEIGHTS))
    images = json.loads((args.input / "images.json").read_text())["images"]
    level = 0  # index in SIZES
    results = []
    for k, image in enumerate(images, 1):
        if time.time() - start > TIME_LIMIT:  # better to write what we have than to be stopped with nothing
            print(f"Out of time, {len(images) - k + 1} images left without detections", flush=True)
            break
        print(f"Image {k}/{len(images)}: {image['file_name']} (size {SIZES[level]})", flush=True)
        path = args.input / "images" / image["file_name"]
        image_start = time.time()
        found, level = detect_safely(model, path, device, level)  # if a size fails, the next images use the smaller one
        for r in found:
            results.append({"image_id": image["id"], **r})
        # if we would run out of time at this speed, use a smaller size
        too_slow = time.time() - start + (len(images) - k) * (time.time() - image_start) > TIME_LIMIT
        if k > 2 and too_slow:
            level = min(level + 1, len(SIZES) - 1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results))
    print(f"{len(results)} detections written to {args.output}")


if __name__ == "__main__":
    main()
