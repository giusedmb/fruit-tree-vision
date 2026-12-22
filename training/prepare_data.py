"""Convert the COCO annotations to YOLO segmentation labels and cut the training images into tiles.

    python prepare_data.py --data fruits_part1/train --out yolo_data         (stage 1)
    python prepare_data.py --data fruits_part1/train --out yolo_data_all --all   (stage 2)
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from pycocotools import mask as mask_utils
from ultralytics.data.converter import merge_multi_segment

NAMES = ["orange", "apple", "pear", "lemon"]  # class 0..3 = category_id 1..4
MIN_PIXELS = 8  # skip masks smaller than this
SCALE = 2.5  # training images are enlarged by this factor
TILE = 640  # tile side in pixels
STRIDE = 480  # tiles overlap by 160 pixels


def mask_of(annotation):
    """Decode the RLE mask of an annotation."""
    rle = dict(annotation["segmentation"])
    rle["counts"] = rle["counts"].encode("ascii")
    return mask_utils.decode(rle)


def polygons_of(mask):
    """Return the outline polygons of a mask (a hidden fruit can have several pieces)."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polygons = []
    for c in contours:
        c = c.reshape(-1, 2)
        if len(c) < 3:  # tiny fruit, use its bounding box
            x0, y0, x1, y1 = c[:, 0].min(), c[:, 1].min(), c[:, 0].max() + 1, c[:, 1].max() + 1
            c = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
        polygons.append(c.astype(float).flatten())
    return polygons


def label_line(mask, class_id):
    """Make one label line for a fruit, or None if it is too small."""
    if mask.sum() < MIN_PIXELS:
        return None
    polygons = polygons_of(mask)
    if len(polygons) == 1:
        points = polygons[0].reshape(-1, 2)
    else:  # YOLO wants one polygon per fruit, so join the pieces
        points = np.concatenate(merge_multi_segment(polygons), axis=0)
    height, width = mask.shape
    points = np.clip(points / np.array([width, height]), 0, 1)
    return f"{class_id} " + " ".join(f"{v:.6f}" for v in points.flatten())


def starts(length):
    """Start positions of the tiles along one side (the last tile ends at the border)."""
    xs = list(range(0, length - TILE + 1, STRIDE))
    if xs[-1] + TILE < length:
        xs.append(length - TILE)
    return xs


def save(out, part, name, image, masks):
    """Write an image and its label file (masks is a list of (mask, class_id))."""
    (out / "images" / part).mkdir(parents=True, exist_ok=True)
    (out / "labels" / part).mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / "images" / part / f"{name}.jpg"), image, [cv2.IMWRITE_JPEG_QUALITY, 95])
    lines = [label_line(m, c) for m, c in masks]
    (out / "labels" / part / f"{name}.txt").write_text("\n".join(l for l in lines if l))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True, help="the train folder: images/ and annotations.json")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--all", action="store_true", help="stage 2: cut the validation images into tiles too")
    args = p.parse_args()

    coco = json.loads((args.data / "annotations.json").read_text())
    val_ids = set(json.loads((Path(__file__).resolve().parent / "val_ids.json").read_text()))
    annotations = {im["id"]: [] for im in coco["images"]}
    for a in coco["annotations"]:
        if not a["iscrowd"]:  # iscrowd means fewer than 20 visible pixels, the scorer ignores them
            annotations[a["image_id"]].append(a)

    n_tiles = 0
    for im in coco["images"]:
        image = cv2.imread(str(args.data / "images" / im["file_name"]))
        masks = [(mask_of(a), a["category_id"] - 1) for a in annotations[im["id"]]]
        name = Path(im["file_name"]).stem
        if im["id"] in val_ids:  # validation images are kept whole
            save(args.out, "val", name, image, masks)
            if not args.all:  # with --all they are also used for training
                continue
        image = cv2.resize(image, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_LINEAR)
        height, width = image.shape[:2]
        masks = [(cv2.resize(m, (width, height), interpolation=cv2.INTER_NEAREST), c) for m, c in masks]
        for y in starts(height):
            for x in starts(width):
                tile_masks = [(np.ascontiguousarray(m[y:y + TILE, x:x + TILE]), c) for m, c in masks]
                save(args.out, "train", f"{name}_{x}_{y}", image[y:y + TILE, x:x + TILE], tile_masks)
                n_tiles += 1

    names = "".join(f"  {k}: {n}\n" for k, n in enumerate(NAMES))
    (args.out / "data.yaml").write_text(f"path: {args.out.resolve()}\ntrain: images/train\nval: images/val\nnames:\n{names}")
    print(f"{n_tiles} training tiles and {len(val_ids)} validation images in {args.out}")


if __name__ == "__main__":
    main()
