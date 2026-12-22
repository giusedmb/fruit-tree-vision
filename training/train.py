"""Fine-tune YOLO26m-seg on the fruit tiles in two stages. Run prepare_data.py first.

    python train.py --data yolo_data/data.yaml --stage 1
    python train.py --data yolo_data_all/data.yaml --stage 2
"""

import argparse
from pathlib import Path

from ultralytics import YOLO

p = argparse.ArgumentParser()
p.add_argument("--data", required=True, help="the data.yaml written by prepare_data.py")
p.add_argument("--stage", type=int, choices=[1, 2], default=1)
p.add_argument("--start", default="runs/stage1/weights/best.pt", help="stage 2 starts from the weights of stage 1")
args = p.parse_args()

if args.stage == 1:
    # 120 epochs from the COCO weights on the 160 training images. With 5600 tiles the
    # optimizer "auto" of Ultralytics picks MuSGD with learning rate 0.01
    model = YOLO("yolo26m-seg.pt")
    settings = dict(epochs=120, patience=50, close_mosaic=15)
else:
    # 20 more epochs on all 200 images, with a 5 times lower learning rate. The validation
    # images are now in training, so we keep the last weights (runs/stage2/weights/last.pt)
    model = YOLO(args.start)
    settings = dict(epochs=20, patience=100, close_mosaic=5, optimizer="MuSGD", lr0=0.002, warmup_epochs=1)

model.train(data=args.data, imgsz=640, batch=16, cos_lr=True,
            fliplr=0.5, degrees=5, scale=0.4, translate=0.1,
            hsv_h=0.01, hsv_s=0.5, hsv_v=0.4,  # small hue change, colour tells the species
            mosaic=1.0, workers=4, seed=0, cache=True, project=str(Path("runs").resolve()),
            name=f"stage{args.stage}", exist_ok=True, **settings)
