# Fruit Tree Vision

Instance segmentation of fruits on trees. For every visible orange, apple, pear and lemon in an image, the program returns a pixel mask, the species and a confidence score.

Final project (Part 1) of the Computer Vision course at the Universidad de Málaga, 2026/27.

**Hidden test set: mask AP 0.467, 3rd of 18 groups.**

![One tree per species: photo, annotations and model output](docs/trees.jpg)

*Top: validation photos. Middle: annotations. Bottom: masks of the stage 1 model with score ≥ 0.3. Colours only separate one fruit from another.*

## Results

The course staff ran the code on 200 hidden images of trees that are not in the training set, on an RTX 2060 with 6 GB. The metric is the COCO mask AP@[.50:.95].

| AP | AP50 | AP75 | AP small | AP medium | AP large | Species accuracy | Total time |
|---|---|---|---|---|---|---|---|
| **0.467** | 0.730 | 0.471 | 0.392 | 0.934 | 0.991 | 0.997 | 250 s |

| | Orange | Apple | Pear | Lemon |
|---|---|---|---|---|
| AP | 0.441 | 0.553 | 0.436 | 0.439 |

Medium and large fruits are almost solved. The difficulty is in the small ones: 87% of the training fruits are smaller than 32 × 32 pixels, and most are partly hidden by leaves.

## How it works

The model is YOLO26m-seg, fine-tuned on 200 synthetic images. What made the difference was the scale of the images, not the choice of network.

**1. Large input, for precise masks.** YOLO builds its masks at a quarter of the input size. On a fruit of 13 × 13 pixels, one wrong pixel on the border already costs a lot of IoU. In our tests, even perfect masks stored at a quarter of the image size reach only 0.27 AP. We run the network at 3616 pixels, where one mask pixel covers about 1.4 image pixels.

![A small fruit with its mask at two input sizes](docs/resolution.png)

*Simulation on a true mask: what is left of it at an input of 1280 and of 3616 pixels.*

**2. Training on tiles.** Whole images at 3616 pixels do not fit on a training GPU. Each image is enlarged 2.5 times and cut into overlapping 640 × 640 tiles, so the network sees fruits at almost the same scale as at test time.

![An enlarged image cut into tiles](docs/tiles.jpg)

**3. Whole image at test time.** Predicting on tiles was worse, because fruits on the tile borders are cut and found twice.

**4. Two training stages.** Stage 1 trains for 120 epochs on 160 images and is validated on the other 40. Stage 2 adds 20 epochs on all 200 images with a lower learning rate, and gives the final weights.

## What we tried

AP on the 40 validation images.

| Model | AP |
|---|---|
| EoMT on DINOv2 | 0.225 |
| YOLO boxes with SAM 2.1 masks | 0.24 to 0.29 |
| Mask R-CNN | 0.309 |
| YOLO26m-seg, whole images at 1280, used at 1920 | 0.358 |
| Tiles of the image ×1.5, used at 2240 | 0.405 |
| Tiles ×1.5 with the larger YOLO26l-seg, used at 2560 | 0.411 |
| Tiles ×2, used at 2880 | 0.415 |
| **Tiles ×2.5, used at 3616 (stage 1)** | **0.449** |
| Tiles ×3, used at 3840 | 0.449, no gain and slower |

The final stage 2 weights have no fair validation score, because the validation images are part of their training. Their real score is the one on the test set.

## Usage

Python 3.12 is recommended.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The trained weights are in `weights/best.pt`. To detect the fruits in a folder of images:

```bash
python main.py detect --input <folder> --output predictions.json --device cuda
```

Use `--device cpu` without an NVIDIA GPU (much slower). The input folder needs this structure:

```
<folder>/
  images/        the photos
  images.json    {"images": [{"id": 1, "file_name": "img_000001.jpg"}, ...]}
```

The output is a list of COCO detections (`image_id`, `category_id`, `score` and an RLE `segmentation`). Categories are 1 orange, 2 apple, 3 pear, 4 lemon.

The course limit was 20 minutes for all the images, so `main.py` moves to a smaller input size if it runs late or out of GPU memory.

## Training

The dataset belongs to the course and is not included. With `fruits_part1/` in this folder:

```bash
# Stage 1
python training/prepare_data.py --data fruits_part1/train --out yolo_data
python training/train.py --data yolo_data/data.yaml --stage 1

# Stage 2
python training/prepare_data.py --data fruits_part1/train --out yolo_data_all --all
python training/train.py --data yolo_data_all/data.yaml --stage 2
cp runs/stage2/weights/last.pt weights/best.pt
```

To score the predictions, use `evaluate.py` from the starter kit in the [course repository](https://github.com/jotaraul/uma_cv_2027). The ids of the validation images are in `training/val_ids.txt`.

## Use of AI

We used generative AI (Claude) to help discuss ideas, write and refine the code, and prepare the documentation. We ran the trainings and the tests ourselves.

## Credits

The task, the images and the evaluation script come from the Computer Vision course of the Universidad de Málaga. The model is built on [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) and its COCO weights, released under AGPL-3.0.
