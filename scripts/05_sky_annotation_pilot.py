import csv
import random
from pathlib import Path
from collections import Counter

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps, ImageDraw
from transformers import (
    AutoImageProcessor,
    SegformerForSemanticSegmentation
)
from tqdm import tqdm

ROOT = Path(r"C:\PM25Vision")
MANIFEST = ROOT / "dataset/processed/train.csv"
OUTPUT = ROOT / "results/sky_pilot"
PREVIEWS = OUTPUT / "previews"

PREVIEWS.mkdir(parents=True, exist_ok=True)

random.seed(42)

with open(MANIFEST, encoding="utf-8-sig") as f:
    rows = list(csv.DictReader(f))

samples = []

for class_id in range(6):
    group = [
        row for row in rows
        if int(row["class_id"]) == class_id
    ]
    samples.extend(random.sample(group, 10))

print("Pilot images:", len(samples))
print("Loading SegFormer...")

model_name = "nvidia/segformer-b0-finetuned-ade-512-512"

processor = AutoImageProcessor.from_pretrained(
    model_name,
    use_fast=False
)

model = SegformerForSemanticSegmentation.from_pretrained(
    model_name
)

model.eval()

sky_id = next(
    int(k)
    for k, v in model.config.id2label.items()
    if v.lower() == "sky"
)

print("Sky class ID:", sky_id)

results = []

for index, row in enumerate(tqdm(samples)):

    path = ROOT / row["image_path"]
    class_id = int(row["class_id"])

    status = "NO_SKY"
    sky_ratio = 0.0
    box = ""

    try:
        with Image.open(path) as img:
            image = ImageOps.exif_transpose(img).convert("RGB")

        width, height = image.size

        inputs = processor(
            images=image,
            return_tensors="pt"
        )

        with torch.inference_mode():
            logits = model(**inputs).logits

        logits = torch.nn.functional.interpolate(
            logits,
            size=(height, width),
            mode="bilinear",
            align_corners=False
        )

        mask = (
            logits.argmax(dim=1)[0].numpy() == sky_id
        ).astype(np.uint8)

        count, labels, stats, centers = (
            cv2.connectedComponentsWithStats(
                mask, connectivity=8
            )
        )

        preview = image.copy()
        draw = ImageDraw.Draw(preview)

        if count > 1:

            largest = 1 + np.argmax(stats[1:, 4])

            x, y, w, h, area = map(
                int, stats[largest]
            )

            sky_ratio = area / (width * height)
            box_fill = area / (w * h)

            if sky_ratio >= 0.02 and box_fill >= 0.35:
                status = "CANDIDATE"
                color = "lime"
            else:
                status = "REVIEW"
                color = "orange"

            box = f"{x},{y},{x+w-1},{y+h-1}"

            draw.rectangle(
                (x, y, x+w-1, y+h-1),
                outline=color,
                width=max(2, width // 200)
            )

        draw.rectangle(
            (0, 0, min(width, 300), 24),
            fill="black"
        )

        draw.text(
            (5, 5),
            f"Class {class_id} | {status}",
            fill="white"
        )

        preview.save(
            PREVIEWS /
            f"{index:03d}_class{class_id}_{path.stem}.jpg"
        )

    except Exception as e:
        status = "ERROR"
        print(path, e)

    results.append({
        "Class": class_id,
        "Image": str(path),
        "Status": status,
        "Sky_Area_Ratio": round(sky_ratio, 4),
        "Bounding_Box": box
    })

report = OUTPUT / "annotation_report.csv"

with open(
    report, "w", newline="", encoding="utf-8-sig"
) as f:

    writer = csv.DictWriter(
        f, fieldnames=results[0].keys()
    )

    writer.writeheader()
    writer.writerows(results)

print("\n========== Pilot Results ==========")
print("Total images:", len(results))

for status, count in Counter(
    r["Status"] for r in results
).items():

    print(f"{status}: {count}")

print("Report:", report)
print("Completed!")