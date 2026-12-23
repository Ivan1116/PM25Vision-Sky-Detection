# PM25Vision Sky Detection

**A comparative study of six object detectors for image-based PM2.5 AQI-level estimation**

This research project reimplements the dominant-sky-region detection approach in Ahmed et al. (2026) on the PM25Vision dataset. It is a method transfer to a different dataset, not an exact replication of the original reported scores.

中文：將原論文的天空區域偵測及六類空氣污染等級方法應用到 PM25Vision，並比較 YOLO11n、YOLO12n、YOLO26n、RF-DETR Base、MobileNetV3-SSDLite 與 RetinaNet 的準確度及運算效率。

## Research workflow

1. Download PM25Vision and validate image/metadata integrity.
2. Remove exact duplicates and quarantine inconsistent labels; split by monitoring station to avoid leakage.
3. Use SegFormer to generate dominant sky-region pseudo-bounding boxes and select the V1 candidate dataset.
4. Train each detector for 50 epochs using its native implementation.
5. Evaluate all six models on the same 2,651-image held-out candidate test set.
6. Measure single-image inference on 200 fixed test images with identical hardware and warm-up.

## Dataset

- Source: [PM25Vision: Global images with PM2.5 labels](https://www.kaggle.com/datasets/deadcardassian/pm25vision)
- Original: 11,219 metadata records. After cleaning: 11,023 records.
- Candidate V1: 10,174 images, each with one sky box.

| Stage | Train | Validation | Test | Total |
|---|---:|---:|---:|---:|
| Cleaned station-group split | 6,507 | 1,613 | 2,903 | 11,023 |
| Candidate V1 | 5,990 | 1,533 | 2,651 | 10,174 |

Six classes follow the dataset's provided PM2.5 AQI bins: Good, Moderate, Unhealthy for Sensitive Groups, Unhealthy, Very Unhealthy, Severe. This does not estimate instantaneous PM2.5 mass concentration from a camera.

## Final results

| Model | Params (M) | Precision | Recall | Macro F1 | mAP@0.50 | mAP@0.50:0.95 | GFLOPs* | Latency (ms) | FPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| YOLO11n | 2.606 | 0.3263 | 0.4955 | 0.3849 | 0.3571 | 0.3345 | 6.44 | 13.17 | 75.95 |
| YOLO12n | 2.584 | 0.3165 | 0.4826 | 0.3587 | 0.3307 | 0.3119 | 7.38 | 17.85 | 56.04 |
| YOLO26n | 2.536 | 0.3705 | 0.4556 | 0.4001 | 0.3693 | 0.3465 | 5.38 | 14.70 | 68.05 |
| RF-DETR | 31.872 | 0.3255 | 0.6647 | 0.4098 | 0.4063 | 0.3877 | 92.43 | 22.09 | 45.28 |
| SSDLite | 2.276 | 0.3079 | 0.5874 | 0.3861 | 0.3359 | 0.2946 | 3.31 | 26.01 | 38.44 |
| RetinaNet | 32.252 | 0.2675 | 0.8068 | 0.3991 | 0.3780 | 0.3476 | 163.89 | 31.97 | 31.28 |


*GFLOPs are approximate supported-operation counts from PyTorch Profiler. Parameters are counted from the loaded models before inference-side optimization. Latency includes preprocessing, native inference/postprocessing and transfer of predictions to CPU; disk read is excluded. Benchmark: NVIDIA A100-SXM4-80GB, batch 1, FP32, 30 warm-up calls, 200 sampled images (seed 42). RF-DETR uses 616×616 input; other models use 640×640. Native postprocessing/optimization differs, so latency is implementation-specific.

RF-DETR had the best mAP; YOLO26n reached the highest precision and the best mAP among the three YOLO variants, with about 92% fewer parameters than RF-DETR. YOLO11n was fastest in this benchmark.
 
![Accuracy-latency trade-off](results/final/accuracy_latency.svg)

## Reproduce the experiments

The original six local validation, cleaning, splitting, packaging and pilot annotation scripts are included in [scripts/](scripts/). See [reproduction instructions](docs/REPRODUCE.md), [methodology and limitations](docs/METHODOLOGY.md), and [results guide](results/README.md).

| Notebook | Purpose |
|---|---|
| [00 Sky Annotation](notebooks/00_Sky_Annotation.ipynb) | Candidate V1 pseudo-labels and YOLO export |
| [01 YOLO11n](notebooks/01_YOLO11n_Training.ipynb) | Train and test |
| [02 YOLO12n](notebooks/02_YOLO12n_Training.ipynb) | Train and test |
| [03 YOLO26n](notebooks/03_YOLO26n_Training.ipynb) | Main V1 train and test |
| [04 RF-DETR](notebooks/04_RFDETR_Base_Training.ipynb) | COCO conversion, train and test |
| [05 SSDLite](notebooks/05_MobileNetV3_SSDLite_Training.ipynb) | Train and test |
| [06 RetinaNet](notebooks/06_RetinaNet_Training.ipynb) | Stable training and test |
| [07 Final evaluation](notebooks/07_Final_Evaluation.ipynb) | Common evaluation and benchmark |

[Final CSV](results/final/final_model_comparison.csv) · [Benchmark CSV](results/final/model_benchmark.csv) · [Annotation distribution](results/final/annotation_distribution.csv)

The archived notebooks and runs are exploratory, incomplete, or earlier evaluation outputs. Do not mix them with the official six-detector table.

## Data and model availability

The raw images, original metadata (including locations), full annotation report, checkpoints, prediction tensors and large ZIP files are kept outside Git. Obtain the dataset from its publisher under its applicable terms, and generate the artifacts with the notebooks. A split-membership list containing only identifiers and research-selected split/status is included to support reproducibility. No source images or private Drive links are redistributed here. Third-party datasets, tools and weights remain governed by their own licenses; no new license is assigned to them by this repository.

## Reference

Ahmed et al., *Air Pollution Level Detection from Sky Images: A YOLO26n-based Deep Learning Framework*, Journal of Image and Graphics, 14(6), 2026, pp. 1029–1041. [DOI: 10.18178/joig.14.6.1029-1041](https://doi.org/10.18178/joig.14.6.1029-1041).

## Comparison with the Original Paper

[Full paper comparison and analysis](docs/PAPER_COMPARISON.md)
