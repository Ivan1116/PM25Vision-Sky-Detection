# Comparison with the reference paper

Reference: Ahmed, T., Das, B., Imran, A. A., Rahman, S., & Uddin, J. (2026). *Air Pollution Level Detection from Sky Images: A YOLO26n-based Deep Learning Framework*. Journal of Image and Graphics, 14(6), 1029–1041. [DOI: 10.18178/joig.14.6.1029-1041](https://doi.org/10.18178/joig.14.6.1029-1041).

## 1. Experimental design

| Item | Reference paper | This project |
|---|---|---|
| Dataset | India and Nepal air-pollution images | PM25Vision street-level images |
| Original records | 12,240 images | 11,219 metadata records |
| After cleaning | 12,114 images | 11,023 records |
| Training/evaluation data | 12,114 images | 10,174 sky candidate images after filtering |
| Sky-region annotation | One dominant-sky box per image, annotated in Roboflow | SegFormer dominant-sky pseudo-boxes |
| Split strategy | 70/20/10; station grouping not specified | Preserve official test split; station-disjoint train/validation |
| Train / validation / test | 70% / 20% / 10% | 5,990 / 1,533 / 2,651 candidate images |
| Task | Six-class dominant-sky object detection | Same task formulation, PM25Vision provided PM2.5 AQI bins |
| Models | YOLO11n, YOLO12n, YOLO26n, RF-DETR, SSDLite, RetinaNet | Same six detector families |
| Training | 50 epochs; reported 640 input and batch 16 | 50 epochs; 640 input except RF-DETR 616; native training implementations |
| Hardware | Tesla T4 | Colab GPUs; final inference benchmark on A100-SXM4-80GB |

## 2. Detection performance

Reported paper values are from Table IV. Project values are from the final common evaluation on the same 2,651 candidate test images for all six detectors. Deltas are percentage points (new minus original).

| Model | Paper mAP@50 | PM25Vision mAP@50 | Delta (pp) | Paper mAP@50–95 | PM25Vision mAP@50–95 | Delta (pp) |
|---|---:|---:|---:|---:|---:|---:|
| YOLO11n | 95.00% | 35.71% | -59.29 | 90.90% | 33.45% | -57.45 |
| YOLO12n | 94.90% | 33.07% | -61.83 | 91.20% | 31.19% | -60.01 |
| YOLO26n | 95.30% | 36.93% | -58.37 | 91.40% | 34.65% | -56.75 |
| RF-DETR | 95.50% | 40.63% | -54.87 | 91.20% | 38.77% | -52.43 |
| SSDLite | 92.00% | 33.59% | -58.41 | 86.30% | 29.46% | -56.84 |
| RetinaNet | 93.00% | 37.80% | -55.20 | 88.30% | 34.76% | -53.54 |

![Reference paper vs. PM25Vision](../results/final/paper_comparison.svg)

| Model | Paper precision | PM25Vision macro precision | Paper F1 | PM25Vision macro F1 | Paper params (M) | PM25Vision params (M) |
|---|---:|---:|---:|---:|---:|---:|
| YOLO11n | 0.955 | 0.326 | 0.915 | 0.385 | 2.58 | 2.606 |
| YOLO12n | 0.968 | 0.317 | 0.923 | 0.359 | 2.56 | 2.584 |
| YOLO26n | 0.967 | 0.371 | 0.919 | 0.400 | 2.51 | 2.536 |
| RF-DETR | 0.959 | 0.325 | 0.947 | 0.410 | 30.10 | 31.872 |
| SSDLite | 0.981 | 0.308 | 0.953 | 0.386 | 3.79 | 2.276 |
| RetinaNet | 0.762 | 0.267 | 0.825 | 0.399 | 32.27 | 32.252 |

Precision/F1 may use different thresholds and class aggregation in the paper; the project values use the common evaluation protocol (confidence 0.25, IoU 0.5, class-macro averaging). See [methodology](METHODOLOGY.md).

## 3. YOLO26n efficiency

| Measure | Paper | PM25Vision |
|---|---:|---:|
| Parameters (M) | 2.51 | 2.536 |
| GFLOPs | 5.8 | 5.38 (approximate) |
| End-to-end latency (ms/image) | 55.41 | 14.70 |
| FPS | 18.05 | 68.05 |

Paper speed values are from Table III; new measurements use a different GPU and implementation. GFLOPs are approximate profiler-supported operation counts in the project and not necessarily the same counting convention. These numbers do not establish an architectural speedup over the reference paper.

## 4. Interpretation

- RF-DETR has the highest mAP@50 in both studies. The reference paper has YOLO26n highest on mAP@50–95; in this project RF-DETR leads both AP measures.
- YOLO26n ranks first among the three YOLO variants on both AP measures in both studies. In this project it has the highest macro precision among all six models.
- In the common PM25Vision benchmark, YOLO26n has 92.0% fewer parameters than RF-DETR and reaches 68.05 vs. 45.28 FPS, with a 3.70 percentage-point mAP@50 gap. YOLO11n is the fastest of the six models.
- Lower scores across all models are consistent with a more challenging transfer setting. Diverse scenes, differences in labels, sky-box pseudo-label noise, candidate filtering and station-disjoint splits are plausible contributors, but their independent effects are not isolated.
- The comparison is not a controlled reproduction on the original dataset. It cannot show that PM25Vision alone caused the performance gap, or that the original paper had data leakage. The pseudo-box evaluation is not independent human-verified localization ground truth. Results are for the selected candidate population.

## 5. Reproducibility

- [Paper comparison CSV](../results/final/paper_comparison.csv)
- [Final common evaluation CSV](../results/final/final_model_comparison.csv)
- [Methodology](METHODOLOGY.md)
- [Reproduction instructions](REPRODUCE.md)
