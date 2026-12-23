# Results guide

- `final/final_model_comparison.csv`: authoritative six-model comparison, including corrected validation-mode YOLO metrics and benchmark.
- `final/final_detection_metrics.csv`: authoritative detection metrics.
- `final/model_benchmark.csv`: params, approximate FLOPs, latency, standard deviation, and FPS.
- `final/benchmark_images.csv`: exact 200 sampled image filenames.
- `final/yolo_validation_check.csv`: corrected YOLO evaluation and native comparison.
- `final/annotation_distribution.csv`: aggregated counts by split, class, and pseudo-annotation status.
- `training/`: original native training history, config, native test and available diagnostic plots, which use framework-specific metric conventions.
- `../archive/results/predict_mode/`: preliminary predict-mode metrics; YOLO per-class metrics here are not final validation-mode metrics.
- `../archive/results/`: exploratory baselines and incomplete/failed runs (not part of the main comparison).

Do not compare native F1 against the macro-F1 column without considering thresholds and averaging.
