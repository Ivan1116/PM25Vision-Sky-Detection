# Method and experimental limitations

## Data processing
- Official source: 11,219 metadata records (8,298 train; 2,921 test). The original physical-image validation found duplicate image IDs and MD5 hashes.
- 196 records excluded: 185 label conflicts quarantined, 10 within-split duplicate records, 1 cross-split duplicate record. 11,023 retained.
- Station-group split using the official test set (train 6,507 / validation 1,613 / test 2,903); station ID, image ID and MD5 overlap checks all passed.
- SegFormer-B0 ADE20K sky class 2, dominant connected component. Sky area ratio >= 0.02 and box fill >= 0.50 used for candidate quality filtering. A total of 836 review cases and 13 no-sky cases excluded from V1, leaving 10,174 images.
- The sky boxes are pseudo-labels, not an independently manually annotated ground truth. Filtering also changes the evaluation population; results apply to candidate images, not all PM25Vision images.

## Models and training
All six trained on the same candidate V1 data for 50 epochs with best checkpoint selection based on validation. YOLO uses 640, batch 16, pretrained weights, optimizer auto and AMP. RF-DETR Base uses 616 (nearest valid configuration), batch 8 and gradient accumulation 2, learning rates 1e-4 / encoder 1.5e-4. SSDLite uses 640 input with a seven-class internal head (background + six classes); RetinaNet uses six foreground classes at 640. Its initial unstable run is archived; the official stable run used a lower 1e-4 learning rate, bfloat16 AMP and gradient clipping. The original training implementation settings are in the notebooks and model-specific run files.

## Evaluation
The six detectors share the 2,651-image V1 candidate test split. Precision and recall are macro-averaged across six classes with confidence >= 0.25 and IoU >= 0.50. Macro-F1 averages classwise F1, not the harmonic mean of macro precision and recall. mAP uses the saved detections (confidence floor 0.001, max 100 detections/image) and COCO-style IoU thresholds. YOLO validation-mode prediction export avoids the earlier predict-mode discrepancy. RF-DETR extra non-target class 6 predictions are removed; class order was verified. SSDLite foreground labels are mapped from 1–6 to 0–5. Raw native test files have differing threshold choices and F1 aggregation; the final table is the common evaluation.

Speed: same 200-image subset, batch 1, FP32, 30 warm-ups, A100-SXM4-80GB, CUDA synchronization. Disk IO excluded. Native preprocessing and postprocessing are not identical between models. Repeated deprecated-argument warnings in YOLO and RF-DETR's unoptimized inference path may influence wall-clock time. Model parameters were measured before inference fusion; GFLOPs from PyTorch Profiler estimate supported operators only and are not an exhaustive hardware operation count.

## Comparison with the reference paper
The original task and six model families are retained, but this is a transfer to a different image dataset, station-based split and SegFormer pseudo-annotations, with adjusted implementations/resolution for some detectors. Do not claim identical reproduction or direct comparability of raw numerical scores. Possible reasons for lower measured AP include diverse scenes, annotation uncertainty, class imbalance, and reduced location leakage, but the experiments do not quantify each effect. No public-health use is established.
