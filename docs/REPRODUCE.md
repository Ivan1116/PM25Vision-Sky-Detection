# Reproduction guide

The historical Colab notebooks are preserved as executable source snapshots; cell outputs and transient notebook metadata were removed. Notebook 03 is pinned to the verified Ultralytics version, notebook 00 to the recorded Transformers version. The exploratory V2 cells were separated from notebook 03. No full rerun is claimed.

## Dataset preparation (local Windows or Linux)

Download the Kaggle dataset and extract it inside the repository at `dataset/raw/archive/` so the official train/test metadata and image directories exist. The **original local data-preparation and pilot scripts** are now included unchanged in `scripts/`. Run from the repository root:

```bash
python scripts/01_dataset_validation.py
python scripts/02_clean_dataset.py
python scripts/03_split_dataset.py
python scripts/04_package_colab.py
```

The first four scripts use paths relative to the repository root. Expected cleaned count: 11,023; expected split sizes: 6,507 / 1,613 / 2,903. The optional pilot scripts (`05_sky_annotation_pilot.py` and `06_pilot_contact_sheet.py`) preserve their original absolute Windows paths under `C:\PM25Vision`; adjust those paths if your project lives elsewhere. Pilot image sheets and local validation reports contain dataset-derived material and are ignored by Git.

Alternatively, to build the Colab input directly from the recorded split membership, use the separate helper:

```bash
python scripts/rebuild_colab_input.py --raw-root /path/to/archive --output PM25Vision_Colab.zip
```

This helper reconstructs the input using recorded image IDs and source filenames; it does not re-derive the initial duplicate-removal policy. It validates label ambiguity, image hashes and station overlap. If the official archive differs, it stops instead of substituting images. The six original scripts have been syntax-checked but were not rerun with the full dataset in this packaging environment.

Put the resulting ZIP at `MyDrive/PM25Vision/PM25Vision_Colab.zip` in Google Drive. The notebooks mount this folder. Run `00_Sky_Annotation.ipynb` on Colab GPU to generate `PM25Vision_YOLO26_candidate.zip`. Confirm 5,990 / 1,533 / 2,651 images. The original SegFormer checkpoint revision is recorded in `configs/annotation_config.json`; upstream model changes may affect regeneration.

## Train

Run notebooks 01–06 individually. Use a GPU and retain the resulting `runs/*` directories in Drive. The notebooks use checkpoint/resume logic. If reproducing fresh runs, use an empty results folder (or change run names consistently); do not overwrite original checkpoints. RF-DETR builds a COCO copy from the candidate YOLO labels. RetinaNet stable training can resume from its staged checkpoint; run until 50 epochs.

## Evaluate

Run notebook 07 after all six best checkpoints exist. It exports predictions, evaluates the six classes under a unified metric protocol, verifies YOLO validation-mode exports, then benchmarks complexity and latency. The final table is `final_model_comparison.csv`. Older predict-mode outputs are retained under archive and must not be substituted for final YOLO metrics.

The provided environment was Colab Python 3.13.18 with CUDA Torch 2.14.1+cu130 during the final benchmark. Install a compatible torch/torchvision build and the versions in `requirements-colab.txt`; other unpinned packages were supplied by the Colab environment, not fully locked. Exact reproduction may depend on GPU/runtime versions.

There are no data archives or weights in Git. Keep them in your own authorized storage. Do not publish Kaggle credentials, access tokens, raw imagery, location metadata, or third-party assets without reviewing rights and permissions.
