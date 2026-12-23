
import csv
import zipfile

from pathlib import Path
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "dataset" / "processed"

OUTPUT = ROOT / "PM25Vision_Colab.zip"
TEMP = ROOT / "PM25Vision_Colab.zip.tmp"

records = []

for split in ["train", "val", "test"]:

    with open(
        DATA / f"{split}.csv",
        encoding="utf-8-sig"
    ) as f:

        records.extend(csv.DictReader(f))

paths = [row["image_path"] for row in records]

assert len(paths) == len(set(paths))

print("Total images to package:", len(paths))

with zipfile.ZipFile(
    TEMP,
    "w",
    compression=zipfile.ZIP_STORED,
    allowZip64=True
) as z:

    for relative_path in tqdm(
        paths,
        desc="Packaging images"
    ):

        source = ROOT / relative_path

        if not source.is_file():
            raise FileNotFoundError(source)

        z.write(
            source,
            arcname=relative_path
        )

    for split in ["train", "val", "test"]:

        path = DATA / f"{split}.csv"

        z.write(
            path,
            arcname=path.relative_to(ROOT).as_posix()
        )

    settings = ROOT / "results" / "split_settings.json"

    z.write(
        settings,
        arcname=settings.relative_to(ROOT).as_posix()
    )

print("Verifying ZIP archive...")

with zipfile.ZipFile(TEMP, "r") as z:

    error = z.testzip()

    if error is not None:
        raise RuntimeError(
            f"Corrupted archive entry: {error}"
        )

    assert len(z.namelist()) == len(paths) + 4

TEMP.replace(OUTPUT)

size_mb = OUTPUT.stat().st_size / 1024**2

print("Archive:", OUTPUT)
print("Size:", round(size_mb, 2), "MB")
print("Images:", len(paths))
print("Packaging completed successfully!")
