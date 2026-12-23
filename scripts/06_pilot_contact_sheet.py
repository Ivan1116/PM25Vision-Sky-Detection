from pathlib import Path
from PIL import Image, ImageOps, ImageDraw

root = Path(r"C:\PM25Vision\results\sky_pilot")
previews = root / "previews"
output = root / "contact_sheets"
output.mkdir(exist_ok=True)

for class_id in range(6):

    files = sorted(
        previews.glob(f"*_class{class_id}_*.jpg")
    )

    sheet = Image.new("RGB", (1500, 720), "#202020")
    draw = ImageDraw.Draw(sheet)

    for i, path in enumerate(files):

        with Image.open(path) as img:
            image = ImageOps.contain(img, (290, 320))

        x = (i % 5) * 300
        y = (i // 5) * 360

        sheet.paste(
            image,
            (x + (300 - image.width) // 2, y + 25)
        )

        draw.text(
            (x + 10, y + 5),
            f"Class {class_id} | Sample {i + 1}",
            fill="white"
        )

    sheet.save(output / f"class_{class_id}.jpg")

print("Contact sheets saved to:", output)