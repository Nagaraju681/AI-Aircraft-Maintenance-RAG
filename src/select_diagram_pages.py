
import os
import pymupdf
from PIL import Image, ImageDraw, ImageEnhance, ImageOps

PDF_PATH = "data/amtg_handbook.pdf"
OUTPUT_DIR = "data/diagram_review_fixed"

os.makedirs(OUTPUT_DIR, exist_ok=True)

doc = pymupdf.open(PDF_PATH)

pages_per_sheet = 20
thumb_width = 220
thumb_height = 280

for start in range(0, len(doc), pages_per_sheet):

    sheet = Image.new("RGB", (1100, 1500), "white")
    draw = ImageDraw.Draw(sheet)

    for index in range(min(pages_per_sheet, len(doc) - start)):

        page_number = start + index + 1
        page = doc[start + index]

        pix = page.get_pixmap(
            matrix=pymupdf.Matrix(0.6, 0.6),
            colorspace=pymupdf.csRGB,
            alpha=False
        )

        img = Image.frombytes(
            "RGB",
            (pix.width, pix.height),
            pix.samples
        )

        img = ImageOps.autocontrast(img)
        img = ImageEnhance.Brightness(img).enhance(1.4)
        img.thumbnail((thumb_width, thumb_height))

        x = (index % 4) * 275
        y = (index // 4) * 300

        sheet.paste(img, (x + 10, y + 20))

        draw.text(
            (x + 10, y + 3),
            f"PDF Page: {page_number}",
            fill="black"
        )

    end = min(start + pages_per_sheet, len(doc))
    filename = f"sheet_{start + 1}_to_{end}.jpg"

    sheet.save(
        os.path.join(OUTPUT_DIR, filename),
        quality=95
    )

    print("Created:", filename)

doc.close()

print("Fixed contact sheets created successfully!")
