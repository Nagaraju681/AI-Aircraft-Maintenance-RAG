
import pymupdf
import os

PDF_PATH = "data/amtg_handbook.pdf"
OUTPUT_DIR = "data/rendered_pages"

os.makedirs(OUTPUT_DIR, exist_ok=True)

doc = pymupdf.open(PDF_PATH)

# Render pages at readable quality
zoom = 2
matrix = pymupdf.Matrix(zoom, zoom)

for page_number, page in enumerate(doc, start=1):
    pix = page.get_pixmap(
        matrix=matrix,
        colorspace=pymupdf.csRGB,
        alpha=False
    )

    output_path = os.path.join(
        OUTPUT_DIR,
        f"page_{page_number}.png"
    )

    pix.save(output_path)

    if page_number % 50 == 0:
        print(f"Rendered {page_number} pages")

doc.close()

print("PDF rendering completed!")
print("Total pages rendered:", page_number)
print("Saved in:", OUTPUT_DIR)
