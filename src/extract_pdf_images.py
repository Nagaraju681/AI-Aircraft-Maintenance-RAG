
import pymupdf
import os

PDF_PATH = "data/amtg_handbook.pdf"
OUTPUT_DIR = "data/aircraft_images_fixed"

os.makedirs(OUTPUT_DIR, exist_ok=True)

doc = pymupdf.open(PDF_PATH)
image_count = 0
skipped_count = 0

print("Starting corrected image extraction...")

for page_number, page in enumerate(doc, start=1):

    for image_index, info in enumerate(page.get_images(full=True), start=1):
        xref = info[0]
        smask = info[1]

        try:
            base_image = pymupdf.Pixmap(doc, xref)

            # Combine image with its transparency mask
            if smask:
                mask_image = pymupdf.Pixmap(doc, smask)
                pix = pymupdf.Pixmap(base_image, mask_image)
            else:
                pix = base_image

            # Convert to RGB when required
            if pix.n - pix.alpha > 3:
                pix = pymupdf.Pixmap(pymupdf.csRGB, pix)

            filename = f"page_{page_number}_image_{image_index}.png"
            output_path = os.path.join(OUTPUT_DIR, filename)

            pix.save(output_path)
            image_count += 1

        except Exception as e:
            skipped_count += 1
            print(f"Skipped page {page_number}, image {image_index}: {e}")

    if page_number % 50 == 0:
        print(f"Processed {page_number} pages...")

doc.close()

print("\nExtraction completed!")
print("Images extracted:", image_count)
print("Images skipped:", skipped_count)
print("Images saved in:", OUTPUT_DIR)
