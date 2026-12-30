
import shutil
from pathlib import Path

SOURCE_DIR = Path("data/rendered_pages")
OUTPUT_DIR = Path("data/selected_diagrams")

# Selected PDF pages containing diagrams
PAGE_RANGES = [
    (5, 5),
    (24, 24), (27, 28), (30, 33), (37, 37),
    (39, 46), (48, 49), (51, 52), (55, 56),
    (97, 97), (99, 100),
    (104, 104), (109, 110), (114, 123),
    (125, 126), (128, 131), (133, 133),
    (135, 149), (152, 160),
    (161, 167), (169, 174), (176, 182),
    (184, 200),
    (201, 210), (214, 217), (219, 224),
    (226, 238), (240, 243), (248, 248),
    (252, 252),
    (261, 262), (271, 272),
    (277, 280), (282, 282), (284, 292),
    (294, 295), (297, 297), (299, 299),
    (302, 311), (313, 315), (317, 324),
    (326, 338), (340, 342), (344, 345),
    (347, 348), (356, 376),
    (393, 393), (396, 400),
    (401, 415), (417, 419),
    (421, 426), (428, 428), (430, 441),
    (443, 444), (447, 462), (464, 480),
    (481, 485), (487, 520),
    (521, 552), (554, 600),
    (601, 620), (625, 631), (633, 655)
]

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

selected_pages = sorted({
    page
    for start, end in PAGE_RANGES
    for page in range(start, end + 1)
})

copied = 0
missing = []

for page_number in selected_pages:

    source = SOURCE_DIR / f"page_{page_number}.png"
    destination = OUTPUT_DIR / f"page_{page_number}.png"

    if source.exists():
        shutil.copy2(source, destination)
        copied += 1
    else:
        missing.append(page_number)

print("\nDiagram extraction completed!")
print("Selected pages:", len(selected_pages))
print("Images copied:", copied)
print("Missing pages:", missing)
print("Output folder:", OUTPUT_DIR)
