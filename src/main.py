from extraction.image_extractor import extract_image_from_slides
from pathlib import Path

slide_decks = ["lec4.pdf", "lec8.pdf", "lec10.pdf"]
root_path = Path(__file__).resolve().parent.parent

for deck in slide_decks:
    slide_path = root_path / "data" / "raw" / deck
    images_path = extract_image_from_slides(slide_path = str(slide_path), custom_image_num = 50, set_custom_num = True)