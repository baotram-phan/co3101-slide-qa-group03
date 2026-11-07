from pathlib import Path
from src.extraction.image_extractor import extract_image_from_slides
import shutil
import unittest

class TestImageExtractor(unittest.TestCase):
    def setUp(self):
        self.root_path = Path(__file__).resolve().parent.parent
        self.data_source = self.root_path / "data" / "raw" / "lec10.pdf"
        self.deck_name = self.data_source.stem
        self.out_dir = self.root_path / "data" / "extracted_images" / self.deck_name
    def test_extract_image_from_slides(self):
        image_paths = extract_image_from_slides(self.data_source, 3, True)
        self.assertEqual(len(image_paths), 3, f"Expected 3 images, got {len(image_paths)}")
        for idx, image_path in enumerate(image_paths):
            self.assertTrue(Path(image_path).is_file(), f"Image {idx} not found at {image_path}")

        self.assertTrue(image_paths[0].endswith(f"{self.deck_name}_p001.png"))
        self.assertTrue(image_paths[1].endswith(f"{self.deck_name}_p002.png"))
        self.assertTrue(image_paths[2].endswith(f"{self.deck_name}_p003.png"))

    def tearDown(self):
        if self.out_dir.exists():
            shutil.rmtree(self.out_dir)

if __name__ == "__main__":
    unittest.main()
        
