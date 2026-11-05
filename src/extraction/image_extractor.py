from pathlib import Path
import pymupdf as fitz


def build_output_dir(slide_deck):
    """
    Get the current path of the directory and build a folder in 
    data/lec<num>/extracted_images for the extracted images 
    -> return output path : str,
    """
    current_path = Path(__file__).resolve().parent
    root_path = current_path.parent.parent
    output_path = Path(root_path) / "data" / "extracted_images" / slide_deck

    if output_path.is_dir() == True:
        print(f"Output folder already exist at {str(output_path)}\n")
    else:
        output_path.mkdir(parents = True, exist_ok = True)
        print(f"Output folder created at {str(output_path)}\n")
    return str(output_path)

def extract_image_from_slides(slide_path, custom_image_num = 0, set_custom_num = False, dpi = 200):
    """
    call build_outout_dir() to build output folder, read each slide,
    increase resolution of the images and extract them and save it to the output folder
    -> return list[] of image paths: str  
    """
    deck = Path(slide_path).stem
    output_path = build_output_dir(slide_deck = deck)
    images_path = []
    zoom = dpi / 72
    doc = fitz.open(slide_path)
    for page_num, page in enumerate(doc):
        mat = fitz.Matrix(zoom, zoom)
        pix = page.get_pixmap(matrix = mat)
        image_file = f"{deck}_p{page_num + 1:03d}.png"
        save_path = Path(output_path) / image_file
        pix.save(str(save_path))
        images_path.append(str(save_path))
        if (page_num + 1) % 10 == 0:
            print(f"Slide image {page_num + 1} created at {save_path}")
            print("...")
        if set_custom_num and (page_num + 1) >= custom_image_num:
            break 
    print(f"-------------------- Images extraction for deck {deck} is completed --------------------\n")
    doc.close()
    return images_path

