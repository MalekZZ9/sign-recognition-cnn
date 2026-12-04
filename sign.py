from pathlib import Path

from PIL import Image
import numpy as np

"""
 __file__ points to sign.py
 .resolve() gives its full path
 .parent takes us to the folder containing it.
"""
program_folder = Path(__file__).resolve().parent 
image_path = program_folder.parent / "TrainingImages" / "0_0.png"

# image_path.stem gets the filename without .png
file_stem = image_path.stem
class_text = file_stem.split("_", 1)[0]
expected_class = int(class_text)
print("Expected class:", expected_class)

# The with block closes the image automatically after we read it.
with Image.open(image_path) as image:
    gray_image = image.convert("L") # converting the image to grayscale, giving each pixel one brightness from 0 to 255
    gray_pixels = np.array(gray_image) #turning those brightness values into a grid of numbers
    binary_image = (gray_pixels < 128).astype(np.uint8) 
    
print("Binary image shape:", binary_image.shape)
print("Pixel values:", np.unique(binary_image))
print("Top-left binary pixel:", binary_image[0, 0])