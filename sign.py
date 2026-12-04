from pathlib import Path

from PIL import Image
import numpy as np


def load_sign(image_path):
    expected_class = int(image_path.stem.split("_", 1)[0])

    with Image.open(image_path) as image:
        gray_pixels = np.array(image.convert("L"))

    binary_image = (gray_pixels < 128).astype(np.uint8)
    return expected_class, binary_image

def convolve(image, filter, stride):
    patches = np.lib.stride_tricks.sliding_window_view(image, filter.shape) # gives us every image patch the same size as the kernel. (Patch positions (rows),Patch positions (cols),Inside patch (rows),Inside patch (cols))
    patches = patches[::stride, ::stride] # keeps every second patch in both directions when stride is 2.
    return (patches * filter).sum(axis=(2, 3)) # adds the rows and columns within each patch


def max_pool(feature_map):
    patches = np.lib.stride_tricks.sliding_window_view(feature_map, (2, 2))
    patches = patches[::2, ::2]
    return patches.max(axis=(-2, -1))

program_folder = Path(__file__).resolve().parent
reference_folder = program_folder.parent / "TrainingImages"

horizontal_filter = np.zeros((5, 5), dtype=int)
horizontal_filter[2, :] = 1
vertical_filter = horizontal_filter.T

down_right_filter = np.eye(5, dtype=int)
down_left_filter = np.fliplr(down_right_filter)

kernels = (horizontal_filter, vertical_filter, down_right_filter, down_left_filter)

def extract_basic_features(binary_image):
    pooled_maps = []
    for kernel in kernels:
        feature_map = convolve(binary_image, kernel, stride=2)
        pooled_maps.append(max_pool(feature_map))
    return np.stack(pooled_maps, axis=0) # array indexed as [channel, row, column]

expected_class, binary_image = load_sign(reference_folder / "0_0.png")
basic_features = extract_basic_features(binary_image) 

print("Expected class:", expected_class)
print("Basic features shape:", basic_features.shape)
print("Horizontal map:")
print(basic_features[0])