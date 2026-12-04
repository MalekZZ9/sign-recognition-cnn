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

def convolve_channels(feature_maps, composite_filter, stride):
    channel_maps = []
    # zip pairs each channel with its own filter
    #strict=True It ensures that the number of feature maps equals the number of channel filters.
    for feature_map, channel_filter in zip(feature_maps, composite_filter, strict=True):
        channel_maps.append(convolve(feature_map, channel_filter, stride))
    return np.sum(channel_maps, axis=0)

def max_pool(feature_map):
    patches = np.lib.stride_tricks.sliding_window_view(feature_map, (2, 2))
    patches = patches[::2, ::2]
    return patches.max(axis=(2, 3))

program_folder = Path(__file__).resolve().parent
reference_folder = program_folder.parent / "TrainingImages"

horizontal_filter = np.zeros((5, 5), dtype=int)
horizontal_filter[2, :] = 1
vertical_filter = horizontal_filter.T

down_right_filter = np.eye(5, dtype=int)
down_left_filter = np.fliplr(down_right_filter)

filters = (horizontal_filter, vertical_filter, down_right_filter, down_left_filter)

def extract_basic_features(binary_image):
    pooled_maps = []
    for filter in filters:
        feature_map = convolve(binary_image, filter, stride=2)
        pooled_maps.append(max_pool(feature_map))
    return np.stack(pooled_maps, axis=0) # array indexed as [channel, row, column]

composite_filters = np.zeros((10, 4, 2, 2), dtype=int)

# [filter number, channel, row, column]
composite_filters[0, 0, 1, :] = 1  # Horizontal, bottom row
composite_filters[1, 0, 0, :] = 1  # Horizontal, top row
composite_filters[2, 1, :, 0] = 1  # Vertical, left column
composite_filters[3, 1, :, 1] = 1  # Vertical, right column

diagonal = np.eye(2, dtype=int)
composite_filters[4, 2] = diagonal
composite_filters[5, 3] = np.fliplr(diagonal)

composite_filters[6, 2, 0, 0] = 1  # Down-right, top-left position
composite_filters[7, 2, 1, 1] = 1  # Down-right, bottom-right position
composite_filters[8, 3, 0, 1] = 1  # Down-left, top-right position
composite_filters[9, 3, 1, 0] = 1  # Down-left, bottom-left position

def extract_features(binary_image):
    basic_features = extract_basic_features(binary_image)
    features = []

    for composite_filter in composite_filters:
        composite_map = convolve_channels(basic_features, composite_filter, stride=2)
        pooled_map = max_pool(composite_map)
        features.append(pooled_map[0, 0]) # pooled_map is a matrix, not a single number

    return np.array(features)

for image_path in sorted(reference_folder.glob("*.png")):
    expected_class, binary_image = load_sign(image_path)
    features = extract_features(binary_image)
    print(expected_class, features.shape, features)