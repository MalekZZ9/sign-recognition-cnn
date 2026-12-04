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

def initialize_parameters():
    rng = np.random.default_rng(42)
    return {
        # rng.normal(mean, standard_deviation, size)
        "hidden_weights": rng.normal(0, 0.05, (10, 16)),
        "hidden_bias": np.zeros(16),
        "output_weights": rng.normal(0, 0.05, (16, 10)),
        "output_bias": np.zeros(10),
    }

def forward_pass(features, parameters):
    # @ performs the weighted sums
    hidden_scores = features @ parameters["hidden_weights"] + parameters["hidden_bias"]
    hidden = np.maximum(hidden_scores, 0) # applies ReLU
    scores = hidden @ parameters["output_weights"] + parameters["output_bias"]

    # applies softmax
    exponentials = np.exp(scores)
    probabilities = exponentials / exponentials.sum()

    return hidden, probabilities

def cross_entropy(probabilities, expected_class):
    correct_probability = probabilities[expected_class]
    return -np.log(correct_probability)

def train_step(features, expected_class, parameters, learning_rate):
    hidden, probabilities = forward_pass(features, parameters)
    loss = cross_entropy(probabilities, expected_class)

    output_gradient = probabilities.copy()
    output_gradient[expected_class] -= 1 # Si-1

    #Backpropagation
    hidden_gradient = output_gradient @ parameters["output_weights"].T
    hidden_gradient = hidden_gradient * (hidden > 0) # ReLU derivative

    #np.outer() This function calculates the outer product of two vectors producing a matrix
    parameters["output_weights"] -= learning_rate * np.outer(hidden, output_gradient)
    parameters["output_bias"] -= learning_rate * output_gradient
    parameters["hidden_weights"] -= learning_rate * np.outer(features, hidden_gradient)
    parameters["hidden_bias"] -= learning_rate * hidden_gradient

    return loss

reference_samples = []

for image_path in sorted(reference_folder.glob("*.png")):
    expected_class, binary_image = load_sign(image_path)
    features = extract_features(binary_image)
    reference_samples.append((features, expected_class))

parameters = initialize_parameters()
rng = np.random.default_rng(42)

for epoch in range(1, 51):
    for index in rng.permutation(len(reference_samples)):
        features, expected_class = reference_samples[index]
        train_step(features, expected_class, parameters, learning_rate=0.01)

    if epoch == 1 or epoch % 10 == 0:
        losses = []
        for features, expected_class in reference_samples:
            _, probabilities = forward_pass(features, parameters)
            losses.append(cross_entropy(probabilities, expected_class))

        print(f"Epoch {epoch}: mean loss {np.mean(losses):.4f}")