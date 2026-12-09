from pathlib import Path

from PIL import Image
import numpy as np

def class_from_filename(image_path):
    return int(image_path.stem.split("_", 1)[0])

def load_sign(image_path):
    expected_class = class_from_filename(image_path)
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

    # applying softmax
    # exponentials = np.exp(scores)
    # probabilities = exponentials / exponentials.sum()

    # apply stable version of softmax to avoid overflow

    # keepdims=True preserves the matrix dimensions
    shifted_scores = scores - scores.max(axis=-1, keepdims=True)
    exponentials = np.exp(shifted_scores)
    probabilities = exponentials / exponentials.sum(axis=-1, keepdims=True)

    return hidden, probabilities

def cross_entropy(probabilities, labels):
    # new lines to handle batch of images
    probabilities = np.atleast_2d(probabilities)
    labels = np.atleast_1d(labels)
    rows = np.arange(len(labels))

    correct_probabilities = probabilities[rows, labels]
    return -np.log(correct_probabilities).mean()

def train_step(features, expected_class, parameters, learning_rate):
    features = np.atleast_2d(features)
    expected_classes = np.atleast_1d(expected_class)
    hidden, probabilities = forward_pass(features, parameters)
    loss = cross_entropy(probabilities, expected_classes)

    output_gradient = probabilities.copy()
    output_gradient[np.arange(len(expected_classes)), expected_classes] -= 1 # Si-1
    output_gradient /= len(expected_classes)

    #Backpropagation
    hidden_gradient = output_gradient @ parameters["output_weights"].T
    hidden_gradient = hidden_gradient * (hidden > 0) # ReLU derivative

    parameters["output_weights"] -= learning_rate * (hidden.T @ output_gradient)
    parameters["output_bias"] -= learning_rate * output_gradient.sum(axis=0)
    parameters["hidden_weights"] -= learning_rate * (features.T @ hidden_gradient)
    parameters["hidden_bias"] -= learning_rate * hidden_gradient.sum(axis=0)

    return loss

def select_training_paths(folder):
    paths_by_class = [[] for _ in range(10)]
    for image_path in folder.glob("*.png"):
        label = class_from_filename(image_path)
        paths_by_class[label].append(image_path)

    rng = np.random.default_rng(42)
    training_paths = []
    validation_paths = []

    for paths in paths_by_class:
        paths.sort()
        indices = rng.choice(len(paths), size=120, replace=False)
        # replace=False to prevent selecting the same index twice
        training_paths.extend(paths[index] for index in indices[:100])
        validation_paths.extend(paths[index] for index in indices[100:])

    return training_paths, validation_paths

def build_feature_dataset(image_paths):
    feature_rows = []
    labels = []

    for image_path in image_paths:
        expected_class, binary_image = load_sign(image_path)
        feature_rows.append(extract_features(binary_image))
        labels.append(expected_class)

    # np.stack() joins multiple arrays to a matrix.
    return np.stack(feature_rows, axis=0), np.array(labels, dtype=int)

def accuracy(feature_rows, labels, parameters):
    correct = 0

    for features, expected_class in zip(feature_rows, labels, strict=True):
        _, probabilities = forward_pass(features, parameters)
        predicted_class = np.argmax(probabilities)
        correct += int(predicted_class == expected_class)

    return correct / len(labels)

def load_parameters():
    with np.load(program_folder / "parameters.npz") as saved:
        return {name: saved[name] for name in saved.files}

def train():
    parameters = load_parameters()
    print("Loaded saved parameters for continued training.")
    training_folder = program_folder.parent / "db" / "training"
    #training_folder = program_folder.parent / "1_M_Training"
    training_paths = sorted(training_folder.glob("*.png"))
    print("Training images:", len(training_paths))

    training_features, training_labels = build_feature_dataset(training_paths)
    print("Training shapes:", training_features.shape, training_labels.shape)
    rng = np.random.default_rng(42)
    learning_rate = 0.01

    batch_size = 10

    for epoch in range(1, 401):
        training_loss = 0.0
        shuffled_indices = rng.permutation(len(training_labels))

        for start in range(0, len(shuffled_indices), batch_size):
            batch_indices = shuffled_indices[start:start + batch_size]
            expected_classes = training_labels[batch_indices]

            batch_loss = train_step(
                training_features[batch_indices],
                expected_classes,
                parameters,
                learning_rate,
            )
            training_loss += batch_loss * len(batch_indices)

        mean_loss = training_loss / len(training_labels)
       
        print(f"Epoch {epoch:02d} | loss {mean_loss:.4f}")

    parameters_path = program_folder / "parameters.npz"
    np.savez(parameters_path, **parameters)
    print("Saved parameters to:", parameters_path)


def test():
    parameters = load_parameters()

    image_folder = program_folder.parent / "TestImages"
    using_grading_images = image_folder.is_dir()
    if not using_grading_images:
        image_folder = program_folder.parent / "db" / "testing"

    print("Testing folder:", image_folder)
    total = 0
    passed = 0

    for image_path in sorted(image_folder.glob("*.png")):
        class_text, _, variant_text = image_path.stem.partition("_")
        if not (class_text.isdecimal() and variant_text.isdecimal()):
            continue

        expected_class, binary_image = load_sign(image_path)
        features = extract_features(binary_image)
        _, probabilities = forward_pass(features, parameters)
        predicted_class = int(np.argmax(probabilities))

        correct = predicted_class == expected_class
        total += 1
        passed += int(correct)

        if using_grading_images:
            result = "Passed" if correct else "Failed"
            print(f"{result}: {image_path.name} | Expected={expected_class} | Predicted={predicted_class}")

    if total == 0:
        raise FileNotFoundError(f"No test PNGs named like 0_0.png in {image_folder}")

    print(f"Total images: {total} | Passed: {passed} | Failed: {total - passed}")
    print(f"Accuracy: {passed / total:.2%}")

if __name__ == "__main__":
    test()