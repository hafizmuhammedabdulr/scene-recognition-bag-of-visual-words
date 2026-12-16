import numpy as np
import pickle
import student_code as sc


def get_spm_features(image_paths, vocab_filename):
    with open(vocab_filename, "rb") as f:
        vocab = pickle.load(f)

    vocab_size = vocab.shape[0]
    weights = [0.25, 0.25, 0.50]
    all_features = []

    for image_path in image_paths:
        img = sc.load_image_gray(image_path)
        img = np.asarray(img, dtype=np.float32)

        height, width = img.shape[:2]

        frames, descriptors = sc.vlfeat.sift.dsift(
            img, step=8, size=4, fast=True
        )

        if descriptors.shape[0] > 0:
            assignments = sc.vlfeat.kmeans.kmeans_quantize(
                np.asarray(descriptors, dtype=np.float32),
                vocab
            )
            assignments = np.asarray(
                assignments, dtype=np.int64
            ).ravel()
        else:
            assignments = np.array([], dtype=np.int64)

        pyramid_features = []

        for level, weight in enumerate(weights):
            grid_size = 2 ** level

            if assignments.size > 0:
                cell_x = np.clip(
                    (frames[:, 0] * grid_size / width).astype(int),
                    0, grid_size - 1
                )

                cell_y = np.clip(
                    (frames[:, 1] * grid_size / height).astype(int),
                    0, grid_size - 1
                )

                cell_ids = cell_y * grid_size + cell_x
                bin_ids = cell_ids * vocab_size + assignments

                hist = np.bincount(
                    bin_ids,
                    minlength=grid_size * grid_size * vocab_size
                ).astype(np.float32)

                hist /= max(hist.sum(), 1.0)

            else:
                hist = np.zeros(
                    grid_size * grid_size * vocab_size,
                    dtype=np.float32
                )

            pyramid_features.append(hist * weight)

        feature = np.concatenate(pyramid_features)
        feature /= max(np.linalg.norm(feature), 1e-12)

        all_features.append(feature)

    return np.asarray(all_features, dtype=np.float32)
