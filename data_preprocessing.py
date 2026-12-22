import numpy as np
from PIL import Image
from sklearn.datasets import load_digits

DIGITS_MAX_PIXEL = 16.0


def load_dataset():
    digits = load_digits()
    images = np.asarray(digits.images, dtype=np.float64)
    labels = np.asarray(digits.target, dtype=np.int64)
    class_names = [str(name) for name in digits.target_names]
    return images, labels, class_names


def preprocess_images(
    images,
    labels,
    img_size=(224, 224),
    max_pixel_value=DIGITS_MAX_PIXEL,
    verbose=True,
):
    images_arr = np.asarray(images)
    labels_arr = np.asarray(labels)

    if len(images_arr) != len(labels_arr):
        raise ValueError(
            f"Length mismatch: {len(images_arr)} images vs {len(labels_arr)} labels."
        )
    if len(img_size) != 2 or img_size[0] <= 0 or img_size[1] <= 0:
        raise ValueError(
            f"img_size must be a tuple of two positive ints (H, W), got {img_size}."
        )
    if max_pixel_value <= 0:
        raise ValueError(f"max_pixel_value must be positive, got {max_pixel_value}.")

    target_h, target_w = int(img_size[0]), int(img_size[1])
    valid_images = []
    valid_labels = []
    invalid_count = 0

    for idx, (sample, label) in enumerate(zip(images_arr, labels_arr)):
        try:
            sample_f = np.asarray(sample, dtype=np.float64)
            if sample_f.ndim not in (2, 3) or sample_f.size == 0:
                raise ValueError(f"Invalid image shape: {sample_f.shape}")
            if not np.all(np.isfinite(sample_f)):
                raise ValueError("Image contains NaN or infinite values.")

            scaled = np.clip(sample_f / max_pixel_value, 0.0, 1.0)
            img_u8 = np.rint(scaled * 255.0).astype(np.uint8)

            pil_img = Image.fromarray(img_u8)
            rgb_img = pil_img.convert("RGB")
            resized_img = rgb_img.resize(
                (target_w, target_h), resample=Image.Resampling.BILINEAR
            )
            arr = np.asarray(resized_img, dtype=np.uint8)

            if arr.shape != (target_h, target_w, 3):
                raise ValueError(f"Unexpected array shape after resize: {arr.shape}")

            valid_images.append(arr)
            valid_labels.append(int(label))
        except (OSError, ValueError) as exc:
            invalid_count += 1
            if verbose:
                print(f"[Skipped invalid image] index={idx} ({exc})")

    if not valid_images:
        raise ValueError("No valid images remained after integrity checking.")

    X = np.stack(valid_images, axis=0)
    y = np.asarray(valid_labels, dtype=np.int64)

    if verbose:
        print(
            f"Preprocessed {len(X)} valid images (skipped {invalid_count} invalid). "
            f"Output shape: {X.shape}, dtype: {X.dtype}"
        )

    return X, y


def normalize_images(images):
    arr = np.asarray(images)
    if arr.size == 0:
        return arr.astype(np.float32)

    if np.issubdtype(arr.dtype, np.integer):
        normalized = arr.astype(np.float32) / 255.0
    else:
        normalized = arr.astype(np.float32)
        if not np.all(np.isfinite(normalized)):
            raise ValueError("Input images contain NaN or infinite values.")
        max_val = float(np.max(normalized))
        min_val = float(np.min(normalized))
        if max_val > 1.0 or min_val < 0.0:
            normalized = normalized / 255.0

    return np.clip(normalized, 0.0, 1.0)


def split_dataset(
    X,
    y,
    train_ratio=0.7,
    val_ratio=0.15,
    test_ratio=0.15,
    seed=42,
    stratify=True,
):
    if len(X) != len(y):
        raise ValueError(f"Length mismatch: X has {len(X)} samples, y has {len(y)} labels.")
    if len(X) == 0:
        raise ValueError("Cannot split an empty dataset.")
    if train_ratio < 0 or val_ratio < 0 or test_ratio < 0:
        raise ValueError("Split ratios must be non-negative.")
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0, atol=1e-6):
        raise ValueError(
            f"Split ratios must sum to 1.0, got {train_ratio + val_ratio + test_ratio:.6f}."
        )

    rng = np.random.default_rng(seed)

    if stratify:
        train_parts = []
        val_parts = []
        test_parts = []

        for cls in np.unique(y):
            cls_indices = np.where(y == cls)[0]
            cls_indices = cls_indices[rng.permutation(len(cls_indices))]
            n_cls = len(cls_indices)

            n_train = int(round(n_cls * train_ratio))
            n_val = int(round(n_cls * val_ratio))
            if n_train + n_val > n_cls:
                n_val = max(0, n_cls - n_train)
            n_test = n_cls - n_train - n_val

            if n_cls >= 3:
                if val_ratio > 0 and n_val == 0 and n_train > 1:
                    n_val += 1
                    n_train -= 1
                if test_ratio > 0 and n_test == 0 and n_train > 1:
                    n_test += 1
                    n_train -= 1

            train_parts.append(cls_indices[:n_train])
            val_parts.append(cls_indices[n_train : n_train + n_val])
            test_parts.append(cls_indices[n_train + n_val :])

        train_idx = np.concatenate(train_parts)
        val_idx = np.concatenate(val_parts)
        test_idx = np.concatenate(test_parts)

        train_idx = train_idx[rng.permutation(len(train_idx))]
        val_idx = val_idx[rng.permutation(len(val_idx))]
        test_idx = test_idx[rng.permutation(len(test_idx))]
    else:
        n_total = len(X)
        indices = rng.permutation(n_total)
        n_train = int(round(n_total * train_ratio))
        n_val = int(round(n_total * val_ratio))
        if n_train + n_val > n_total:
            n_val = max(0, n_total - n_train)

        train_idx = indices[:n_train]
        val_idx = indices[n_train : n_train + n_val]
        test_idx = indices[n_train + n_val :]

    return (
        X[train_idx],
        y[train_idx],
        X[val_idx],
        y[val_idx],
        X[test_idx],
        y[test_idx],
    )


def summarize_dataset(y_train, y_val, y_test, class_names):
    summary = {}
    print("\nDataset Split Summary:")
    print(f"  Train: {len(y_train)} | Val: {len(y_val)} | Test: {len(y_test)}")
    for idx, name in enumerate(class_names):
        counts = {
            "train": int(np.sum(y_train == idx)),
            "val": int(np.sum(y_val == idx)),
            "test": int(np.sum(y_test == idx)),
        }
        summary[name] = counts
        print(
            f"  Class {idx} ({name}): "
            f"train={counts['train']}, val={counts['val']}, test={counts['test']}"
        )
    return summary


if __name__ == "__main__":
    IMAGE_SIZE = (224, 224)

    raw_images, labels, class_names = load_dataset()
    print(
        f"Loaded {len(raw_images)} images across {len(class_names)} classes: {class_names} "
        f"(raw shape: {raw_images.shape}, range: [{raw_images.min():.1f}, {raw_images.max():.1f}])"
    )

    X, y = preprocess_images(raw_images, labels, img_size=IMAGE_SIZE)

    X_train, y_train, X_val, y_val, X_test, y_test = split_dataset(
        X, y, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15, seed=42, stratify=True
    )
    del X, y

    X_train = normalize_images(X_train)
    X_val = normalize_images(X_val)
    X_test = normalize_images(X_test)
    print(
        f"Normalized range -> train: [{X_train.min():.4f}, {X_train.max():.4f}], "
        f"val: [{X_val.min():.4f}, {X_val.max():.4f}], "
        f"test: [{X_test.min():.4f}, {X_test.max():.4f}], dtype: {X_train.dtype}"
    )
    print(
        f"Split shapes -> X_train: {X_train.shape}, X_val: {X_val.shape}, X_test: {X_test.shape}"
    )
    summarize_dataset(y_train, y_val, y_test, class_names)
