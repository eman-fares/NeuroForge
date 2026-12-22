import numpy as np
import torch
from torchvision.models import ResNet50_Weights, resnet50

from data_preprocessing import (
    load_dataset,
    normalize_images,
    preprocess_images,
    split_dataset,
)

FEATURE_DIM = 2048
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

_model = None  


def _get_model():
    global _model
    if _model is None:
        model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
        model.fc = torch.nn.Identity() 
        _model = model.eval().to(DEVICE)
    return _model


def extract_features(images):
    """
    images: one image (H, W, 3) or a batch (N, H, W, 3),
            either uint8 in [0, 255] or float in [0, 1].
    returns: (2048,) for one image, (N, 2048) for a batch.
    """
    arr = np.asarray(images)
    single = arr.ndim == 3
    if single:
        arr = arr[np.newaxis]
    if arr.ndim != 4 or arr.shape[-1] != 3 or len(arr) == 0:
        raise ValueError(f"Expected (N, H, W, 3) images, got {arr.shape}.")

    batch = normalize_images(arr)
    batch = (batch - IMAGENET_MEAN) / IMAGENET_STD
    batch = np.ascontiguousarray(batch.transpose(0, 3, 1, 2))  

    with torch.no_grad():
        features = _get_model()(torch.from_numpy(batch).to(DEVICE))
    features = features.cpu().numpy().astype(np.float32)

    return features[0] if single else features


def extract_dataset_features(images, batch_size=32, name="dataset"):
    if len(images) == 0:
        raise ValueError(f"{name} is empty.")

    parts = []
    for start in range(0, len(images), batch_size):
        parts.append(extract_features(images[start:start + batch_size]))
        done = min(start + batch_size, len(images))
        print(f"\r{name}: {done}/{len(images)}", end="", flush=True)
    print()

    features = np.concatenate(parts, axis=0)
    if features.shape != (len(images), FEATURE_DIM):
        raise ValueError(f"Unexpected feature shape: {features.shape}")
    if not np.all(np.isfinite(features)):
        raise ValueError("Features contain NaN or infinite values.")
    return features


def save_features(path, X_train, y_train, X_val, y_val, X_test, y_test):
    np.savez_compressed(
        path,
        X_train=X_train, y_train=y_train,
        X_val=X_val, y_val=y_val,
        X_test=X_test, y_test=y_test,
    )
    print(f"Saved features to {path}")


if __name__ == "__main__":
    raw_images, labels, _ = load_dataset()
    X, y = preprocess_images(raw_images, labels)
    X_train, y_train, X_val, y_val, X_test, y_test = split_dataset(X, y, seed=42)

    F_train = extract_dataset_features(X_train, name="train")
    F_val = extract_dataset_features(X_val, name="val")
    F_test = extract_dataset_features(X_test, name="test")
    print("Shapes:", F_train.shape, F_val.shape, F_test.shape)

    save_features("features.npz", F_train, y_train, F_val, y_val, F_test, y_test)