import numpy as np
from PIL import Image
from sklearn.datasets import load_digits
import torch
from torchvision.models import ResNet50_Weights, resnet50
import matplotlib.pyplot as plt
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn import metrics

# Data Preprocessing  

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


# Feature Extraction  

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


# Neural Network 

NUM_CLASSES = 10


def sigmoid(z):
    z = np.clip(z, -500, 500)
    return 1.0 / (1.0 + np.exp(-z))


def sigmoid_grad(z):
    s = sigmoid(z)
    return s * (1.0 - s)


def relu(z):
    return np.maximum(0, z)


def relu_grad(z):
    return (z > 0).astype(float)


def softmax(z):
    z = z - np.max(z, axis=1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=1, keepdims=True)


ACTIVATIONS = {
    "sigmoid": (sigmoid, sigmoid_grad),
    "relu": (relu, relu_grad),
}


def one_hot(labels, num_classes=NUM_CLASSES):
    out = np.zeros((labels.shape[0], num_classes))
    out[np.arange(labels.shape[0]), labels] = 1.0
    return out


def initialize_parameters(layer_sizes, activation="relu", seed=42):
    if activation not in ACTIVATIONS:
        raise ValueError("activation must be 'sigmoid' or 'relu'")

    rng = np.random.default_rng(seed)
    parameters = {}
    for i in range(1, len(layer_sizes)):
        n_in, n_out = layer_sizes[i - 1], layer_sizes[i]
        std = np.sqrt((2.0 if activation == "relu" else 1.0) / n_in)
        parameters[f"W{i}"] = rng.standard_normal((n_in, n_out)) * std
        parameters[f"b{i}"] = np.zeros((1, n_out))
    return parameters


def forward_propagation(X, parameters, activation="relu"):
    activate = ACTIVATIONS[activation][0]
    n_layers = len(parameters) // 2
    cache = {"A0": X}
    A = X
    for i in range(1, n_layers + 1):
        Z = A @ parameters[f"W{i}"] + parameters[f"b{i}"]
        A = softmax(Z) if i == n_layers else activate(Z)
        cache[f"Z{i}"] = Z
        cache[f"A{i}"] = A
    return A, cache


def compute_loss(probabilities, Y):
    return -np.mean(np.sum(Y * np.log(probabilities + 1e-8), axis=1))


def backward_propagation(Y, parameters, cache, activation="relu"):
    activate_grad = ACTIVATIONS[activation][1]
    n_layers = len(parameters) // 2
    m = Y.shape[0]
    gradients = {}

    dZ = cache[f"A{n_layers}"] - Y
    for i in range(n_layers, 0, -1):
        gradients[f"dW{i}"] = (cache[f"A{i - 1}"].T @ dZ) / m
        gradients[f"db{i}"] = np.sum(dZ, axis=0, keepdims=True) / m
        if i > 1:
            dZ = (dZ @ parameters[f"W{i}"].T) * activate_grad(cache[f"Z{i - 1}"])
    return gradients


def update_parameters(parameters, gradients, learning_rate):
    for key in parameters:
        parameters[key] -= learning_rate * gradients["d" + key]
    return parameters


# Training 

NUM_CLASSES = 10
INPUT_DIM = 2048
HIDDEN_LAYERS = [128, 64]
LEARNING_RATE = 0.01
BATCH_SIZE = 32
EPOCHS = 50


def calculate_accuracy(probabilities, labels):
    return np.mean(np.argmax(probabilities, axis=1) == labels)


def evaluate_model(X, y, parameters):
    Y = one_hot(y, NUM_CLASSES)
    probabilities, _ = forward_propagation(X, parameters)
    return compute_loss(probabilities, Y), calculate_accuracy(probabilities, y)


def train_model(X_train, y_train, X_val, y_val,
                epochs=EPOCHS, batch_size=BATCH_SIZE,
                learning_rate=LEARNING_RATE):

    if len(X_train) != len(y_train) or len(X_val) != len(y_val):
        raise ValueError("Features and labels must have the same length.")
    if len(X_train) == 0 or len(X_val) == 0:
        raise ValueError("Training and validation datasets must not be empty.")
    if X_train.shape[1] != INPUT_DIM or X_val.shape[1] != INPUT_DIM:
        raise ValueError(f"Expected {INPUT_DIM} features for each sample.")
    if batch_size <= 0 or epochs <= 0:
        raise ValueError("Batch size and epochs must be positive.")

    parameters = initialize_parameters([INPUT_DIM] + HIDDEN_LAYERS + [NUM_CLASSES])
    history = {key: [] for key in
               ("train_loss", "val_loss", "train_accuracy", "val_accuracy")}

    for epoch in range(epochs):
        indices = np.random.permutation(len(X_train))
        X_shuffled, y_shuffled = X_train[indices], y_train[indices]

        for start in range(0, len(X_shuffled), batch_size):
            X_batch = X_shuffled[start:start + batch_size]
            y_batch = y_shuffled[start:start + batch_size]
            Y_batch = one_hot(y_batch, NUM_CLASSES)

            _, cache = forward_propagation(X_batch, parameters)
            gradients = backward_propagation(Y_batch, parameters, cache)
            update_parameters(parameters, gradients, learning_rate)

        train_loss, train_accuracy = evaluate_model(X_train, y_train, parameters)
        val_loss, val_accuracy = evaluate_model(X_val, y_val, parameters)

        for key, value in zip(history, (train_loss, val_loss, train_accuracy, val_accuracy)):
            history[key].append(value)

        print(f"Epoch {epoch + 1}/{epochs} - Train Loss: {train_loss:.4f} - "
              f"Validation Loss: {val_loss:.4f} - Train Accuracy: {train_accuracy:.4f} - "
              f"Validation Accuracy: {val_accuracy:.4f}")

    return parameters, history


def predict(X, parameters):
    features = np.asarray(X, dtype=np.float64)
    single_sample = features.ndim == 1

    if single_sample:
        features = features.reshape(1, -1)
    if features.ndim != 2 or features.shape[1] != INPUT_DIM:
        raise ValueError(f"Expected input shape (N, {INPUT_DIM}).")

    probabilities, _ = forward_propagation(features, parameters)
    predictions = np.argmax(probabilities, axis=1)
    return int(predictions[0]) if single_sample else predictions


def plot_results(history):
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Loss Plot
    axes[0].plot(epochs, history["train_loss"], label="Training Loss")
    axes[0].plot(epochs, history["val_loss"], label="Validation Loss")
    axes[0].set_title("Training vs Validation Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True)

    # Accuracy Plot
    axes[1].plot(epochs, history["train_accuracy"], label="Training Accuracy")
    axes[1].plot(epochs, history["val_accuracy"], label="Validation Accuracy")
    axes[1].set_title("Training vs Validation Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(True)

    plt.tight_layout()
    plt.show()


def save_parameters(parameters, path="trained_parameters.npz"):
    np.savez_compressed(path, **parameters)
    print(f"Saved model parameters to {path}")


# Built-in Model (PyTorch)  

INPUT_SIZE = 2048
HIDDEN_SIZE_1 = 128
HIDDEN_SIZE_2 = 64
OUTPUT_SIZE = 10
LEARNING_RATE = 0.01

class BuiltInNN(nn.Module):

    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(INPUT_SIZE, HIDDEN_SIZE_1)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Linear(HIDDEN_SIZE_1, HIDDEN_SIZE_2)
        self.relu2 = nn.ReLU()
        self.fc3 = nn.Linear(HIDDEN_SIZE_2, OUTPUT_SIZE)

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu1(x)

        x = self.fc2(x)
        x = self.relu2(x)

        x = self.fc3(x)

        return x

def build_model():
    return BuiltInNN()

def load_data():

    data = np.load("features.npz")

    X_train = torch.tensor(data["X_train"], dtype=torch.float32)
    y_train = torch.tensor(data["y_train"], dtype=torch.long)

    X_val = torch.tensor(data["X_val"], dtype=torch.float32)
    y_val = torch.tensor(data["y_val"], dtype=torch.long)

    X_test = torch.tensor(data["X_test"], dtype=torch.float32)
    y_test = torch.tensor(data["y_test"], dtype=torch.long)

    return X_train, y_train, X_val, y_val, X_test, y_test


def create_data_loaders(X_train, y_train, X_val, y_val,
                        X_test, y_test, batch_size):

    train_dataset = TensorDataset(X_train, y_train)
    val_dataset = TensorDataset(X_val, y_val)
    test_dataset = TensorDataset(X_test, y_test)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, test_loader

def setup_training(model):

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=LEARNING_RATE,
        momentum=0.0
    )

    return criterion, optimizer


def train_one_epoch(model, train_loader, criterion, optimizer):

    model.train()

    for X_batch, y_batch in train_loader:

        optimizer.zero_grad()

        outputs = model(X_batch)

        loss = criterion(outputs, y_batch)

        loss.backward()

        optimizer.step()


def evaluate(model, data_loader, criterion):

    model.eval()

    total_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():

        for X_batch, y_batch in data_loader:

            outputs = model(X_batch)

            loss = criterion(outputs, y_batch)

            total_loss += loss.item() * X_batch.size(0)

            predictions = torch.argmax(outputs, dim=1)

            correct += (predictions == y_batch).sum().item()
            total += y_batch.size(0)

    avg_loss = total_loss / total
    accuracy = correct / total

    return avg_loss, accuracy

def validate_model(model, val_loader, criterion):
    return evaluate(model, val_loader, criterion)

def predict_built_in(model, test_loader):
    model.eval()

    all_predictions = []
    all_labels = []

    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            outputs = model(X_batch)
            predictions = torch.argmax(outputs, dim=1)

            all_predictions.extend(predictions.cpu().numpy())
            all_labels.extend(y_batch.cpu().numpy())

    return np.array(all_predictions), np.array(all_labels)

def train_built_in_model(model, train_loader, val_loader, criterion,
                optimizer, epochs):

    history = {
        "train_loss": [],
        "val_loss": [],
        "train_accuracy": [],
        "val_accuracy": []
    }

    for epoch in range(epochs):

        train_one_epoch(model, train_loader, criterion, optimizer)

        train_loss, train_acc = evaluate(
            model, train_loader, criterion
        )

        val_loss, val_acc = validate_model(model, val_loader, criterion) 

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_accuracy"].append(train_acc)
        history["val_accuracy"].append(val_acc)

        print(f"Epoch [{epoch+1}/{epochs}]")
        print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")
        print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")

    return history


def save_results(model, history, test_loader, criterion):

    test_loss, test_acc = evaluate(
        model, test_loader, criterion
    )

    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_acc:.4f}")

    test_predictions, test_labels = predict_built_in(model, test_loader)

    np.savez_compressed(
        "built_in_results.npz",
        **{key: np.array(value) for key, value in history.items()},
        test_loss=test_loss,
        test_accuracy=test_acc,
        test_predictions=test_predictions,
        test_labels=test_labels
    )

    torch.save(model.state_dict(), "built_in_model.pth")

    print("Model and results saved successfully.")





# Model Evaluation & Comparision


def classification_report(y_true, y_pred, model_name="Model"):
    report = metrics.classification_report(
        y_true, y_pred,
        digits=4,
        zero_division=0,
        output_dict=True
    )

    print(f"\nClassification Report - {model_name}")
    print(f"{'Class':<12}{'Precision':>12}{'Recall':>12}{'F1-score':>12}{'Support':>12}")

    for label in sorted(set(y_true)):
        scores = report[str(label)]
        print(
            f"{label:<12}"
            f"{scores['precision']:>12.4f}"
            f"{scores['recall']:>12.4f}"
            f"{scores['f1-score']:>12.4f}"
            f"{scores['support']:>12.0f}"
        )

    return report


def plot_confusion_matrix(y_true, y_pred, model_name="Model"):
    labels = np.unique(np.concatenate([y_true, y_pred]))
    matrix = metrics.confusion_matrix(y_true, y_pred, labels=labels)
    display = metrics.ConfusionMatrixDisplay(matrix, display_labels=labels)
    display.plot(cmap="Blues", values_format="d")
    display.ax_.set_title(f"Confusion Matrix - {model_name}")
    plt.tight_layout()
    plt.show()
    return matrix


def evaluate__model(y_true, y_pred, model_name="Model"):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    if y_true.shape != y_pred.shape or y_true.size == 0:
        raise ValueError("Labels and predictions must be non-empty and the same shape.")

    precision, recall, f1, _ = metrics.precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    results = {
        "Accuracy": metrics.accuracy_score(y_true, y_pred),
        "Precision": precision,
        "Recall": recall,
        "F1-score": f1,
    }
    classification_report(y_true, y_pred, model_name)
    plot_confusion_matrix(y_true, y_pred, model_name)
    return results


def compare_models(results):
    """results: {model_name: dict returned by evaluate_model}"""
    columns = ["Accuracy", "Precision", "Recall", "F1-score"]
    print("\nModel Comparison (macro averages)")
    print(f"{'Model':<20}" + "".join(f"{c:>12}" for c in columns))
    for name, scores in results.items():
        print(f"{name:<20}" + "".join(f"{scores[c]:>12.4f}" for c in columns))

    def score(name):
        return results[name]["F1-score"], results[name]["Accuracy"]

    best_score = max(score(name) for name in results)
    best = [name for name in results if score(name) == best_score]
    if len(best) > 1:
        print(f"\nTie on F1-score and Accuracy: {', '.join(best)}")
    else:
        print(f"\nBest model (by F1-score, then Accuracy): {best[0]}")
    return best


# Main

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


  
    raw_images, labels, _ = load_dataset()
    X, y = preprocess_images(raw_images, labels)
    X_train, y_train, X_val, y_val, X_test, y_test = split_dataset(X, y, seed=42)

    F_train = extract_dataset_features(X_train, name="train")
    F_val = extract_dataset_features(X_val, name="val")
    F_test = extract_dataset_features(X_test, name="test")
    print("Shapes:", F_train.shape, F_val.shape, F_test.shape)

    save_features("features.npz", F_train, y_train, F_val, y_val, F_test, y_test)


    data = np.load("features.npz")
    X_train, y_train = data["X_train"].astype(np.float64), data["y_train"].astype(np.int64)
    X_val, y_val = data["X_val"].astype(np.float64), data["y_val"].astype(np.int64)
    X_test, y_test = data["X_test"].astype(np.float64), data["y_test"].astype(np.int64)

    print(f"Dataset shapes -> Train: {X_train.shape}, Validation: {X_val.shape}, Test: {X_test.shape}")

    parameters, history = train_model(X_train, y_train, X_val, y_val)
    test_predictions = predict(X_test, parameters)

    print(f"Test Accuracy: {np.mean(test_predictions == y_test):.4f}")
    print("Sample predictions:", test_predictions[:10])
    print("Actual labels:     ", y_test[:10])

    plot_results(history)
    save_parameters(parameters)

  

    batch_size = 32
    epochs = 50

    X_train, y_train, X_val, y_val, X_test, y_test = load_data()

    train_loader, val_loader, test_loader = create_data_loaders(
        X_train, y_train, X_val, y_val, X_test, y_test, batch_size
    )

    model = build_model()

    criterion, optimizer = setup_training(model)

    history = train_built_in_model(
        model, train_loader, val_loader, criterion, optimizer, epochs
    )

    save_results(model, history, test_loader, criterion)


    built_in_predictions, true_labels = predict_built_in(model, test_loader)
    compare_models({
        "From Scratch": evaluate__model(true_labels, test_predictions, "From Scratch"),
        "Built-in (PyTorch)": evaluate__model(true_labels, built_in_predictions, "Built-in (PyTorch)"),
    })

                                                                    