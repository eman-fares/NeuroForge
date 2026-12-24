import numpy as np
import matplotlib.pyplot as plt
import neural_network as nn


NUM_CLASSES = 10
INPUT_DIM = 2048
HIDDEN_LAYERS = [128, 64]
LEARNING_RATE = 0.01
BATCH_SIZE = 32
EPOCHS = 50


def calculate_accuracy(probabilities, labels):
    return np.mean(np.argmax(probabilities, axis=1) == labels)


def evaluate_model(X, y, parameters):
    Y = nn.one_hot(y, NUM_CLASSES)
    probabilities, _ = nn.forward_propagation(X, parameters)
    return nn.compute_loss(probabilities, Y), calculate_accuracy(probabilities, y)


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

    parameters = nn.initialize_parameters([INPUT_DIM] + HIDDEN_LAYERS + [NUM_CLASSES])
    history = {key: [] for key in
               ("train_loss", "val_loss", "train_accuracy", "val_accuracy")}

    for epoch in range(epochs):
        indices = np.random.permutation(len(X_train))
        X_shuffled, y_shuffled = X_train[indices], y_train[indices]

        for start in range(0, len(X_shuffled), batch_size):
            X_batch = X_shuffled[start:start + batch_size]
            y_batch = y_shuffled[start:start + batch_size]
            Y_batch = nn.one_hot(y_batch, NUM_CLASSES)

            _, cache = nn.forward_propagation(X_batch, parameters)
            gradients = nn.backward_propagation(Y_batch, parameters, cache)
            nn.update_parameters(parameters, gradients, learning_rate)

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

    probabilities, _ = nn.forward_propagation(features, parameters)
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


if __name__ == "__main__":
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
