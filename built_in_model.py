import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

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

def predict(model, test_loader):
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

def train_model(model, train_loader, val_loader, criterion,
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

    test_predictions, test_labels = predict(model, test_loader)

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


if __name__ == "__main__":

    batch_size = 32
    epochs = 50

    X_train, y_train, X_val, y_val, X_test, y_test = load_data()

    train_loader, val_loader, test_loader = create_data_loaders(
        X_train, y_train, X_val, y_val, X_test, y_test, batch_size
    )

    model = build_model()

    criterion, optimizer = setup_training(model)

    history = train_model(
        model, train_loader, val_loader, criterion, optimizer, epochs
    )

    save_results(model, history, test_loader, criterion)