
import os
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error

from model import HousePriceModel


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

RANDOM_STATE = 42
EPOCHS = 100
LEARNING_RATE = 0.001

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

os.makedirs("models", exist_ok=True)
os.makedirs("reports", exist_ok=True)

torch.manual_seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)

print("Using device:", DEVICE)


# --------------------------------------------------
# 2. LOAD DATASET
# --------------------------------------------------

print("\nLoading California Housing Dataset...")

dataset = fetch_california_housing()

X = dataset.data
y = dataset.target.reshape(-1, 1)

feature_names = list(dataset.feature_names)

print("Dataset shape:", X.shape)
print("Target shape:", y.shape)
print("Features:", feature_names)


# --------------------------------------------------
# 3. SPLIT DATASET
# --------------------------------------------------

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y,
    test_size=0.30,
    random_state=RANDOM_STATE
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp,
    test_size=0.50,
    random_state=RANDOM_STATE
)

print("\nDataset Split:")
print("Training:", X_train.shape)
print("Validation:", X_val.shape)
print("Testing:", X_test.shape)


# --------------------------------------------------
# 4. FEATURE STANDARDIZATION
# --------------------------------------------------

# Calculate statistics ONLY from training data

feature_mean = X_train.mean(axis=0)
feature_std = X_train.std(axis=0)

feature_std[feature_std == 0] = 1

X_train = (X_train - feature_mean) / feature_std
X_val = (X_val - feature_mean) / feature_std
X_test = (X_test - feature_mean) / feature_std


# Convert to PyTorch tensors

X_train = torch.tensor(
    X_train, dtype=torch.float32, device=DEVICE
)

X_val = torch.tensor(
    X_val, dtype=torch.float32, device=DEVICE
)

X_test = torch.tensor(
    X_test, dtype=torch.float32, device=DEVICE
)

y_train = torch.tensor(
    y_train, dtype=torch.float32, device=DEVICE
)

y_val = torch.tensor(
    y_val, dtype=torch.float32, device=DEVICE
)

y_test = torch.tensor(
    y_test, dtype=torch.float32, device=DEVICE
)


# --------------------------------------------------
# 5. MODEL TRAINING FUNCTION
# --------------------------------------------------

def train_model(hidden_dims, model_name):

    print(f"\nTraining {model_name}...")

    model = HousePriceModel(
        input_dim=8,
        hidden_dims=hidden_dims
    ).to(DEVICE)

    loss_function = nn.MSELoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    train_losses = []
    val_losses = []

    best_val_loss = float("inf")
    best_state = None

    for epoch in range(EPOCHS):

        # Training phase
        model.train()

        optimizer.zero_grad()

        predictions = model(X_train)

        train_loss = loss_function(
            predictions, y_train
        )

        train_loss.backward()
        optimizer.step()

        # Validation phase
        model.eval()

        with torch.no_grad():

            val_predictions = model(X_val)

            val_loss = loss_function(
                val_predictions, y_val
            )

        train_losses.append(train_loss.item())
        val_losses.append(val_loss.item())

        # Save best validation model
        if val_loss.item() < best_val_loss:

            best_val_loss = val_loss.item()

            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }

        if (epoch + 1) % 10 == 0:

            print(
                f"Epoch [{epoch + 1}/{EPOCHS}] "
                f"Train Loss: {train_loss.item():.4f} "
                f"Validation Loss: {val_loss.item():.4f}"
            )

    model.load_state_dict(best_state)

    print("Best Validation MSE:", best_val_loss)

    return model, train_losses, val_losses, best_val_loss


# --------------------------------------------------
# 6. TRAIN BASELINE MODEL
# --------------------------------------------------

baseline_model, baseline_train, baseline_val, baseline_score = (
    train_model((64, 32), "Baseline Model")
)


# --------------------------------------------------
# 7. TRAIN IMPROVED MODEL
# --------------------------------------------------

improved_model, improved_train, improved_val, improved_score = (
    train_model((128, 64, 32), "Improved Model")
)


# --------------------------------------------------
# 8. SELECT BEST MODEL USING VALIDATION DATA
# --------------------------------------------------

if improved_score < baseline_score:

    best_model = improved_model
    best_hidden_dims = (128, 64, 32)
    best_name = "Improved Model"

else:

    best_model = baseline_model
    best_hidden_dims = (64, 32)
    best_name = "Baseline Model"

print("\nSelected Model:", best_name)


# --------------------------------------------------
# 9. FINAL TEST EVALUATION
# --------------------------------------------------

best_model.eval()

with torch.no_grad():

    test_predictions = best_model(X_test).cpu().numpy()

actual_values = y_test.cpu().numpy()

mse = mean_squared_error(
    actual_values, test_predictions
)

rmse = np.sqrt(mse)

mae = mean_absolute_error(
    actual_values, test_predictions
)

print("\nFinal Test Results")
print("------------------")
print(f"MSE:  {mse:.6f}")
print(f"RMSE: {rmse:.6f}")
print(f"MAE:  {mae:.6f}")

print(f"\nApproximate RMSE: ${rmse * 100000:,.2f}")
print(f"Approximate MAE:  ${mae * 100000:,.2f}")


# --------------------------------------------------
# 10. SAVE MODEL CHECKPOINT
# --------------------------------------------------

checkpoint = {

    "state_dict": best_model.state_dict(),

    "input_dim": 8,

    "hidden_dims": best_hidden_dims,

    "feature_names": feature_names,

    "feature_mean": feature_mean.tolist(),

    "feature_std": feature_std.tolist(),

    "target_unit": "$100,000"

}

torch.save(
    checkpoint,
    "models/house_price_model.pth"
)

print("\nModel saved successfully!")


# --------------------------------------------------
# 11. SAVE METRICS
# --------------------------------------------------

metrics = {

    "selected_model": best_name,

    "test_mse": float(mse),

    "test_rmse": float(rmse),

    "test_mae": float(mae),

    "approximate_rmse_dollars": float(rmse * 100000),

    "approximate_mae_dollars": float(mae * 100000)

}

with open("reports/metrics.json", "w") as file:

    json.dump(metrics, file, indent=4)


# --------------------------------------------------
# 12. TRAINING LOSS GRAPH
# --------------------------------------------------

plt.figure(figsize=(10, 6))

plt.plot(
    baseline_train,
    label="Baseline Training Loss"
)

plt.plot(
    improved_train,
    label="Improved Training Loss"
)

plt.xlabel("Epoch")
plt.ylabel("MSE Loss")

plt.title("Training Loss Comparison")

plt.legend()
plt.grid(True)

plt.savefig(
    "reports/training_loss_comparison.png"
)

plt.close()


# --------------------------------------------------
# 13. ACTUAL VS PREDICTED GRAPH
# --------------------------------------------------

plt.figure(figsize=(8, 6))

plt.scatter(
    actual_values,
    test_predictions,
    alpha=0.4
)

min_value = min(
    actual_values.min(),
    test_predictions.min()
)

max_value = max(
    actual_values.max(),
    test_predictions.max()
)

plt.plot(
    [min_value, max_value],
    [min_value, max_value],
    linestyle="--"
)

plt.xlabel("Actual House Prices ($100,000 units)")
plt.ylabel("Predicted House Prices ($100,000 units)")

plt.title("Actual vs Predicted House Prices")

plt.grid(True)

plt.savefig(
    "reports/actual_vs_predicted.png"
)

plt.close()


# --------------------------------------------------
# 14. SAMPLE PREDICTIONS
# --------------------------------------------------

print("\nSample Predictions")
print("------------------")

for actual, predicted in zip(
    actual_values[:5],
    test_predictions[:5]
):

    print(
        f"Actual: {actual[0]:.3f} | "
        f"Predicted: {predicted[0]:.3f}"
    )


print("\nProject training completed successfully!")
