
import torch
import numpy as np

from model import HousePriceModel


# --------------------------------------------------
# 1. DEVICE
# --------------------------------------------------

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# --------------------------------------------------
# 2. LOAD TRAINED MODEL
# --------------------------------------------------

checkpoint = torch.load(
    "models/house_price_model.pth",
    map_location=DEVICE,
    weights_only=True
)

model = HousePriceModel(
    input_dim=checkpoint["input_dim"],
    hidden_dims=tuple(checkpoint["hidden_dims"])
).to(DEVICE)

model.load_state_dict(checkpoint["state_dict"])

model.eval()


# --------------------------------------------------
# 3. INPUT HOUSE FEATURES
# --------------------------------------------------

# Order:
# MedInc, HouseAge, AveRooms, AveBedrms,
# Population, AveOccup, Latitude, Longitude

house_features = np.array([[
    3.5,
    25,
    5,
    1,
    1000,
    3,
    34.05,
    -118.25
]], dtype=np.float32)


# --------------------------------------------------
# 4. APPLY TRAINING STANDARDIZATION
# --------------------------------------------------

feature_mean = np.array(
    checkpoint["feature_mean"]
)

feature_std = np.array(
    checkpoint["feature_std"]
)

scaled_features = (
    house_features - feature_mean
) / feature_std


input_tensor = torch.tensor(
    scaled_features,
    dtype=torch.float32,
    device=DEVICE
)


# --------------------------------------------------
# 5. PREDICT
# --------------------------------------------------

with torch.no_grad():

    prediction = model(input_tensor)

predicted_value = prediction.item()

predicted_dollars = predicted_value * 100000


# --------------------------------------------------
# 6. DISPLAY RESULT
# --------------------------------------------------

print("\nHouse Price Prediction")
print("----------------------")

print(
    f"Predicted Value: {predicted_value:.4f} "
    "($100,000 units)"
)

print(
    f"Approximate House Price: ${predicted_dollars:,.2f}"
)
