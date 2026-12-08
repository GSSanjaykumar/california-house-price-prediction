
# California House Price Prediction using PyTorch

A deep learning regression project that predicts median house values using the California Housing dataset and PyTorch.

## Project Overview

This project implements neural networks to predict house prices using eight numerical features.

Two neural network architectures are trained and compared. The best architecture is selected using validation loss and evaluated on a separate test dataset.

## Technologies Used

- Python
- PyTorch
- NumPy
- Pandas
- Scikit-learn
- Matplotlib

## Dataset

California Housing Dataset

Dataset contains 20,640 samples and 8 input features.

### Features

1. MedInc - Median income
2. HouseAge - Median house age
3. AveRooms - Average rooms
4. AveBedrms - Average bedrooms
5. Population - Population
6. AveOccup - Average occupancy
7. Latitude - Latitude
8. Longitude - Longitude

Target: Median house value, measured in units of $100,000.

## Neural Network Architectures

### Baseline Model

Input (8)
   ↓
Linear (8 → 64)
   ↓
ReLU
   ↓
Linear (64 → 32)
   ↓
ReLU
   ↓
Linear (32 → 1)
   ↓
Prediction

### Improved Model

Input (8)
   ↓
Linear (8 → 128)
   ↓
ReLU
   ↓
Linear (128 → 64)
   ↓
ReLU
   ↓
Linear (64 → 32)
   ↓
ReLU
   ↓
Linear (32 → 1)
   ↓
Prediction

## Data Preprocessing

- 70% training data
- 15% validation data
- 15% testing data
- Feature standardization
- Training-only scaling statistics to avoid data leakage

## Training Configuration

- Loss Function: Mean Squared Error
- Optimizer: Adam
- Learning Rate: 0.001
- Epochs: 100

## Evaluation Metrics

- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- Mean Absolute Error (MAE)

Evaluation results are generated in `reports/metrics.json`.

## Project Structure

```text
california-house-price-prediction/
│
├── model.py
├── train.py
├── predict.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── models/
│   └── house_price_model.pth
│
└── reports/
    ├── metrics.json
    ├── training_loss_comparison.png
    └── actual_vs_predicted.png
```

## Installation

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd california-house-price-prediction
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Train the Model

```bash
python train.py
```

## Make Predictions

After training:

```bash
python predict.py
```

## Results

The project automatically generates:

- Training loss comparison graph
- Actual vs predicted graph
- Test evaluation metrics
- Saved trained model checkpoint

## Future Improvements

- Hyperparameter tuning
- Batch-based training with DataLoader
- Dropout and regularization experiments
- Learning rate scheduling
- Model deployment using FastAPI
- Interactive prediction dashboard

## Disclaimer

This is an educational machine learning project. Predictions are estimates based on historical dataset patterns and should not be treated as professional property valuations.


## Visualizations

### Training Loss Comparison

![Training Loss](reports/training_loss_comparison.png)

### Actual vs Predicted House Prices

![Actual vs Predicted](reports/actual_vs_predicted.png)