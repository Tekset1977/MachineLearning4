import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import time

# --- Load and preprocess data ---
df = pd.read_csv("Housing.csv")

# Select relevant features
X = df[['area', 'bedrooms', 'bathrooms', 'stories', 'parking']].values
y = df['price'].values.reshape(-1, 1)

# Normalize inputs
scaler_X = StandardScaler()
scaler_y = StandardScaler()
X = scaler_X.fit_transform(X)
y = scaler_y.fit_transform(y)

# Split data
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

# --- Define network architecture ---
input_dim = X_train.shape[1]
hidden_dim = 8
output_dim = 1
lr = 0.01
epochs = 200

# Initialize weights and biases
np.random.seed(42)
W1 = np.random.randn(input_dim, hidden_dim)
b1 = np.zeros((1, hidden_dim))
W2 = np.random.randn(hidden_dim, output_dim)
b2 = np.zeros((1, output_dim))

# Activation function and derivative (ReLU)
def relu(z):
    return np.maximum(0, z)

def relu_derivative(z):
    return (z > 0).astype(float)

# --- Training ---
start_time = time.time()
for epoch in range(epochs):
    # Forward pass
    z1 = X_train.dot(W1) + b1
    a1 = relu(z1)
    z2 = a1.dot(W2) + b2
    y_pred = z2

    # Compute loss (MSE)
    loss = np.mean((y_pred - y_train)**2)

    # Backpropagation
    dloss = 2 * (y_pred - y_train) / y_train.shape[0]
    dW2 = a1.T.dot(dloss)
    db2 = np.sum(dloss, axis=0, keepdims=True)
    da1 = dloss.dot(W2.T)
    dz1 = da1 * relu_derivative(z1)
    dW1 = X_train.T.dot(dz1)
    db1 = np.sum(dz1, axis=0, keepdims=True)

    # Gradient descent update
    W1 -= lr * dW1
    b1 -= lr * db1
    W2 -= lr * dW2
    b2 -= lr * db2

    if (epoch + 1) % 50 == 0:
        val_pred = relu(X_val.dot(W1) + b1).dot(W2) + b2
        val_loss = np.mean((val_pred - y_val)**2)
        print(f"Epoch {epoch+1}/{epochs}, Train Loss={loss:.4f}, Val Loss={val_loss:.4f}")

end_time = time.time()
print(f"\nTraining Time: {end_time - start_time:.2f}s")
# --- Define deeper network ---
hidden_dim1 = hidden_dim2 = hidden_dim3 = 8
np.random.seed(42)
W1 = np.random.randn(input_dim, hidden_dim1)
b1 = np.zeros((1, hidden_dim1))
W2 = np.random.randn(hidden_dim1, hidden_dim2)
b2 = np.zeros((1, hidden_dim2))
W3 = np.random.randn(hidden_dim2, hidden_dim3)
b3 = np.zeros((1, hidden_dim3))
W4 = np.random.randn(hidden_dim3, output_dim)
b4 = np.zeros((1, output_dim))

lr = 0.01
epochs = 200

start_time = time.time()
for epoch in range(epochs):
    # Forward pass
    z1 = X_train.dot(W1) + b1
    a1 = relu(z1)
    z2 = a1.dot(W2) + b2
    a2 = relu(z2)
    z3 = a2.dot(W3) + b3
    a3 = relu(z3)
    z4 = a3.dot(W4) + b4
    y_pred = z4

    # Loss (MSE)
    loss = np.mean((y_pred - y_train)**2)

    # Backpropagation
    dloss = 2 * (y_pred - y_train) / y_train.shape[0]
    dW4 = a3.T.dot(dloss)
    db4 = np.sum(dloss, axis=0, keepdims=True)
    da3 = dloss.dot(W4.T)
    dz3 = da3 * relu_derivative(z3)
    dW3 = a2.T.dot(dz3)
    db3 = np.sum(dz3, axis=0, keepdims=True)
    da2 = dz3.dot(W3.T)
    dz2 = da2 * relu_derivative(z2)
    dW2 = a1.T.dot(dz2)
    db2 = np.sum(dz2, axis=0, keepdims=True)
    da1 = dz2.dot(W2.T)
    dz1 = da1 * relu_derivative(z1)
    dW1 = X_train.T.dot(dz1)
    db1 = np.sum(dz1, axis=0, keepdims=True)

    # Updates
    for W, dW, b, db in [(W1, dW1, b1, db1), (W2, dW2, b2, db2), (W3, dW3, b3, db3), (W4, dW4, b4, db4)]:
        W -= lr * dW
        b -= lr * db

    if (epoch + 1) % 50 == 0:
        val_pred = relu(relu(relu(X_val.dot(W1) + b1).dot(W2) + b2).dot(W3) + b3).dot(W4) + b4
        val_loss = np.mean((val_pred - y_val)**2)
        print(f"Epoch {epoch+1}/{epochs}, Train Loss={loss:.4f}, Val Loss={val_loss:.4f}")

end_time = time.time()
print(f"\nTraining Time: {end_time - start_time:.2f}s")
