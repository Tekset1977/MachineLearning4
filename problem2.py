import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
data = pd.read_csv("Housing.csv")

# Select features and target
features = ['area', 'bedrooms', 'bathrooms', 'stories', 'parking']
target = 'price'

X = data[features].values
y = data[target].values.reshape(-1, 1)
# Feature normalization (z-score)
X_mean, X_std = X.mean(axis=0), X.std(axis=0)
X_norm = (X - X_mean) / X_std

# Target normalization
y_mean, y_std = y.mean(), y.std()
y_norm = (y - y_mean) / y_std
#splitting
n = len(X_norm)
split = int(0.8 * n)

X_train, X_val = X_norm[:split], X_norm[split:]
y_train, y_val = y_norm[:split], y_norm[split:]

#training loop
def train_linear_regression(X_train, y_train, X_val, y_val, lr, epochs=5000):
    n_samples, n_features = X_train.shape
    W = np.random.randn(n_features, 1)
    b = np.random.randn(1)
    
    train_losses = []
    val_losses = []

    for epoch in range(1, epochs + 1):
        # Forward pass
        y_pred = X_train @ W + b
        loss = np.mean((y_pred - y_train)**2)
        #theres a divergence warning because of 0.1
        if not np.isfinite(loss):
            print(f" Divergence detected at epoch {epoch} for LR={lr}.")
            break

        # Gradients
        dW = (2/n_samples) * X_train.T @ (y_pred - y_train)
        db = (2/n_samples) * np.sum(y_pred - y_train)

        # Update
        W -= lr * dW
        b -= lr * db

        # Validation
        y_val_pred = X_val @ W + b
        val_loss = np.mean((y_val_pred - y_val)**2)

        # Report every 500 epochs
        if epoch % 500 == 0:
            print(f"LR={lr:.4f} | Epoch {epoch:5d} | Train Loss={loss:.6f} | Val Loss={val_loss:.6f}")
            train_losses.append(loss)
            val_losses.append(val_loss)

    return W, b, train_losses, val_losses
#learning rates 
learning_rates = [0.1, 0.01, 0.001, 0.0001]
results = {}

for lr in learning_rates:
    print(f"\n--- Training with Learning Rate = {lr} ---")
    W, b, train_losses, val_losses = train_linear_regression(X_train, y_train, X_val, y_val, lr)
    results[lr] = {
        'W': W,
        'b': b,
        'final_train_loss': train_losses[-1],
        'final_val_loss': val_losses[-1]
    }

print("\nFinal Validation Losses:")
for lr, res in results.items():
    print(f"LR={lr}: Train Loss={res['final_train_loss']:.6f}, Val Loss={res['final_val_loss']:.6f}")
#le mielleur 
best_lr = min(results, key=lambda lr: results[lr]['final_val_loss'])
best_model = results[best_lr]
#graphj
print(f"\n Best Learning Rate: {best_lr}")
print("Weights (W):", best_model['W'].ravel())
print("Bias (b):", best_model['b'])
plt.figure(figsize=(8,5))
for lr in learning_rates:
    _, _, train_losses, val_losses = train_linear_regression(X_train, y_train, X_val, y_val, lr)
    plt.plot(np.arange(500, 500*len(train_losses)+1, 500), val_losses, label=f"LR={lr}")

plt.xlabel("Epoch")
plt.ylabel("Validation Loss")
plt.title("Validation Loss vs Epochs for Different Learning Rates")
plt.legend()
plt.show()

