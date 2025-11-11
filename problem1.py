import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ---------------------------
# Load Data
# ---------------------------
data = pd.read_csv("Housing.csv")

# For demonstration, assume we're predicting price based on area (or similar)
# Replace t_u and t_c with appropriate columns from your dataset
t_u = data['area'].values  # input feature (e.g., temperature, area, etc.)
t_c = data['price'].values  # target output (e.g., actual value)

# Normalize inputs to make gradient descent stable
t_u = (t_u - t_u.mean()) / t_u.std()
t_c = (t_c - t_c.mean()) / t_c.std()

# ---------------------------
# Initialize Parameters
# ---------------------------
w1 = np.random.randn()
w2 = np.random.randn()
b = np.random.randn()

# Hyperparameters
n_epochs = 5000
learning_rates = [0.1, 0.01, 0.001, 0.0001]

# Loss function
def loss_fn(pred, target):
    return np.mean((pred - target) ** 2)

# ---------------------------
# Training Function
# ---------------------------
def train(t_u, t_c, lr):
    global w1, w2, b
    # Reinitialize weights
    w1, w2, b = np.random.randn(), np.random.randn(), np.random.randn()

    losses = []
    for epoch in range(1, n_epochs + 1):
        # Predictions
        t_p = w2 * t_u**2 + w1 * t_u + b
        
        # Compute loss
        loss = loss_fn(t_p, t_c)

        # Gradients
        grad_w1 = 2 * np.mean((t_p - t_c) * t_u)
        grad_w2 = 2 * np.mean((t_p - t_c) * t_u**2)
        grad_b  = 2 * np.mean(t_p - t_c)

        # Parameter update
        w1 -= lr * grad_w1
        w2 -= lr * grad_w2
        b  -= lr * grad_b

        # Log every 500 epochs
        if epoch % 500 == 0:
            print(f"LR={lr:.4f} | Epoch {epoch} | Loss={loss:.6f}")
            losses.append(loss)

    return loss

# ---------------------------
# Train with multiple learning rates
# ---------------------------
final_losses = {}
for lr in learning_rates:
    print(f"\nTraining with learning rate = {lr}")
    final_loss = train(t_u, t_c, lr)
    final_losses[lr] = final_loss

print("\nFinal Losses per learning rate:")
for lr, loss in final_losses.items():
    print(f"LR={lr}: {loss:.6f}")

# Pick best model (smallest loss)
best_lr = min(final_losses, key=final_losses.get)
print(f"\n✅ Best learning rate: {best_lr}")

# ---------------------------
# Compare Linear vs Nonlinear
# ---------------------------
# Linear model for baseline
w_lin, b_lin = np.polyfit(t_u, t_c, 1)
t_p_linear = w_lin * t_u + b_lin

# Nonlinear best model
t_p_nonlinear = w2 * t_u**2 + w1 * t_u + b

# Plot
plt.figure(figsize=(8,6))
plt.scatter(t_u, t_c, label='Actual Data', color='blue')
plt.plot(t_u, t_p_linear, label='Linear Model', color='red')
plt.plot(t_u, t_p_nonlinear, label='Nonlinear Model', color='green', linestyle='--')
plt.xlabel("Input (t_u)")
plt.ylabel("Target (t_c)")
plt.title("Linear vs Nonlinear Model (NumPy)")
plt.legend()
plt.show()
