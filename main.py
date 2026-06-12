import os
# Suppress TensorFlow logging
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

# 1. Define the Custom Linear Model using tf.Module
class LinearModel(tf.Module):
    def __init__(self):
        super().__init__()
        # Initialize weight randomly and bias to 0.0
        self.w = tf.Variable(tf.random.normal([]), name='weight')
        self.b = tf.Variable(tf.zeros([]), name='bias')
        
    def __call__(self, x):
        return self.w * x + self.b

# 2. Define Mean Squared Error (MSE) loss
def compute_loss(y_true, y_pred):
    return tf.reduce_mean(tf.square(y_true - y_pred))

def main():
    print("====================================================")
    print("Project 4: Training with GradientTape")
    print("Goal: Learn y = 4x + 3 using Automatic Differentiation")
    print("====================================================\n")

    # 3. Generate synthetic data with noise: y = 4x + 3 + noise
    np.random.seed(42)
    tf.random.set_seed(42)
    
    # 100 random float values in range [-2, 2]
    X = np.random.uniform(-2, 2, 100).astype(np.float32)
    noise = np.random.normal(0, 0.15, 100).astype(np.float32)
    Y = 4.0 * X + 3.0 + noise

    print(f"Generated {len(X)} synthetic points in range [-2.0, 2.0].")
    print("True function: y = 4x + 3\n")

    # 4. Initialize Model and variables
    model = LinearModel()
    print(f"Initial weight (w): {model.w.numpy():.4f}")
    print(f"Initial bias (b):   {model.b.numpy():.4f}\n")

    # Hyperparameters
    learning_rate = 0.1
    epochs = 100
    loss_history = []

    # 5. Manual Training Loop using tf.GradientTape
    print("Starting manual training loop with GradientTape...")
    for epoch in range(epochs):
        x_tensor = tf.convert_to_tensor(X, dtype=tf.float32)
        y_tensor = tf.convert_to_tensor(Y, dtype=tf.float32)
        
        # Open a GradientTape to monitor forward pass operations
        with tf.GradientTape() as tape:
            y_pred = model(x_tensor)
            loss = compute_loss(y_tensor, y_pred)
            
        # Automatically compute gradients of loss with respect to [w, b]
        dw, db = tape.gradient(loss, [model.w, model.b])
        
        # Manually update parameters using Gradient Descent
        model.w.assign_sub(learning_rate * dw)
        model.b.assign_sub(learning_rate * db)
        
        # Track loss history
        loss_history.append(loss.numpy())
        
        epoch_num = epoch + 1
        if epoch_num % 10 == 0 or epoch_num == 1:
            print(f"Epoch {epoch_num:3d}/{epochs} - loss: {loss.numpy():.4f} - w: {model.w.numpy():.4f} - b: {model.b.numpy():.4f}")

    print("Training completed.\n")

    # 6. Extract Final Parameters and Verify
    w_final = model.w.numpy()
    b_final = model.b.numpy()
    print("--- Final Parameters ---")
    print(f"True weight: 4.0000, Learned weight: {w_final:.4f}")
    print(f"True bias:   3.0000, Learned bias:   {b_final:.4f}\n")

    # 7. Inference test on unseen input (x = 5.0)
    x_test = tf.constant([5.0], dtype=tf.float32)
    y_pred_test = model(x_test).numpy()[0]
    y_true_test = 4.0 * 5.0 + 3.0
    print("--- Model Inference ---")
    print(f"Prediction for x = 5.0: {y_pred_test:.4f}")
    print(f"True target value:      {y_true_test:.4f}")
    print(f"Absolute Error:         {abs(y_pred_test - y_true_test):.4f}\n")

    # 8. Visualization
    print("Generating and saving training plots...")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Plot 1: Loss Curve
    ax1.plot(loss_history, label='MSE Loss', color='#1a73e8', linewidth=2.5)
    ax1.set_title('Training Loss Curve', fontsize=14, fontweight='bold', pad=10)
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Loss (MSE)', fontsize=12)
    ax1.grid(True, linestyle='--', alpha=0.6)
    ax1.legend(fontsize=11)

    # Plot 2: Regression fit
    ax2.scatter(X, Y, label='Synthetic Data (y = 4x + 3 + noise)', color='#e8f0fe', edgecolor='#1a73e8', alpha=0.7, s=40)
    
    # Generate points to draw lines
    x_range = np.linspace(-2, 2, 100)
    ax2.plot(x_range, 4 * x_range + 3, label='True Line (y = 4x + 3)', color='#e37400', linestyle='--', linewidth=2)
    ax2.plot(x_range, w_final * x_range + b_final, label=f'Learned Line (y = {w_final:.2f}x + {b_final:.2f})', color='#12b5cb', linewidth=2.5)
    
    ax2.set_title('Linear Regression Fit', fontsize=14, fontweight='bold', pad=10)
    ax2.set_xlabel('x', fontsize=12)
    ax2.set_ylabel('y', fontsize=12)
    ax2.grid(True, linestyle='--', alpha=0.6)
    ax2.legend(fontsize=11)

    plt.tight_layout()
    
    # Save path relative to the script directory
    script_dir = os.path.dirname(os.path.abspath(__file__))
    plot_path = os.path.join(script_dir, 'tape_results.png')
    plt.savefig(plot_path, dpi=150)
    print(f"Visualization saved to: {plot_path}")
    print("====================================================")

if __name__ == "__main__":
    main()
