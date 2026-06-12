# Project 4: Training with GradientTape

Welcome to Project 4 of the **100 Projects in 100 Days** journey! In this project, we manually train a **Linear Regression** model using TensorFlow 2's automatic differentiation utility: **`tf.GradientTape`**.

---

## 🎯 Goal
Learn the linear relationship:
$$y = 4x + 3$$
from a synthetic dataset with Gaussian noise. Instead of using Keras' high-level `model.fit()`, we implement a custom model subclassing `tf.Module` and write a manual training loop to calculate gradients and update weights using Gradient Descent.

---

## 📖 Background & Mathematical Formulation

### Automatic Differentiation and `tf.GradientTape`
To update the weights of a neural network, we need the derivative (gradient) of the loss function with respect to each weight and bias: $\frac{\partial L}{\partial w}$ and $\frac{\partial L}{\partial b}$.

TensorFlow provides **`tf.GradientTape`** to automatically trace operations and compute these gradients:
1.  **Forward Pass**: Inside the `tf.GradientTape()` context, we make predictions and calculate the loss. TensorFlow "tapes" (records) every mathematical operation performed on variables.
2.  **Backward Pass (Differentiation)**: Outside the context, we call `tape.gradient(loss, variables)`. TensorFlow traverses the recorded graph in reverse to calculate the exact derivatives.

### Gradient Descent Update
We update the parameters manually using:
$$w \leftarrow w - \eta \frac{\partial L}{\partial w}$$
$$b \leftarrow b - \eta \frac{\partial L}{\partial b}$$
where $\eta$ is the learning rate.

---

## 🛠️ Implementation Details

*   **Framework**: TensorFlow 2 (Low-Level APIs)
*   **Model**: Custom class inheriting from `tf.Module` defining $w$ and $b$ as `tf.Variable` objects.
*   **Dataset**: 100 synthetic points with $x \in [-2, 2]$ and $y = 4x + 3 + \mathcal{N}(0, 0.15)$.
*   **Loss Function**: Mean Squared Error (MSE).
*   **Optimizer**: Manual Gradient Descent updates with a learning rate of $0.1$.
*   **Epochs**: 100

---

## ⚙️ Running the Project

To run this project, execute the Python script from the workspace directory:

```bash
# Navigate to the workspace and execute main.py
python 04_gradient_tape_regression/main.py
```

### Dependencies
Only standard packages and TensorFlow are required:
```bash
pip install tensorflow numpy matplotlib
```

---

## 📊 Results & Visualization

Training the model for 100 epochs outputs loss progress and parameter estimates.

A dual-panel plot is saved as `tape_results.png`:
1.  **Training Loss Curve**: Plots the MSE loss decreasing and stabilizing over 100 epochs.
2.  **Linear Regression Fit**: Scatter plot showing the noisy synthetic data, the true relationship line ($y = 4x + 3$), and the model's learned regression line.

### Generated Visualization
![GradientTape Results](tape_results.png)
