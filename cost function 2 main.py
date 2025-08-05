import numpy as np
import matplotlib.pyplot as plt
import os
# %matplotlib widget
from mpl_toolkits.mplot3d import Axes3D

# Ensure the correct Matplotlib mode
plt.ion()  # Interactive mode ON

# Import functions from lab_utils_uni
from lab_utils_uni import plt_stationary, plt_update_oneclick

# Use deep learning style for plots
plt.style.use(r"C:\Users\gauta\OneDrive\venv python\supervised ml\deeplearning.mplstyle")


# Training data
x_train = np.array([1.0, 2.0])  # (size in 1000 square feet)
y_train = np.array([3.0, 4.0])  # (price in 1000s of dollars)

def compute_cost(x, w, y, b):
    """Computes the cost function for linear regression."""
    # Number of training examples
    m = x.shape[0]
    cost_sum = 0

    for i in range(m):
        f_wb = w * x[i] + b
        cost = (f_wb - y[i]) ** 2  # Squared error
        cost_sum += cost
    
    total_cost = (1 / (2 * m)) * cost_sum  # Compute average cost
    return total_cost

plt.intuition(x_train,y_train)

# Updated training data for visualization
x_train = np.array([1.0, 1.7, 2.0, 2.5, 3.0, 3.2])  
y_train = np.array([250, 300, 480, 430, 630, 730])

# Close previous plots
plt.close('all')

# Generate stationary plot
fig, ax, dyn_items = plt_stationary(x_train, y_train)

# Attach interactive update functionality
updater = plt_update_oneclick(fig, ax, x_train, y_train, dyn_items)
soup_bowl()
