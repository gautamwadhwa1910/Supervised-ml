import math
import numpy as np
import matplotlib.pyplot as plt
import os

# Check if file exists
file_path = "./deeplearning.mplstyle"
if os.path.exists(file_path):
    plt.style.use(file_path)  # Use custom style
else:
    plt.style.use("ggplot")  # Fallback to default

from lab_utils_uni import plt_house_x, plt_contour_wgrad, plt_divergence, plt_gradients
