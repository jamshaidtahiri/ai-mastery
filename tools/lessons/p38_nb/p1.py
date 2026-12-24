try:
    import torch
except ImportError:
    raise SystemExit("This notebook needs PyTorch. Open it in Colab, or install PyTorch on your computer.")
import math, time, numpy as np, torch.nn as nn, torch.nn.functional as F, matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
torch.set_num_threads(2); torch.manual_seed(0)
d = load_digits(); X = (d.images / 16 * 2 - 1).astype(np.float32).reshape(-1, 64); y = d.target      # pixels in [-1, 1], as in the paper
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=0, stratify=y)
T = 1000; beta = torch.linspace(1e-4, 0.02, T); alpha = 1 - beta; abar = torch.cumprod(alpha, 0)   # section 4: T = 1000, linear betas
print(len(Xtr), "training digits; sqrt(abar) at t = 1, 500, 1000:", [round(abar[t].sqrt().item(), 4) for t in (0, 499, 999)])
