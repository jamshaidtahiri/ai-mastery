import json, os, time, urllib.request, numpy as np, matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
d = load_digits(); X = (d.images / 16).astype(np.float32); y = d.target          # 1,797 digits, 8 x 8, brightness 0 to 1
Xtr, Xtmp, ytr, ytmp = train_test_split(X, y, test_size=0.4, random_state=0, stratify=y)
Xva, Xte, yva, yte = train_test_split(Xtmp, ytmp, test_size=0.5, random_state=0, stratify=ytmp)   # the same split as Lesson 24
print("train", len(Xtr), "| validation", len(Xva), "| test", len(Xte))
F = "data/vit-digits.json"
if not os.path.exists(F):                              # Colab or a copy without the data folder: fetch once
    os.makedirs("data", exist_ok=True); urllib.request.urlretrieve("https://raw.githubusercontent.com/jamshaidtahiri/ai-mastery/main/notebooks/" + F, F)
M = json.load(open(F)); cfg = M["cfg"]; print("the course's ViT:", cfg)
