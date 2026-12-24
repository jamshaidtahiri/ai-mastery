import os, json, struct, time, urllib.request, numpy as np, matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
d = load_digits(); X = (d.images / 16 * 2 - 1).astype(np.float32).reshape(-1, 64); y = d.target   # pixels from -1 (dark) to 1
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=0, stratify=y)        # the split the course's model trained on
F = "data/ddpm-digits.bin"
if not os.path.exists(F):                              # Colab or a copy without the data folder: fetch once
    os.makedirs("data", exist_ok=True); urllib.request.urlretrieve("https://raw.githubusercontent.com/jamshaidtahiri/ai-mastery/main/notebooks/" + F, F)
raw = open(F, "rb").read(); hl = struct.unpack("<I", raw[4:8])[0]; H = json.loads(raw[8:8 + hl])
W = {t["name"]: np.frombuffer(raw, np.float32, int(np.prod(t["shape"])), 8 + hl + t["off"]).reshape(t["shape"]) for t in H["tensors"]}
T = 1000; beta = np.linspace(1e-4, 0.02, T); alpha = 1 - beta; abar = np.cumprod(alpha)       # the paper's schedule
print("training digits", len(Xtr), "| test digits", len(Xte), "| denoiser weights", sum(v.size for v in W.values()))
def show(rows, titles=None, size=1.1):
    rows = np.atleast_2d(rows); fig, ax = plt.subplots(1, len(rows), figsize=(size * len(rows), size * 1.2))
    for i, (a, r) in enumerate(zip(np.atleast_1d(ax), rows)):
        a.imshow(r.reshape(8, 8), cmap="gray", vmin=-1, vmax=1); a.axis("off")
        if titles: a.set_title(titles[i], fontsize=8)
    plt.show()
