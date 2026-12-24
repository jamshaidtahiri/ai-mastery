"""Records the training curves shown in the Lesson 22 lab: python3 tools/lessons/l22_make_data.py
Each run: digits from scikit-learn (bundled, no download), 60/20/20 split (random_state 0, stratified), pixels / 16,
64 -> 64 -> 10 MLP with ReLU, batch 32, seed 0, 30 epochs. Per epoch: [training loss, validation accuracy, validation loss]
on the whole training and validation sets. Run on the course machine with PyTorch 2.16 on the CPU; another machine or
library version can differ in the last digits."""
import json, os, numpy as np, torch
from torch import nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

d = load_digits(); X = (d.data / 16).astype(np.float32); y = d.target
Xtr, Xtmp, ytr, ytmp = train_test_split(X, y, test_size=0.4, random_state=0, stratify=y)
Xva, Xte, yva, yte = train_test_split(Xtmp, ytmp, test_size=0.5, random_state=0, stratify=ytmp)
Xtr, Xva, Xte, ytr, yva, yte = map(torch.tensor, (Xtr, Xva, Xte, ytr, yva, yte))


def run(opt_name, lr, epochs=30, seed=0):
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 10))
    opt = (torch.optim.SGD if opt_name == "sgd" else torch.optim.Adam)(model.parameters(), lr=lr)
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(Xtr, ytr), batch_size=32, shuffle=True,
                                         generator=torch.Generator().manual_seed(seed))
    hist = []

    def record():
        model.eval()
        with torch.no_grad():
            hist.append([round(nn.functional.cross_entropy(model(Xtr), ytr).item(), 4),
                         round((model(Xva).argmax(1) == yva).float().mean().item(), 5),
                         round(nn.functional.cross_entropy(model(Xva), yva).item(), 4)])
    record()
    for _ in range(epochs):
        model.train()
        for xb, yb in loader:
            loss = nn.functional.cross_entropy(model(xb), yb)
            opt.zero_grad(); loss.backward(); opt.step()
        record()
    return hist


RUNS = [("sgd0.001", "sgd", 0.001), ("sgd0.01", "sgd", 0.01), ("sgd0.1", "sgd", 0.1), ("sgd1", "sgd", 1.0),
        ("sgd5", "sgd", 5.0), ("adam0.001", "adam", 0.001), ("adam0.01", "adam", 0.01)]
out = {name: run(o, lr) for name, o, lr in RUNS}
json.dump(out, open(os.path.join(os.path.dirname(__file__), "l22_curves.json"), "w"))
print({k: v[-1] for k, v in out.items()})
