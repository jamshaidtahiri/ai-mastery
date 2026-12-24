"""Data for the Lesson 23 lab: python3 tools/lessons/l23_make_data.py
Trains the Lesson 22 digit reader (SGD, lr 1, seed 0, 30 epochs, best validation epoch kept), then rounds the weights of both
layers to 8, 6, 4, 3 and 2 bits, one scale for the whole layer ("t") or one per row ("r"), and records validation and test
accuracy and the mean absolute error of layer 1. Writes the layer-1 weights (rounded to 4 decimals) and the results."""
import copy, json, os, numpy as np, torch
from torch import nn
import torch.nn.functional as F
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

d = load_digits(); X = (d.data / 16).astype(np.float32); y = d.target
Xtr, Xtmp, ytr, ytmp = train_test_split(X, y, test_size=0.4, random_state=0, stratify=y)
Xva, Xte, yva, yte = train_test_split(Xtmp, ytmp, test_size=0.5, random_state=0, stratify=ytmp)
Xtr, Xva, Xte, ytr, yva, yte = map(torch.tensor, (Xtr, Xva, Xte, ytr, yva, yte))
torch.manual_seed(0)
model = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 10))
opt = torch.optim.SGD(model.parameters(), lr=1.0)
loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(Xtr, ytr), batch_size=32, shuffle=True,
                                     generator=torch.Generator().manual_seed(0))
best = -1
for _ in range(30):
    model.train()
    for xb, yb in loader:
        loss = F.cross_entropy(model(xb), yb); opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    with torch.no_grad():
        va = (model(Xva).argmax(1) == yva).float().mean().item()
    if va > best:
        best, state = va, copy.deepcopy(model.state_dict())
model.load_state_dict(state); model.eval()
acc = lambda m, X, y: round((m(X).argmax(1) == y).float().mean().item(), 5)


def fq(w, bits, per_row):
    qmax = 2 ** (bits - 1) - 1
    s = (w.abs().amax(1, keepdim=True) if per_row else w.abs().max()) / qmax
    return torch.round(w / s).clamp(-qmax, qmax) * s


res = {}
with torch.no_grad():
    for bits in [8, 6, 4, 3, 2]:
        for pr in [False, True]:
            m = copy.deepcopy(model)
            for layer in (m[0], m[2]):
                layer.weight.copy_(fq(layer.weight, bits, pr))
            res[f"{bits}{'r' if pr else 't'}"] = [acc(m, Xva, yva), acc(m, Xte, yte), (m[0].weight - model[0].weight).abs().mean().item()]
    res["32"] = [acc(model, Xva, yva), acc(model, Xte, yte), 0.0]
json.dump({"W": np.round(model[0].weight.detach().numpy(), 4).tolist(), "res": res}, open(os.path.join(os.path.dirname(__file__), "l23_data.json"), "w"))
print(res)
