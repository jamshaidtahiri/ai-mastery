"""Data for the Lesson 24 convolution lab: six test digits and the 8 first-layer filters the small CNN learned.
Same split, seed and recipe as the notebook (Adam 0.01, batch 32, 30 epochs, best validation epoch kept)."""
import json, os, copy, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
d = load_digits(); X = (d.images / 16).astype(np.float32); y = d.target
Xtr, Xtmp, ytr, ytmp = train_test_split(X, y, test_size=0.4, random_state=0, stratify=y)
Xva, Xte, yva, yte = train_test_split(Xtmp, ytmp, test_size=0.5, random_state=0, stratify=ytmp)
Itr, Itmp = train_test_split(np.arange(len(X)), test_size=0.4, random_state=0, stratify=y)
Iva, Ite = train_test_split(Itmp, test_size=0.5, random_state=0, stratify=y[Itmp])
t = lambda a: torch.tensor(a).unsqueeze(1)
Xtr, Xva = t(Xtr), t(Xva); ytr, yva = torch.tensor(ytr), torch.tensor(yva)
torch.manual_seed(0)
m = nn.Sequential(nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Flatten(), nn.Linear(64, 10))
opt = torch.optim.Adam(m.parameters(), lr=0.01)
L = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(Xtr, ytr), batch_size=32, shuffle=True, generator=torch.Generator().manual_seed(0))
best = -1
for e in range(30):
    m.train()
    for xb, yb in L:
        loss = F.cross_entropy(m(xb), yb); opt.zero_grad(); loss.backward(); opt.step()
    m.eval()
    with torch.no_grad(): va = (m(Xva).argmax(1) == yva).float().mean().item()
    if va > best: best, st = va, copy.deepcopy(m.state_dict())
m.load_state_dict(st)
W = m[0].weight.detach()[:, 0].numpy().round(3); B = m[0].bias.detach().numpy().round(3)
pick = []
for digit in [0, 1, 3, 4, 7, 8]:
    pick.append(int(Ite[np.where(yte == digit)[0][0]]))
out = dict(digits=[dict(label=int(d.target[i]), px=d.images[i].astype(int).tolist()) for i in pick],
           learned=[dict(w=[[round(float(v), 3) for v in r] for r in W[k]], b=round(float(B[k]), 3)) for k in range(8)], best_val=round(best, 4))
json.dump(out, open(os.path.join(os.path.dirname(__file__), "l24_data.json"), "w"))
print("val", best, "digits", [d.target[i] for i in pick])
