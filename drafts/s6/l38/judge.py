import sys, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.argv = ["x", "0"]; from ddpm import Xtr, ytr, Xte, yte
def cnn(): return nn.Sequential(nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Flatten(), nn.Linear(64, 10))
torch.manual_seed(0); J = cnn(); opt = torch.optim.Adam(J.parameters(), 3e-3); Xa = torch.tensor(Xtr).view(-1, 1, 8, 8); Ya = torch.tensor(ytr)
for ep in range(200):
    perm = torch.randperm(len(Xa))
    for i in range(0, len(Xa), 64): b = perm[i:i + 64]; l = F.cross_entropy(J(Xa[b]), Ya[b]); opt.zero_grad(); l.backward(); opt.step()
J.eval()
def judge(xs, c):
    with torch.no_grad(): p = F.softmax(J(torch.tensor(xs, dtype=torch.float32).view(-1, 1, 8, 8)), 1)
    c = torch.tensor(c); return (p.argmax(1) == c).float().mean().item(), [(p.argmax(1)[c == k] == k).float().mean().item() for k in range(10)]
if __name__ == "__main__":
    c = np.repeat(np.arange(10), 50)
    for f in ("samples.npy", "samples_x0.npy"):
        a, per = judge(np.load(f), c); print(f, round(a, 3), [round(v, 2) for v in per])
    xs = np.load("samples_x0.npy"); D = torch.cdist(torch.tensor(xs), torch.tensor(Xtr)).min(1).values; print("x0 nn median", D.median().item(), "std of pixels", xs.std(), np.load("samples.npy").std(), Xtr.std())
