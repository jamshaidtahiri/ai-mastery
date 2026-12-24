"""Lesson 38: DDPM (Ho, Jain and Abbeel, 2020) at toy size on sklearn's 8 x 8 digits, with the paper's T = 1000 and
linear betas from 1e-4 to 0.02. The denoiser is a small MLP told the step (sinusoidal embedding) and the digit wanted."""
import sys, json, time, math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
torch.set_num_threads(int(sys.argv[2]) if len(sys.argv) > 2 else 4)
d = load_digits(); X = (d.images / 16 * 2 - 1).astype(np.float32).reshape(-1, 64); y = d.target   # pixels in [-1, 1]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=0, stratify=y)
T = 1000; beta = torch.linspace(1e-4, 0.02, T); alpha = 1 - beta; abar = torch.cumprod(alpha, 0)
def temb(t, n=64):
    f = torch.exp(-math.log(10000) * torch.arange(n // 2) / (n // 2)); a = t[:, None].float() * f[None]
    return torch.cat([a.sin(), a.cos()], 1)
class Denoiser(nn.Module):
    def __init__(s, h=256):
        super().__init__(); s.lab = nn.Embedding(10, 32)
        s.net = nn.Sequential(nn.Linear(64 + 64 + 32, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, 64))
    def forward(s, x, t, c): return s.net(torch.cat([x, temb(t), s.lab(c)], 1))
@torch.no_grad()
def sample(m, c, g, keep=()):
    """Algorithm 2: start from pure noise and remove the predicted noise step by step, adding a little fresh noise (sigma^2 = beta)."""
    x = torch.randn(len(c), 64, generator=g); snaps = {}
    for t in range(T - 1, -1, -1):
        tt = torch.full((len(c),), t); eps = m(x, tt, c)
        x = (x - beta[t] / torch.sqrt(1 - abar[t]) * eps) / torch.sqrt(alpha[t])
        if t > 0: x = x + torch.sqrt(beta[t]) * torch.randn(x.shape, generator=g)
        if t in keep: snaps[t] = x.clone()
    return x.clamp(-1, 1), snaps
if __name__ == "__main__":
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    torch.manual_seed(0); m = Denoiser(); print("weights", sum(p.numel() for p in m.parameters()), flush=True)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=0.0); g = torch.Generator().manual_seed(0)
    Xt, Yt = torch.tensor(Xtr), torch.tensor(ytr); t0 = time.time(); log = []
    for step in range(1, steps + 1):
        for pg in opt.param_groups: pg["lr"] = 1e-3 * (0.5 * (1 + math.cos(math.pi * step / steps)) * 0.95 + 0.05)
        i = torch.randint(len(Xt), (128,), generator=g); x0, c = Xt[i], Yt[i]
        t = torch.randint(0, T, (128,), generator=g); eps = torch.randn(x0.shape, generator=g)       # Algorithm 1
        xt = torch.sqrt(abar[t])[:, None] * x0 + torch.sqrt(1 - abar[t])[:, None] * eps
        loss = F.mse_loss(m(xt, t, c), eps); opt.zero_grad(); loss.backward(); opt.step()
        if step % 2000 == 0: log.append((step, round(loss.item(), 4), round(time.time() - t0))); print(log[-1], flush=True)
    torch.save({"state": m.state_dict(), "log": log}, "ddpm.pt")
