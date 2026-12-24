"""The paper's choice tested at toy size: predict the noise (epsilon, the paper's simple loss) or predict the clean digit x0 directly.
Same network, same steps; judged by the same CNN as eval.py."""
import sys, json, math, time, torch, numpy as np, torch.nn.functional as F
sys.argv = ["x", "20000", "2"]; from ddpm import Denoiser, Xtr, ytr, abar, alpha, beta, T
torch.set_num_threads(2)
def train(target, steps=20000):
    torch.manual_seed(0); m = Denoiser(); opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=0.0); g = torch.Generator().manual_seed(0)
    Xt, Yt = torch.tensor(Xtr), torch.tensor(ytr)
    for step in range(1, steps + 1):
        for pg in opt.param_groups: pg["lr"] = 1e-3 * (0.5 * (1 + math.cos(math.pi * step / steps)) * 0.95 + 0.05)
        i = torch.randint(len(Xt), (128,), generator=g); x0, c = Xt[i], Yt[i]; t = torch.randint(0, T, (128,), generator=g); eps = torch.randn(x0.shape, generator=g)
        xt = torch.sqrt(abar[t])[:, None] * x0 + torch.sqrt(1 - abar[t])[:, None] * eps
        loss = F.mse_loss(m(xt, t, c), eps if target == "eps" else x0); opt.zero_grad(); loss.backward(); opt.step()
    return m
@torch.no_grad()
def sample_x0(m, c, g):
    x = torch.randn(len(c), 64, generator=g)
    for t in range(T - 1, -1, -1):
        x0 = m(x, torch.full((len(c),), t), c).clamp(-1, 1)
        if t == 0: x = x0; break
        ab, abp = abar[t], abar[t - 1]          # posterior mean of q(x_{t-1} | x_t, x0), the paper's equation 7
        mean = (torch.sqrt(abp) * beta[t] / (1 - ab)) * x0 + (torch.sqrt(alpha[t]) * (1 - abp) / (1 - ab)) * x
        x = mean + torch.sqrt(beta[t]) * torch.randn(x.shape, generator=g)
    return x.clamp(-1, 1)
m = train("x0"); torch.save(m.state_dict(), "ddpm_x0.pt")
g = torch.Generator().manual_seed(1); c = torch.arange(10).repeat_interleave(50); xs = sample_x0(m, c, g); np.save("samples_x0.npy", xs.numpy()); print("done")
