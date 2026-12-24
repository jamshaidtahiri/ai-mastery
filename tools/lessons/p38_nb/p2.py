def temb(t, n=64):                                     # the step as sines and cosines, the Transformer's position code (section 4)
    f = torch.exp(-math.log(10000) * torch.arange(n // 2) / (n // 2)); a = t[:, None].float() * f[None]
    return torch.cat([a.sin(), a.cos()], 1)
class Denoiser(nn.Module):                             # the paper used a U-Net on 32 x 32 pictures; 8 x 8 digits need only a small MLP
    def __init__(s, h=256):
        super().__init__(); s.lab = nn.Embedding(10, 32)
        s.net = nn.Sequential(nn.Linear(160, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, 64))
    def forward(s, x, t, c): return s.net(torch.cat([x, temb(t), s.lab(c)], 1))
def train(target, steps=20000):
    """Algorithm 1: pick a digit, a step t and noise; build x_t in one jump; teach the network to predict the target."""
    torch.manual_seed(0); m = Denoiser(); opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=0.0); g = torch.Generator().manual_seed(0)
    Xt, Yt = torch.tensor(Xtr), torch.tensor(ytr); t0 = time.time()
    for step in range(1, steps + 1):
        for pg in opt.param_groups: pg["lr"] = 1e-3 * (0.5 * (1 + math.cos(math.pi * step / steps)) * 0.95 + 0.05)
        i = torch.randint(len(Xt), (128,), generator=g); x0, c = Xt[i], Yt[i]
        t = torch.randint(0, T, (128,), generator=g); eps = torch.randn(x0.shape, generator=g)
        xt = abar[t].sqrt()[:, None] * x0 + (1 - abar[t]).sqrt()[:, None] * eps
        loss = F.mse_loss(m(xt, t, c), eps if target == "eps" else x0); opt.zero_grad(); loss.backward(); opt.step()
    print(f"trained to predict {target}: {time.time() - t0:.0f} s, last loss {loss.item():.4f}"); return m
print("weights", sum(p.numel() for p in Denoiser().parameters()))
