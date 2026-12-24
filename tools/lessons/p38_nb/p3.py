@torch.no_grad()
def sample_eps(m, c, g):
    """Algorithm 2, with sigma_t^2 = beta_t."""
    x = torch.randn(len(c), 64, generator=g)
    for t in range(T - 1, -1, -1):
        e = m(x, torch.full((len(c),), t), c)
        x = (x - beta[t] / (1 - abar[t]).sqrt() * e) / alpha[t].sqrt()
        if t > 0: x = x + beta[t].sqrt() * torch.randn(x.shape, generator=g)
    return x.clamp(-1, 1)
m_eps = train("eps")
c = torch.arange(10).repeat_interleave(50); xs_eps = sample_eps(m_eps, c, torch.Generator().manual_seed(1))
fig, ax = plt.subplots(2, 10, figsize=(10, 2.2))
for k in range(10):
    for r in range(2): ax[r, k].imshow(xs_eps[k * 50 + r].view(8, 8), cmap="gray", vmin=-1, vmax=1); ax[r, k].axis("off")
plt.show()
