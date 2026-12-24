@torch.no_grad()
def sample_x0(m, c, g):
    """Predicting the clean digit instead: step with the mean of q(x_{t-1} | x_t, x0), the paper's equation 7."""
    x = torch.randn(len(c), 64, generator=g)
    for t in range(T - 1, -1, -1):
        x0 = m(x, torch.full((len(c),), t), c).clamp(-1, 1)
        if t == 0: return x0
        ab, abp = abar[t], abar[t - 1]
        mean = (abp.sqrt() * beta[t] / (1 - ab)) * x0 + (alpha[t].sqrt() * (1 - abp) / (1 - ab)) * x
        x = mean + beta[t].sqrt() * torch.randn(x.shape, generator=g)
m_x0 = train("x0"); xs_x0 = sample_x0(m_x0, c, torch.Generator().manual_seed(1))
report("predict the digit", xs_x0)
