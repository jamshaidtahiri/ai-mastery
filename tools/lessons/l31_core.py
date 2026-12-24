"""Lesson 31 core: the 2017 transformer block and a modern one, in plain PyTorch, and the reversal task.
Shared by l31_make_data.py and the notebook (which copies this text)."""
import math, torch, torch.nn as nn, torch.nn.functional as F

V, L, SEP = 10, 12, 10            # digits 0-9, sequences of 12, separator token 10
def make_batch(n, g):
    x = torch.randint(0, V, (n, L), generator=g)
    seq = torch.cat([x, torch.full((n, 1), SEP), x.flip(1)], 1)       # 12 digits, separator, the 12 reversed
    return seq[:, :-1], seq[:, 1:]                                     # predict each next token

def sinusoids(n, d):
    pos = torch.arange(n)[:, None].float(); i = torch.arange(0, d, 2).float()
    ang = pos / 10000 ** (i / d)
    pe = torch.zeros(n, d); pe[:, 0::2] = torch.sin(ang); pe[:, 1::2] = torch.cos(ang)
    return pe

class Block2017(nn.Module):
    """Post-norm, as in the paper: x = LayerNorm(x + Attention(x)); x = LayerNorm(x + FFN(x)). ReLU, width 4d."""
    def __init__(s, d, h):
        super().__init__(); s.h = h
        s.qkv, s.o = nn.Linear(d, 3 * d), nn.Linear(d, d)
        s.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.ReLU(), nn.Linear(4 * d, d))
        s.n1, s.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
    def forward(s, x):
        B, T, D = x.shape; q, k, v = s.qkv(x).view(B, T, 3, s.h, D // s.h).unbind(2)
        a = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True)
        x = s.n1(x + s.o(a.transpose(1, 2).reshape(B, T, D)))
        return s.n2(x + s.ff(x))

class RMSNorm(nn.Module):
    def __init__(s, d, eps=1e-6): super().__init__(); s.w = nn.Parameter(torch.ones(d)); s.eps = eps
    def forward(s, x): return s.w * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + s.eps)

def rope(x, base=10000.0):
    """Rotate each pair of numbers in a query or key by an angle that grows with position: (B, heads, T, dh)."""
    T, dh = x.shape[-2], x.shape[-1]
    inv = base ** (-torch.arange(0, dh, 2).float() / dh); ang = torch.arange(T).float()[:, None] * inv
    c, s_ = ang.cos(), ang.sin(); x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack([x1 * c - x2 * s_, x1 * s_ + x2 * c], -1).flatten(-2)

class BlockModern(nn.Module):
    """Pre-norm with RMSNorm, RoPE on queries and keys, QK-norm, grouped-query attention, SwiGLU feed-forward."""
    def __init__(s, d, h, kv=None, ff=None):
        super().__init__(); s.h, s.kv = h, kv or h; s.dh = d // h
        ff = ff or int(8 * d / 3)                              # three matrices of 8d/3 match two of 4d
        s.q, s.k, s.v = nn.Linear(d, d, bias=False), nn.Linear(d, s.kv * s.dh, bias=False), nn.Linear(d, s.kv * s.dh, bias=False)
        s.o = nn.Linear(d, d, bias=False)
        s.qn, s.kn = RMSNorm(s.dh), RMSNorm(s.dh)
        s.gate, s.up, s.down = nn.Linear(d, ff, bias=False), nn.Linear(d, ff, bias=False), nn.Linear(ff, d, bias=False)
        s.n1, s.n2 = RMSNorm(d), RMSNorm(d)
    def forward(s, x):
        B, T, D = x.shape; y = s.n1(x)
        q = s.qn(s.q(y).view(B, T, s.h, s.dh)).transpose(1, 2); k = s.kn(s.k(y).view(B, T, s.kv, s.dh)).transpose(1, 2)
        v = s.v(y).view(B, T, s.kv, s.dh).transpose(1, 2)
        q, k = rope(q), rope(k)
        rep = s.h // s.kv; k, v = k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1)   # each key-value head serves `rep` query heads
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + s.o(a.transpose(1, 2).reshape(B, T, D))
        y = s.n2(x)
        return x + s.down(F.silu(s.gate(y)) * s.up(y))

class Net(nn.Module):
    def __init__(s, kind="2017", pos="sin", layers=2, d=64, h=4, kv=None, T=2 * L + 1):
        super().__init__(); s.kind, s.pos = kind, pos
        s.emb = nn.Embedding(V + 1, d)
        if pos == "learned": s.pe = nn.Parameter(torch.randn(T, d) * 0.02)
        elif pos == "sin": s.register_buffer("pe", sinusoids(T, d))
        else: s.pe = None                                   # "none", or RoPE inside the modern block
        s.blocks = nn.ModuleList([Block2017(d, h) if kind == "2017" else BlockModern(d, h, kv) for _ in range(layers)])
        s.norm = nn.LayerNorm(d) if kind == "2017" else RMSNorm(d)
        s.head = nn.Linear(d, V + 1, bias=False)
    def forward(s, x):
        hdn = s.emb(x) + (s.pe[: x.shape[1]] if s.pe is not None else 0)
        for b in s.blocks: hdn = b(hdn)
        return s.head(hdn if s.kind == "2017" else s.norm(hdn))   # the 2017 block already ends in a norm

def train(net, steps=1500, lr=1e-3, warmup=0, seed=0, every=250):
    torch.manual_seed(seed); g = torch.Generator().manual_seed(1000 + seed)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.0, betas=(0.9, 0.98))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: min(1.0, (t + 1) / warmup) if warmup else 1.0)
    xt, yt = make_batch(2000, torch.Generator().manual_seed(99)); hist = []
    for it in range(1, steps + 1):
        x, y = make_batch(128, g)
        loss = F.cross_entropy(net(x)[:, L:].reshape(-1, V + 1), y[:, L:].reshape(-1))   # only the reversed half is scored
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
        if it % every == 0: hist.append((it, loss.item(), accuracy(net, xt, yt)))
    return hist

@torch.no_grad()
def accuracy(net, x, y):
    """Share of test sequences whose whole reversed half is right (teacher forcing: each step sees the true earlier tokens)."""
    p = net(x)[:, L:].argmax(-1)
    return (p == y[:, L:]).all(1).float().mean().item()

def params(m): return sum(p.numel() for p in m.parameters())
