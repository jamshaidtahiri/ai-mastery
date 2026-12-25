import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, time, json, sys
torch.set_num_threads(4)
CH = "0123456789*=+\n"; STOI = {c: i for i, c in enumerate(CH)}; P = 6; WORK = "--work" in sys.argv or __import__("os").environ.get("WORK") == "1"
A = 14 if WORK else 5   # prompt "23*45="; answer "1035\n", or with working "115+0920=1035\n"
ALL = [(a, b) for a in range(10, 100) for b in range(10, 100)]
_r = np.random.default_rng(2026); _r.shuffle(ALL); TESTP, TRAINP = ALL[:1000], ALL[1000:]     # 1,000 problems never trained on
def encode(pairs):
    pr = [f"{x}*{y}=" for x, y in pairs]
    an = [f"{x * (y % 10):03d}+{x * (y // 10) * 10:04d}={x * y:04d}\n" if WORK else f"{x * y:04d}\n" for x, y in pairs]
    return torch.tensor([[STOI[c] for c in s] for s in pr]), torch.tensor([[STOI[c] for c in s] for s in an])
def problems(n, rng):
    return encode([TRAINP[i] for i in rng.integers(0, len(TRAINP), n)])
class Block(nn.Module):
    def __init__(s, d, h):
        super().__init__(); s.h = h; s.n1, s.n2 = nn.LayerNorm(d), nn.LayerNorm(d); s.qkv = nn.Linear(d, 3 * d); s.o = nn.Linear(d, d)
        s.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
    def forward(s, x):
        B, T, D = x.shape; q, k, v = s.qkv(s.n1(x)).view(B, T, 3, s.h, D // s.h).permute(2, 0, 3, 1, 4)
        x = x + s.o(F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T, D)); return x + s.ff(s.n2(x))
class Tiny(nn.Module):
    def __init__(s, d=64, h=4, layers=2, ctx=24):
        super().__init__(); s.tok = nn.Embedding(len(CH), d); s.pos = nn.Embedding(ctx, d)
        s.blocks = nn.Sequential(*[Block(d, h) for _ in range(layers)]); s.n = nn.LayerNorm(d); s.out = nn.Linear(d, len(CH))
    def forward(s, idx):
        x = s.tok(idx) + s.pos(torch.arange(idx.shape[1])); return s.out(s.n(s.blocks(x)))
def answer_logits(net, pr, an):          # logits that predict each answer token, teacher-forced: B x A x V
    return net(torch.cat([pr, an[:, :-1]], 1))[:, P - 1:]
@torch.no_grad()
def generate(net, pr, greedy=True, gen=None):
    ids = pr
    for _ in range(A):
        lg = net(ids)[:, -1]
        nxt = lg.argmax(-1, keepdim=True) if greedy else torch.multinomial(F.softmax(lg, -1), 1, generator=gen)
        ids = torch.cat([ids, nxt], 1)
    return ids[:, P:]
TEST = encode(TESTP)
@torch.no_grad()
def accuracy(net, data=TEST):
    pr, an = data; return float((generate(net, pr)[:, -5:] == an[:, -5:]).all(1).float().mean())     # the final answer only
def sft(net, steps, lr=3e-3, B=64, seed=0, log=None):
    rng = np.random.default_rng(seed); opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.01)
    for s in range(1, steps + 1):
        pr, an = problems(B, rng); loss = F.cross_entropy(answer_logits(net, pr, an).flatten(0, 1), an.flatten())
        opt.zero_grad(); loss.backward(); opt.step()
        if log is not None and s % log == 0: print(s, round(loss.item(), 3), accuracy(net), flush=True)
    return net
from ar import *
import copy
def seq_logps(net, pr, out):          # per-token log-probs of out given pr: B x A
    lg = answer_logits(net, pr, out); return F.log_softmax(lg, -1).gather(-1, out[..., None])[..., 0]
def reward(out, an): return (out[:, -5:] == an[:, -5:]).all(1).float()
def grpo(net, steps, G=8, Q=16, lr=3e-4, beta=0.04, seed=0, log=None, hist=None):
    ref = copy.deepcopy(net).eval(); rng = np.random.default_rng(seed); g = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(net.parameters(), lr=lr); stats = []
    for s in range(1, steps + 1):
        pr, an = problems(Q, rng); pr, an = pr.repeat_interleave(G, 0), an.repeat_interleave(G, 0)
        out = generate(net, pr, greedy=False, gen=g); r = reward(out, an).view(Q, G)
        adv = ((r - r.mean(1, keepdim=True)) / (r.std(1, keepdim=True) + 1e-4)).view(-1)
        lp = seq_logps(net, pr, out)
        with torch.no_grad(): lr_ = seq_logps(ref, pr, out)
        kl = torch.exp(lr_ - lp) - (lr_ - lp) - 1                       # per-token KL estimate (always >= 0)
        loss = -(adv[:, None] * lp).mean() + beta * kl.mean()
        opt.zero_grad(); loss.backward(); opt.step()
        stats.append((float(r.mean()), float((r.std(1) > 0).float().mean())))
        if hist is not None and s % log == 0: hist.append((s, accuracy(net), float(np.mean([x[0] for x in stats[-log:]])), float(np.mean([x[1] for x in stats[-log:]]))))
    return net
def distill(net, teacher, steps, B=128, lr=3e-4, seed=0, log=None, hist=None):
    rng = np.random.default_rng(seed); g = torch.Generator().manual_seed(seed); opt = torch.optim.Adam(net.parameters(), lr=lr); teacher.eval()
    for s in range(1, steps + 1):
        pr, an = problems(B, rng); out = generate(net, pr, greedy=False, gen=g)          # the student writes its own answers
        ls = F.log_softmax(answer_logits(net, pr, out), -1)
        with torch.no_grad(): lt = F.log_softmax(answer_logits(teacher, pr, out), -1)    # the teacher grades every token
        loss = (ls.exp() * (ls - lt)).sum(-1).mean()                                    # reverse KL, student || teacher, at each position
        opt.zero_grad(); loss.backward(); opt.step()
        if hist is not None and s % log == 0: hist.append((s, accuracy(net)))
    return net
def sft_hist(net, steps, lr=3e-4, B=128, seed=0, log=None, hist=None):
    rng = np.random.default_rng(seed + 50); opt = torch.optim.Adam(net.parameters(), lr=lr)
    for s in range(1, steps + 1):
        pr, an = problems(B, rng); loss = F.cross_entropy(answer_logits(net, pr, an).flatten(0, 1), an.flatten())
        opt.zero_grad(); loss.backward(); opt.step()
        if hist is not None and s % log == 0: hist.append((s, accuracy(net)))
    return net
