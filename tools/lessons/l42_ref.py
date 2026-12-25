import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, json, re
torch.set_num_threads(4)
Z = np.load("/home/claude/am2/notebooks/data/charlm-shakespeare-int8.npz")
cfg = json.loads(str(Z["cfg"])); CH = str(Z["chars"]); STOI = {c: i for i, c in enumerate(CH)}
class RMSNorm(nn.Module):
    def __init__(s, d, eps=1e-5): super().__init__(); s.w = nn.Parameter(torch.ones(d)); s.eps = eps
    def forward(s, x): return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + s.eps) * s.w
def rope_tables(n, hd, base=10000.0):
    inv = base ** (-torch.arange(0, hd, 2).float() / hd); ang = torch.arange(n).float()[:, None] * inv[None]; return ang.cos(), ang.sin()
def rope(x, cos, sin):
    x1, x2 = x[..., 0::2], x[..., 1::2]; c, s = cos[: x.shape[2]], sin[: x.shape[2]]
    return torch.stack((x1 * c - x2 * s, x1 * s + x2 * c), -1).flatten(-2)
class Block(nn.Module):
    def __init__(s, d, h, ff):
        super().__init__(); s.h = h; s.n1, s.n2 = RMSNorm(d), RMSNorm(d)
        s.q, s.k, s.v, s.o = (nn.Linear(d, d, bias=False) for _ in range(4))
        s.gate, s.up = nn.Linear(d, ff, bias=False), nn.Linear(d, ff, bias=False); s.down = nn.Linear(ff, d, bias=False)
    def forward(s, x, cos, sin):
        B, T, D = x.shape; hd = D // s.h; a = s.n1(x)
        q = rope(s.q(a).view(B, T, s.h, hd).transpose(1, 2), cos, sin); k = rope(s.k(a).view(B, T, s.h, hd).transpose(1, 2), cos, sin)
        v = s.v(a).view(B, T, s.h, hd).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True); x = x + s.o(y.transpose(1, 2).reshape(B, T, D))
        b = s.n2(x); return x + s.down(F.silu(s.gate(b)) * s.up(b))
class CharLM(nn.Module):
    def __init__(s, vocab, d=128, h=4, ff=344, layers=4, ctx=128):
        super().__init__(); s.ctx = ctx; s.emb = nn.Embedding(vocab, d)
        s.blocks = nn.ModuleList(Block(d, h, ff) for _ in range(layers)); s.norm = RMSNorm(d)
        cos, sin = rope_tables(ctx, d // h); s.register_buffer("cos", cos); s.register_buffer("sin", sin)
    def forward(s, idx):
        x = s.emb(idx)
        for b in s.blocks: x = b(x, s.cos, s.sin)
        return s.norm(x) @ s.emb.weight.T
def load():
    net = CharLM(len(CH), **cfg); sd = {}
    for k in Z.files:
        if k.endswith(".q"): sd[k[:-2]] = torch.tensor(Z[k].astype(np.float32) * Z[k[:-2] + ".s"][:, None])
        elif k.endswith(".w"): sd[k] = torch.tensor(Z[k])
    sd["cos"], sd["sin"] = net.cos, net.sin
    net.load_state_dict(sd); return net
VAL = bytes(Z["val"]).decode(); VID = torch.tensor([STOI[c] for c in VAL])
@torch.no_grad()
def val_loss(net, n=60):
    x = torch.stack([VID[i * 128:(i + 1) * 128] for i in range(n)]); y = torch.stack([VID[i * 128 + 1:(i + 1) * 128 + 1] for i in range(n)])
    return F.cross_entropy(net(x).flatten(0, 1), y.flatten()).item()
@torch.no_grad()
def sample(net, prompts, n=80, T=1.0, seed=0):
    g = torch.Generator().manual_seed(seed); ids = torch.tensor([[STOI[c] for c in p] for p in prompts])
    for _ in range(n):
        lg = net(ids[:, -net.ctx:])[:, -1] / T
        ids = torch.cat([ids, torch.multinomial(F.softmax(lg, -1), 1, generator=g)], 1)
    L = len(prompts[0]); return ["".join(CH[i] for i in r[L:]) for r in ids.tolist()]
GOOD = set("love loves loved loving joy sweet fair good gentle happy merry kind dear grace blessed honest noble friend peace hope smile".split())
BAD = set("death dead die dies hate grief woe kill killed foul blood bloody villain curse cursed fear hell traitor poison murder".split())
def score(text):
    w = re.findall(r"[a-z]+", text.lower()); return sum(x in GOOD for x in w) - sum(x in BAD for x in w)
def seq_logp(net, prompt_ids, cont_ids):
    """Sum of log-probs of each continuation given its prompt. prompt_ids, cont_ids: B x P, B x C."""
    full = torch.cat([prompt_ids, cont_ids], 1); lg = net(full[:, :-1]); P = prompt_ids.shape[1]
    lp = F.log_softmax(lg[:, P - 1:], -1); return lp.gather(-1, cont_ids[..., None])[..., 0].sum(-1)
import os
from lm import *; import time, random, copy, sys
rows = json.load(open("pairs.json")); random.Random(0).shuffle(rows)
D = [dict(prompt=r["prompt"], c=r["a"] if r["sa"] > r["sb"] else r["b"], r=r["b"] if r["sa"] > r["sb"] else r["a"]) for r in rows if r["sa"] != r["sb"]]
tr, te = D[:640], D[640:]
enc = lambda s: torch.tensor([STOI[c] for c in s])
def batches(data, B, seed):
    g = random.Random(seed); idx = list(range(len(data))); g.shuffle(idx)
    for i in range(0, len(idx) - B + 1, B): yield [data[j] for j in idx[i:i + B]]
def lp_pair(net, bt):
    # group by prompt length: pad not needed if we compute per-row; prompts differ in length, so loop over rows grouped
    out_c, out_r = [], []
    for x in bt:
        P = enc(x["prompt"])[None]; out_c.append(seq_logp(net, P, enc(x["c"])[None])); out_r.append(seq_logp(net, P, enc(x["r"])[None]))
    return torch.cat(out_c), torch.cat(out_r)
NAMES = ["ROMEO:\n", "JULIET:\n", "LUCIO:\n", "BRUTUS:\n", "GLOUCESTER:\n", "MENENIUS:\n"]
@torch.no_grad()
def judge(net, per=100, seed=7, bestof=None):
    ss, outs_all = [], []
    for i, p in enumerate(NAMES):
        outs = sample(net, [p] * (per * (bestof[1] if bestof else 1)), n=100, seed=seed * 1000 + i)
        if bestof:
            rm, k = bestof; outs = [max(outs[j:j + k], key=rm) for j in range(0, len(outs), k)]
        outs_all += outs; ss += [score(o) for o in outs]
    ss = np.array(ss); return dict(mean=float(ss.mean()), pos=float((ss > 0).mean()), neg=float((ss < 0).mean())), outs_all
@torch.no_grad()
def kl_est(net, ref, outs_prompts):
    tot = 0; n = 0
    for p, o in outs_prompts:
        P = enc(p)[None]; c = enc(o)[None]; tot += (seq_logp(net, P, c) - seq_logp(ref, P, c)).item(); n += 1
    return tot / n
def pref_acc(net, ref, data):
    with torch.no_grad():
        pc, pr = lp_pair(net, data); rc, rr = lp_pair(ref, data)
    return float(((pc - rc) - (pr - rr) > 0).float().mean())
def train(kind, beta=0.1, epochs=2, lr=1e-4, B=16, seed=0):
    torch.manual_seed(seed); ref = load(); net = load(); ref.eval()
    opt = torch.optim.Adam(net.parameters(), lr=lr); t = time.time(); step = 0
    for ep in range(epochs):
        for bt in batches(tr, B, seed * 10 + ep):
            pc, pr = lp_pair(net, bt)
            if kind == "sft": loss = -pc.mean() / 100
            else:
                with torch.no_grad(): rc, rr = lp_pair(ref, bt)
                loss = -F.logsigmoid(beta * ((pc - rc) - (pr - rr))).mean()
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); step += 1
    return net, ref, time.time() - t, step
if __name__ == "__main__":
    res = json.load(open("res.json")) if os.path.exists("res.json") else {}

from lm import *; import time, random
net = load()
names = ["ROMEO:", "JULIET:", "MENENIUS:", "LUCIO:", "First Citizen:", "DUKE VINCENTIO:", "QUEEN ELIZABETH:", "GLOUCESTER:", "BRUTUS:", "CORIOLANUS:", "KING HENRY VI:", "PETRUCHIO:"]
t = time.time(); rows = []
for r in range(2):
    for i, n in enumerate(names):
        p = n + "\n"; outs = sample(net, [p] * 128, n=100, seed=100 * r + i)
        for a, b in zip(outs[0::2], outs[1::2]): rows.append(dict(prompt=p, a=a, b=b, sa=score(a), sb=score(b)))
print(len(rows), time.time() - t)
json.dump(rows, open("pairs.json", "w"))
d = [r for r in rows if r["sa"] != r["sb"]]; print("informative pairs", len(d))
