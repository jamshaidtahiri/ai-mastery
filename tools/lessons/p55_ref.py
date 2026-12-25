import json, numpy as np, sys, time
sys.path.insert(0, "/home/user/s9")
from rk import *
D, Q = load(); C = build_chunks(D, chunk_fixed, size=200); T = [c["text"] for c in C]; D_by = {d["id"]: d for d in D}
tf = TfIdf(T); ls = LSA(tf, 128); WV = ls.word_vectors().astype(np.float32)
tokv = [np.array(sorted({tf.ix[w] for w in tokens(t) if w in tf.ix}), int) for t in T]
def kmeans(X, k, iters=10, seed=0):
    rng = np.random.default_rng(seed); Cn = X[rng.choice(len(X), k, replace=False)].copy()
    for _ in range(iters):
        a = np.argmax(X @ Cn.T, 1)
        for j in range(k):
            m = X[a == j]
            if len(m): c = m.mean(0); Cn[j] = c / np.linalg.norm(c)
    return Cn, np.argmax(X @ Cn.T, 1)
TV = np.concatenate([WV[v] for v in tokv]); off = np.cumsum([0] + [len(v) for v in tokv])
Cn, a = kmeans(TV, 256); res = TV - Cn[a]; lim = np.quantile(np.abs(res), 0.99)
def compress(bits):
    if bits == 0: rec = Cn[a].copy()
    elif bits == 1: rec = Cn[a] + np.where(res > 0, 0.5, -0.5) * lim * 0.5
    else: rec = Cn[a] + np.array([-0.75, -0.25, 0.25, 0.75])[np.digitize(res, np.array([-0.5, 0, 0.5]) * lim)] * lim
    return rec / np.linalg.norm(rec, axis=1, keepdims=True)
def scorer(TVx):
    def s(q):
        qi = [tf.ix[w] for w in set(tokens(q)) if w in tf.ix]
        if not qi: return np.zeros(len(T))
        S = WV[qi] @ TVx.T
        return np.array([S[:, off[i]:off[i + 1]].max(1).sum() if off[i + 1] > off[i] else 0 for i in range(len(T))])
    return s
R = {"vectors": int(len(TV)), "centres": 256}
full = scorer(TV); base = evaluate(C, Q, D, full)
R["full"] = dict(hit1=base["hit@1"], hit5=base["hit@5"], bytes=int(len(TV) * 128 * 4))
tops = [set(np.argsort(-full(q["question"]))[:10]) for q in Q]
for bits in (0, 1, 2):
    rec = compress(bits); sc = scorer(rec); r = evaluate(C, Q, D, sc)
    ov = np.mean([len(t & set(np.argsort(-sc(q["question"]))[:10])) / 10 for t, q in zip(tops, Q)])
    R[f"bits{bits}"] = dict(hit1=r["hit@1"], hit5=r["hit@5"], cos=round(float(np.mean(np.sum(rec * TV, 1))), 4), overlap10=round(float(ov), 3), bytes=int(len(TV) * (1 + 128 * bits // 8)))
    print(bits, R[f"bits{bits}"], flush=True)
print(R["full"]); json.dump(R, open("/home/user/s9/p55/r.json", "w"), indent=1)
