import json, numpy as np, sys, time
sys.path.insert(0, "/home/user/s9")
from rk import *
D, Q = load(); C = build_chunks(D, chunk_fixed, size=200); T = [c["text"] for c in C]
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
Cn, a = kmeans(TV, 256)
cent_of = [a[off[i]:off[i + 1]] for i in range(len(T))]
inv = [np.array([i for i in range(len(T)) if j in set(cent_of[i])], dtype=int) for j in range(len(Cn))]   # centre -> chunks that use it
def qvecs(q): return WV[[tf.ix[w] for w in set(tokens(q)) if w in tf.ix]]
def full_maxsim(qv, i): return float((qv @ TV[off[i]:off[i + 1]].T).max(1).sum()) if off[i + 1] > off[i] else 0.0
def plaid(q, nprobe=2, tcs=0.45, ndocs=64):
    qv = qvecs(q)
    if not len(qv): return [], dict(cand=0, pruned=0, final=0)
    S = qv @ Cn.T                                                       # stage 0: question words against all centres
    cand = np.unique(np.concatenate([inv[j] for j in np.argsort(-S, 1)[:, :nprobe].ravel()]))   # stage 1: chunks near the probed centres
    keep = S.max(0) >= tcs                                               # stage 2: centroid pruning: drop centres no question word likes
    approx = np.array([S[:, np.unique(cent_of[i])[keep[np.unique(cent_of[i])]]].max(1).sum() if keep[np.unique(cent_of[i])].any() else 0 for i in cand])
    short = cand[np.argsort(-approx)[:ndocs]]                            # stage 3: centroid interaction, keep ndocs
    short = short[:max(1, ndocs // 4)] if len(short) > ndocs // 4 else short
    sc = sorted(short, key=lambda i: -full_maxsim(qv, i))                # stage 4: full MaxSim on the few left
    return sc, dict(cand=len(cand), pruned=int(keep.sum()), final=len(short))
R = {"chunks": len(T), "vectors": int(len(TV))}
fulltop = []; t0 = time.perf_counter()
for q in Q:
    qv = qvecs(q["question"]); s = np.array([full_maxsim(qv, i) for i in range(len(T))]); fulltop.append(list(np.argsort(-s)[:10]))
R["full_ms"] = round((time.perf_counter() - t0) / len(Q) * 1000, 2)
D_by = {d["id"]: d for d in D}
def hitfirst(order, q): return bool(order) and relevant(C[order[0]], q, D_by)
R["full_hit1"] = float(np.mean([relevant(C[t[0]], q, D_by) for t, q in zip(fulltop, Q)]))
R["runs"] = []
for nprobe, tcs, ndocs in [(1, 0.5, 32), (2, 0.45, 64), (4, 0.4, 128), (8, 0.3, 256)]:
    t0 = time.perf_counter(); res = [plaid(q["question"], nprobe, tcs, ndocs) for q in Q]; ms = (time.perf_counter() - t0) / len(Q) * 1000
    ov = np.mean([len(set(o[:10]) & set(f[:10])) / min(10, max(1, len(o))) if o else 0 for (o, _), f in zip(res, fulltop)])
    agree1 = np.mean([bool(o) and o[0] == f[0] for (o, _), f in zip(res, fulltop)])
    R["runs"].append(dict(nprobe=nprobe, tcs=tcs, ndocs=ndocs, cand=float(np.mean([s["cand"] for _, s in res])), centres_kept=float(np.mean([s["pruned"] for _, s in res])),
                          scored=float(np.mean([s["final"] for _, s in res])), same_first=round(float(agree1), 3), hit1=float(np.mean([hitfirst(o, q) for (o, _), q in zip(res, Q)])), ms=round(ms, 2)))
    print(R["runs"][-1], flush=True)
print(R["full_ms"], R["full_hit1"]); json.dump(R, open("/home/user/s9/p55b/r.json", "w"), indent=1)
