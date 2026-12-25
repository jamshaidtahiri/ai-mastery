"""Small, readable vector indexes: brute force, IVF (k-means lists) and HNSW (layered graph). Cosine on unit vectors = dot product."""
import numpy as np, heapq, math
def kmeans(X, k, iters=20, seed=0):
    rng = np.random.default_rng(seed); C = X[rng.choice(len(X), k, replace=False)].copy()
    for _ in range(iters):
        a = np.argmax(X @ C.T, 1)
        for j in range(k):
            m = X[a == j]
            if len(m): c = m.mean(0); C[j] = c / np.linalg.norm(c)
    return C, np.argmax(X @ C.T, 1)
class IVF:
    def __init__(s, X, nlist, seed=0):
        s.X = X; s.C, a = kmeans(X, nlist, seed=seed); s.lists = [np.where(a == j)[0] for j in range(nlist)]
    def search(s, q, k=10, nprobe=4):
        cs = np.argsort(-(s.C @ q))[:nprobe]; ids = np.concatenate([s.lists[j] for j in cs])
        sc = s.X[ids] @ q; top = np.argsort(-sc)[:k]; return ids[top], len(s.C) + len(ids)
class HNSW:
    def __init__(s, X, M=8, efc=64, seed=0):
        s.X = X; s.M = M; s.M0 = 2 * M; s.efc = efc; s.mL = 1 / math.log(M); s.rng = np.random.default_rng(seed)
        s.links = []; s.level = []; s.entry = None; s.top = -1; s.ncomp = 0
        for i in range(len(X)): s.insert(i)
    def _search_layer(s, q, eps, ef, lay):
        vis = set(eps); d = s.X[eps] @ q; s.ncomp += len(eps)
        cand = [(-x, e) for x, e in zip(d, eps)]; heapq.heapify(cand)
        best = [(x, e) for x, e in zip(d, eps)]; heapq.heapify(best)
        while len(best) > ef: heapq.heappop(best)
        while cand:
            negd, c = heapq.heappop(cand)
            if -negd < best[0][0] and len(best) >= ef: break
            nb = [n for n in s.links[c][lay] if n not in vis]
            if not nb: continue
            vis.update(nb); dn = s.X[nb] @ q; s.ncomp += len(nb)
            for x, n in zip(dn, nb):
                if len(best) < ef or x > best[0][0]:
                    heapq.heappush(cand, (-x, n)); heapq.heappush(best, (x, n))
                    if len(best) > ef: heapq.heappop(best)
        return sorted(best, reverse=True)
    def insert(s, i):
        lvl = int(-math.log(1 - s.rng.random()) * s.mL); s.level.append(lvl); s.links.append([[] for _ in range(lvl + 1)])
        if s.entry is None: s.entry, s.top = i, lvl; return
        q = s.X[i]; ep = [s.entry]
        for lay in range(s.top, lvl, -1): ep = [s._search_layer(q, ep, 1, lay)[0][1]]
        for lay in range(min(lvl, s.top), -1, -1):
            W = s._search_layer(q, ep, s.efc, lay); mmax = s.M0 if lay == 0 else s.M
            nbrs = s._select(q, W, s.M); s.links[i][lay] = nbrs
            for n in nbrs:
                L = s.links[n][lay]; L.append(i)
                if len(L) > mmax:
                    d = s.X[L] @ s.X[n]; s.links[n][lay] = s._select(s.X[n], sorted(zip(d, L), reverse=True), mmax)
            ep = [e for _, e in W]
        if lvl > s.top: s.entry, s.top = i, lvl
    def _select(s, q, W, m):
        """Keep a candidate only if it is closer to q than to every neighbour already kept: spreads links in different directions."""
        keep = []
        for x, e in W:
            if len(keep) >= m: break
            if all(x > float(s.X[e] @ s.X[k]) for k in keep): keep.append(e)
        if len(keep) < m:                                    # fill up with the nearest ones left
            for x, e in W:
                if len(keep) >= m: break
                if e not in keep: keep.append(e)
        return keep
    def search(s, q, k=10, ef=40):
        s.ncomp = 0; ep = [s.entry]
        for lay in range(s.top, 0, -1): ep = [s._search_layer(q, ep, 1, lay)[0][1]]
        W = s._search_layer(q, ep, max(ef, k), 0); return np.array([e for _, e in W[:k]]), s.ncomp
