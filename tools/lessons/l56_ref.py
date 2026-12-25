import json, numpy as np, sys
sys.path.insert(0, "/home/user/s9")
from rk import *
D, Q = load(); R = {}; D_by = {d["id"]: d for d in D}
C = build_chunks(D, chunk_fixed, size=200); T = [c["text"] for c in C]
bm = BM25(T); tf = TfIdf(T); ls = LSA(tf, 128)
systems = {"BM25": bm.scores, "LSA 128": ls.scores, "hybrid (RRF)": lambda q: rrf(bm.scores(q), ls.scores(q), k=10)}
def grades(q):
    g = np.zeros(len(C))
    for i, c in enumerate(C):
        if relevant(c, q, D_by): g[i] = 2
        elif c["doc"] == q["doc"]: g[i] = 1
    return g
def metrics(order, g, k=10):
    rel = g[order] == 2; first = int(np.argmax(rel)) + 1 if rel.any() else None
    dcg = sum((2 ** g[order[i]] - 1) / np.log2(i + 2) for i in range(k)); ideal = np.sort(g)[::-1]
    idcg = sum((2 ** ideal[i] - 1) / np.log2(i + 2) for i in range(k))
    nrel = int((g == 2).sum())
    return dict(rr=1 / first if first else 0, hit1=float(first == 1), hit5=float(bool(first and first <= 5)), recall10=float(rel[:k].sum() / max(nrel, 1)),
                p5=float(rel[:5].mean()), ndcg10=dcg / idcg)
per = {}
for name, f in systems.items():
    per[name] = [metrics(np.argsort(-f(q["question"])), grades(q)) for q in Q]
    R[name] = {m: round(float(np.mean([x[m] for x in per[name]])), 3) for m in per[name][0]}
    print(name, R[name])
# paired bootstrap and permutation test for MRR: BM25 vs hybrid
a = np.array([x["rr"] for x in per["BM25"]]); b = np.array([x["rr"] for x in per["hybrid (RRF)"]]); dlt = a - b
rng = np.random.default_rng(56); boots = [rng.choice(dlt, len(dlt)).mean() for _ in range(10000)]
R["mrr_diff"] = round(float(dlt.mean()), 3); R["mrr_diff_ci"] = [round(float(np.quantile(boots, 0.025)), 3), round(float(np.quantile(boots, 0.975)), 3)]
signs = rng.choice([-1, 1], (10000, len(dlt))); perm = np.abs((signs * dlt).mean(1)); R["perm_p"] = round(float((perm >= abs(dlt.mean())).mean()), 3)
R["n_differ"] = int((dlt != 0).sum()); R["bm25_better"] = int((dlt > 0).sum()); R["hybrid_better"] = int((dlt < 0).sum())
# a single system's MRR uncertainty
x = a; R["bm25_mrr_ci"] = [round(float(np.quantile([rng.choice(x, len(x)).mean() for _ in range(10000)], q)), 3) for q in (0.025, 0.975)]
# a missing judgement: the 'course machine' question
q = next(q for q in Q if q["question"].startswith("the machine")); hits = [i for i, c in enumerate(C) if "2.10 GHz" in c["text"]]
order = np.argsort(-bm.scores(q["question"])); R["machine"] = dict(q=q["question"], judged_rank=next(r + 1 for r, i in enumerate(order) if relevant(C[i], q, D_by)),
     chunks_naming_machine=len(hits), first_naming_rank=int(min(list(order).index(i) for i in hits)) + 1, lessons=sorted({C[i]["doc"] for i in hits}))
# worked example numbers for one question
R["example"] = dict(q=Q[0]["question"], **{k: round(v, 3) for k, v in per["BM25"][0].items()})
json.dump(R, open("/home/user/s9/l56/r.json", "w"), indent=1)
print({k: v for k, v in R.items() if k not in systems})
