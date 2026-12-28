"""CRAG walk-through experiment: the parts of Corrective RAG at toy size on the 60 course questions, each varied. Thresholds of the three
actions; the second search's rewritten query; how many strips refinement keeps; and which features the evaluator gets."""
import sys, os, json
full = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "l65_ref.py")).read()
src = full.split("# ---------- reflection on answers")[0]
src = src.replace('json.dump(R, open("/home/user/s10/l65/r.json", "w"), indent=1, default=str)', "")
sys.argv = ["x"]; exec(src)
R3 = {}
G = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9); rows = []
for u in G:
    for l in G:
        if l > u: continue
        UP, LOW = u, l; rs = [run_q(i, "three actions") for i in range(len(Q))]
        rows.append(dict(up=u, low=l, right=sum(r["right"] for r in rs), words=round(st.mean(r["words"] for r in rs)),
                         incorrect=sum(r["act"] == "incorrect" for r in rs), ambiguous=sum(r["act"] == "ambiguous" for r in rs)))
R3["grid"] = rows
UP, LOW = 0.6, 0.4
def second(q, n=3, whole=False):
    toks = sorted(set(tokens(q["question"])), key=lambda t: (-bh.idf.get(t, 0), t))[:n]; query = q["question"] if whole else " ".join(toks)
    sc = bh.scores(query); return " ".join(CH[i]["text"] for i in np.argsort(-sc, kind="stable")[:3])
R3["rewrite"] = {"whole question": sum(has(second(q, whole=True), q) for q in Q)} | {f"{n} rarest words": sum(has(second(q, n), q) for q in Q) for n in (1, 2, 3, 5)}
R3["rewrite_on_misses"] = {"whole question": sum(has(second(q, whole=True), q) for q, h in zip(Q, hit3) if not h)} | {f"{n} rarest words": sum(has(second(q, n), q) for q, h in zip(Q, hit3) if not h) for n in (1, 2, 3, 5)}
R3["keep"] = {str(k): dict(right=sum(has(refine(i, k), Q[i]) for i in range(len(Q))), words=round(st.mean(W(refine(i, k)) for i in range(len(Q))))) for k in (3, 6, 12, 20, 30, 50)}
# which features: the five word-overlap ones alone, against all seven
def auc_with(cols):
    s2 = np.zeros(len(P))
    for qi in range(len(Q)):
        w = fit(Xn[qid != qi][:, cols], y[qid != qi]); s2[qid == qi] = [prob(w, x) for x in Xn[qid == qi][:, cols]]
    b = np.array([s2[qid == qi].max() for qi in range(len(Q))])
    return round(float(np.mean([a < c for a in b[~hit3] for c in b[hit3]])), 3), round(float(np.mean((s2 >= 0.5) == (y == 1))), 3)
R3["features"] = {"word overlap only (5)": auc_with([0, 1, 2, 3, 4]), "all seven": auc_with(list(range(7))), "meaning only (2)": auc_with([5, 6])}
json.dump(R3, open("/home/user/s10/p65b/r.json", "w"), indent=1)
