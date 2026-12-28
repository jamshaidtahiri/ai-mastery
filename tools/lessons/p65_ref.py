"""Self-RAG walk-through experiment: choosing among candidate answers by critique scores, at toy size. For each course question, one
candidate per passage among the top five (that passage's best sentence); three critique scores in place of Self-RAG's tokens: IsRel (the
passage evaluator of Lesson 65), IsSup (the sentence evaluator), IsUse (share of question words in the sentence); plus a search prior
(1 / rank) in place of the segment's probability. Chosen by prior + w_rel IsRel + w_sup IsSup + w_use IsUse."""
import sys, os, json, itertools
full = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "l65_ref.py")).read()
src = full.split("# how well does the best evaluator score")[0]
src += "\n" + full.split("asked by the program)\n")[1].split("world.use_search(C, bm); TT = make_tasks(Q)")[0]
src = src.replace('json.dump(R, open("/home/user/s10/l65/r.json", "w"), indent=1, default=str)', "")
sys.argv = ["x"]; exec(src)
def cands(qi, k=5):
    q = Q[qi]; idx = list(np.argsort(-bm.scores(q["question"]), kind="stable")[:k]); out = []
    rel = score[qid == qi]                                               # the passage evaluator's scores, same order as the top ten
    for r, i in enumerate(idx):
        rows = [j for j in np.where(sq == qi)[0] if SP[j][1] in C[i]["text"]]
        if not rows: continue
        j = max(rows, key=lambda j: sscore[j]); s = SP[j][1]
        qt = set(tokens(q["question"])); use = len(qt & set(tokens(s))) / max(1, len(qt))
        out.append(dict(rank=r + 1, text=s, rel=float(rel[r]), sup=float(sscore[j]), use=use, right=has(s, q)))
    return out
CAND = [cands(i) for i in range(len(Q))]
def pick(cs, w_rel, w_sup, w_use, prior=1.0):
    return max(cs, key=lambda c: prior / c["rank"] + w_rel * c["rel"] + w_sup * c["sup"] + w_use * c["use"]) if cs else None
R2 = {}
R2["any_right"] = sum(any(c["right"] for c in cs) for cs in CAND)
R2["first_passage"] = sum(bool(cs) and cs[0]["right"] for cs in CAND)
R2["paper_weights"] = sum(bool(p) and p["right"] for p in (pick(cs, 1.0, 1.0, 0.5) for cs in CAND))
grid = {}
for wr, ws, wu in itertools.product((0, 0.5, 1, 2), (0, 0.5, 1, 2), (0, 0.5, 1)):
    grid[f"{wr},{ws},{wu}"] = sum(bool(p) and p["right"] for p in (pick(cs, wr, ws, wu) for cs in CAND))
R2["grid_best"] = max(grid.values()); R2["grid_worst"] = min(grid.values()); R2["grid_best_at"] = [k for k, v in grid.items() if v == R2["grid_best"]][:5]
R2["only_sup"] = sum(bool(p) and p["right"] for p in (pick(cs, 0, 1, 0, prior=0) for cs in CAND))
R2["only_rel"] = sum(bool(p) and p["right"] for p in (pick(cs, 1, 0, 0, prior=0) for cs in CAND))
R2["grid"] = grid
# Retrieve or not: workshop questions answer from tools, course questions need search; can question words alone decide?
import world as Wm
WT = [t["text"] for t in Wm.make_tasks() if t["kind"] != "search"]; CQ = [q["question"] for q in Q]
texts = WT + CQ; lab = np.array([0] * len(WT) + [1] * len(CQ), float)
vocab = sorted({w for t in texts for w in tokens(t)}); ix = {w: i for i, w in enumerate(vocab)}
Xb = np.zeros((len(texts), len(vocab)))
for i, t in enumerate(texts):
    for w in tokens(t): Xb[i, ix[w]] = 1
hits = 0
for i in range(len(texts)):
    m = np.ones(len(texts), bool); m[i] = False; w = fit(Xb[m], lab[m], steps=500)
    hits += (prob(w, Xb[i]) >= 0.5) == (lab[i] == 1)
R2["retrieve_decision"] = dict(n=len(texts), right=int(hits))
# candidates on the workshop, where the support critic is exact: n independent runs, keep the first answer the critic accepts
from collections import Counter as Cn
def one(task, m):
    """One run without the check; returns the answer and the tool results it saw."""
    m.start(task); res = err = None; results = []
    for step in range(12):
        out = m(res, err, True); res = err = None
        try: msg = json.loads(out)
        except json.JSONDecodeError: err = "Reply with JSON."; continue
        if "answer" in msg: return msg["answer"], results
        name, args = msg.get("tool"), msg.get("args", {})
        if name not in TOOLS or set(args) != set(SCHEMAS[name]["args"]): err = "error"; continue
        try: res = TOOLS[name](**args); results.append(res)
        except (ToolError, TypeError, SyntaxError, ZeroDivisionError) as e: err = str(e)
    return None, results
world.use_search(C, bm); TT = make_tasks(Q); R2["select"] = {}
for p in (0.10, 0.20):
    for n in (1, 3, 5):
        m = StandIn(p_slip=p, seed=651); crit = vote = 0; tot = 0
        for t in TT:
            for _ in range(40):
                cs = [one(t, m) for _ in range(n)]
                ok = [a for a, r in cs if supported(t, a, r)]; chosen = ok[0] if ok else cs[0][0]
                crit += correct(t, chosen)
                v = Cn(str(a) for a, _ in cs).most_common(1)[0][0]; vote += correct(t, v); tot += 1
        R2["select"][f"{p:.2f} n={n}"] = dict(critic=round(crit / tot, 3), vote=round(vote / tot, 3))
json.dump(R2, open("/home/user/s10/p65/r.json", "w"), indent=1)
