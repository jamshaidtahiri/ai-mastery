"""Lesson 65 experiment: reflection on retrieval (a CRAG-style evaluator with three actions and strip refinement, on the 60 course
questions) and reflection on answers (a Self-RAG-style support check, on the workshop tasks)."""
import sys, json, math, random, statistics as st; sys.path.insert(0, "/home/user/s9"); sys.path.insert(0, "/home/user/s10")
from rk import load, tokens, build_chunks, chunk_fixed, chunk_headings, sentences_pos, BM25, TfIdf, LSA
import numpy as np
import world
from world import *
R = {}
D, Q = load(); C = build_chunks(D, chunk_fixed, size=200); bm = BM25([c["text"] for c in C])
CH = build_chunks(D, chunk_headings); bh = BM25([c["text"] for c in CH])       # the second source: the same lessons cut by heading
tf = TfIdf([c["text"] for c in C]); lsa = LSA(tf, k=128)           # Lesson 52's word-meaning vectors, as a second opinion
def has(text, q): return q["answer"].lower() in text.lower()
def W(s): return len(s.split())
# ---------- features of a (question, text) pair, none of which looks at the answer
def feats(q, text, score, top, rank, bmx):
    qt = set(tokens(q)); tt = set(tokens(text)); idf = {w: bmx.idf.get(w, 0.0) for w in qt}
    cover = len(qt & tt) / max(1, len(qt)); wcover = sum(idf[w] for w in qt & tt) / max(1e-9, sum(idf.values()))
    return [score / max(top, 1e-9), 1.0 / rank, cover, wcover, math.log1p(score), float(lsa.vec(q) @ lsa.vec(text)), float(tf.vec(q) @ tf.vec(text))]
def pairs(qs, Cx, bmx, k=10, query=lambda q: q["question"]):
    out = []
    for qi, q in enumerate(qs):
        sc = bmx.scores(query(q)); idx = np.argsort(-sc, kind="stable")[:k]
        for r, i in enumerate(idx, 1): out.append((qi, i, feats(query(q), Cx[i]["text"], sc[i], sc[idx[0]], r, bmx), has(Cx[i]["text"], q)))
    return out
def fit(X, y, steps=3000, lr=0.5, l2=1e-3):
    X = np.c_[np.ones(len(X)), X]; w = np.zeros(X.shape[1])
    for _ in range(steps):
        p = 1 / (1 + np.exp(-X @ w)); w -= lr * (X.T @ (p - y) / len(y) + l2 * w)
    return w
def prob(w, x): return 1 / (1 + math.exp(-(w[0] + np.dot(w[1:], x))))
P = pairs(Q, C, bm)
X = np.array([p[2] for p in P]); y = np.array([p[3] for p in P], float)
mu, sd = X.mean(0), X.std(0) + 1e-9; Xn = (X - mu) / sd
# leave one question out: each question's chunks are scored by an evaluator trained on the other 59 questions
score = np.zeros(len(P)); qid = np.array([p[0] for p in P])
for qi in range(len(Q)):
    w = fit(Xn[qid != qi], y[qid != qi]); score[qid == qi] = [prob(w, x) for x in Xn[qid == qi]]
R["pairs"] = dict(n=len(P), relevant=int(y.sum()))
R["evaluator"] = dict(accuracy=round(float(np.mean((score >= 0.5) == (y == 1))), 3), always_no=round(float(np.mean(y == 0)), 3),
                      top1_rule=round(float(np.mean(np.array([p[2][1] == 1.0 for p in P]) == (y == 1))), 3))
# strips: sentences of the chunks, scored by a second evaluator trained the same way
def strips(text): return [text[a:b] for a, b in sentences_pos(text)] or [text]
SP = []
for qi, q in enumerate(Q):
    sc = bm.scores(q["question"]); idx = np.argsort(-sc, kind="stable")[:10]
    for i in idx:
        for s in strips(C[i]["text"]):
            if W(s) < 3: continue
            ss = sum(bm.idf.get(t, 0) for t in set(tokens(q["question"])) & set(tokens(s)))
            SP.append((qi, s, [ss, len(set(tokens(q["question"])) & set(tokens(s))) / max(1, len(set(tokens(q["question"])))), math.log1p(W(s))], has(s, q)))
SX = np.array([p[2] for p in SP]); sy = np.array([p[3] for p in SP], float); smu, ssd = SX.mean(0), SX.std(0) + 1e-9; SXn = (SX - smu) / ssd
sq = np.array([p[0] for p in SP]); sscore = np.zeros(len(SP))
for qi in range(len(Q)):
    w = fit(SXn[sq != qi], sy[sq != qi]); sscore[sq == qi] = [prob(w, x) for x in SXn[sq == qi]]
R["strips"] = dict(n=len(SP), with_answer=int(sy.sum()))
# how well does the best evaluator score tell a question whose top three hold the answer from one whose top three do not?
best = np.array([score[qid == qi].max() for qi in range(len(Q))])
hit3 = np.array([any(has(C[i]["text"], q) for i in np.argsort(-bm.scores(q["question"]), kind="stable")[:3]) for q in Q])
R["detect"] = dict(misses=int((~hit3).sum()), auc=round(float(np.mean([a < b for a in best[~hit3] for b in best[hit3]])), 3),
                   miss_scores=sorted(round(float(v), 2) for v in best[~hit3]), lowest_hit_scores=sorted(round(float(v), 2) for v in best[hit3])[:8])
# ---------- the three actions (Correct, Incorrect, Ambiguous)
UP, LOW = 0.6, 0.4
def second_source(q):
    """A rewritten query (the three rarest question words) searched in the second index; returns its top three passages."""
    toks = sorted(set(tokens(q["question"])), key=lambda t: (-bh.idf.get(t, 0), t))[:3]
    sc = bh.scores(" ".join(toks)); return " ".join(CH[i]["text"] for i in np.argsort(-sc, kind="stable")[:3])
def refine(qi, keep):
    """Knowledge refinement: the question's best `keep` sentences (strips) from its top ten passages, in their original order."""
    rows = [(j, SP[j][1], sscore[j]) for j in np.where(sq == qi)[0]]
    return " ".join(r[1] for r in sorted(sorted(rows, key=lambda r: -r[2])[:keep]))
def run_q(qi, mode, keep=None):
    q = Q[qi]; idx = np.argsort(-bm.scores(q["question"]), kind="stable"); top3 = " ".join(C[i]["text"] for i in idx[:3]); act = "-"
    if mode == "top 3": ctx = top3
    elif mode == "top 10": ctx = " ".join(C[i]["text"] for i in idx[:10])
    elif mode == "refined strips": ctx = refine(qi, keep)
    else:
        s = score[qid == qi] if mode == "three actions" else y[qid == qi]          # our evaluator, or a perfect one
        top = s.max(); act = "correct" if top >= UP else ("incorrect" if top < LOW else "ambiguous")
        ctx = top3 if act == "correct" else (second_source(q) if act == "incorrect" else top3 + " " + second_source(q))
    return dict(right=has(ctx, q), words=W(ctx), act=act)
R["modes"] = {}
for label, mode, keep in (("top 3", "top 3", None), ("top 10", "top 10", None), ("three actions, our evaluator", "three actions", None),
                          ("three actions, a perfect evaluator", "perfect", None), ("refined: best 6 strips", "refined strips", 6),
                          ("refined: best 12 strips", "refined strips", 12), ("refined: best 20 strips", "refined strips", 20)):
    rs = [run_q(i, mode, keep) for i in range(len(Q))]
    R["modes"][label] = dict(right=sum(r["right"] for r in rs), words=round(st.mean(r["words"] for r in rs)), acts=dict(__import__("collections").Counter(r["act"] for r in rs)))
R["second_alone"] = sum(has(second_source(q), q) for q in Q)
R["thresholds"] = dict(up=UP, low=LOW)
json.dump(R, open("/home/user/s10/l65/r.json", "w"), indent=1, default=str)
# ---------- reflection on answers: a support check before an answer is accepted (Self-RAG's "is it supported?" question, asked by the program)
def supported(task, answer, results):
    """An answer is supported if it is one of the tool results, or a drone named in the task whose log was read."""
    if any(isinstance(r, (int, float)) and correct(dict(truth=r), answer) for r in results): return True
    if any(str(answer).strip().lower() == str(r).strip().lower() for r in results if not isinstance(r, (list, dict))): return True
    if task["kind"] == "search": return any(str(answer).lower() in p["text"].lower() for r in results if isinstance(r, list) for p in r)
    named = [w.strip("?,.") for w in task["text"].split()]                     # a comparison answers with a drone named in the task
    return str(answer) in named and len(results) > 0
def run_check(task, model, check=True, max_steps=12, prompt_words=180):
    model.start(task); ctx = prompt_words + W(task["text"]); read = 0; res = err = None; results = []
    for step in range(1, max_steps + 1):
        read += ctx; out = model(res, err, True); ctx += W(out); res = err = None
        try: msg = json.loads(out)
        except json.JSONDecodeError: err = "Your reply was not JSON."; ctx += W(err); continue
        if "answer" in msg:
            if check and not supported(task, msg["answer"], results):
                err = "Your answer is not supported by any tool result. Check what the task needs and continue."; ctx += W(err); continue
            return dict(ok=correct(task, msg["answer"]), steps=step, read=read, refused=0)
        name, args = msg.get("tool"), msg.get("args", {})
        if name not in TOOLS: err = f"There is no tool {name!r}."; ctx += W(err); continue
        if set(args) != set(SCHEMAS[name]["args"]): err = f"{name} takes " + ", ".join(SCHEMAS[name]["args"]); ctx += W(err); continue
        try: res = TOOLS[name](**args); results.append(res); ctx += W(json.dumps(res, default=str))
        except (ToolError, TypeError, SyntaxError, ZeroDivisionError) as e: err = f"{name} failed: {e}"; ctx += W(err)
    return dict(ok=False, steps=max_steps, read=read)
world.use_search(C, bm); TT = make_tasks(Q)
R["check"] = {}
for p in (0.10, 0.20):
    for chk in (False, True):
        m = StandIn(p_slip=p, seed=65); rs = [run_check(t, m, chk) for t in TT for _ in range(100)]
        R["check"][f"{p:.2f} {'check' if chk else 'none'}"] = dict(ok=round(st.mean(r["ok"] for r in rs), 3), steps=round(st.mean(r["steps"] for r in rs), 2), read=round(st.mean(r["read"] for r in rs)))
# the check must not refuse right answers: with no slips, how many correct runs does it turn away?
m = StandIn(p_slip=0.0, seed=1); R["check_clean"] = dict(ok=round(st.mean(run_check(t, m, True)["ok"] for t in TT), 3), n=len(TT))
json.dump(R, open("/home/user/s10/l65/r.json", "w"), indent=1, default=str)
# ---------- per-question data for the browser lab, and the evaluator's cost
import time
lab = []
for qi, q in enumerate(Q):
    idx = np.argsort(-bm.scores(q["question"]), kind="stable"); s2 = second_source(q); t3 = " ".join(C[i]["text"] for i in idx[:3])
    lab.append(dict(q=q["question"], best=round(float(score[qid == qi].max()), 3), perfect=int(y[qid == qi].max()), top3=bool(has(t3, q)), w3=W(t3),
                    second=bool(has(s2, q)), w2=W(s2), both=bool(has(t3 + " " + s2, q))))
R["lab"] = lab
w = fit(Xn, y); t0 = time.perf_counter()
for q in Q:
    sc = bm.scores(q["question"]); idx = np.argsort(-sc, kind="stable")[:10]
    [prob(w, (np.array(feats(q["question"], C[i]["text"], sc[i], sc[idx[0]], r, bm)) - mu) / sd) for r, i in enumerate(idx, 1)]
R["evaluator_ms"] = round((time.perf_counter() - t0) / len(Q) * 1000, 2)
t0 = time.perf_counter()
for q in Q: bm.scores(q["question"])
R["search_ms"] = round((time.perf_counter() - t0) / len(Q) * 1000, 2)
json.dump(R, open("/home/user/s10/l65/r.json", "w"), indent=1, default=str)
