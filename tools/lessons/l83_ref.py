"""Lesson 83 experiment: when to answer and when to refuse; a support check that does not assume copying."""
import sys, json, random, time; sys.path.insert(0, "/home/user/s13")
from s13kit import *
import numpy as np
R = {"answerable": len(Q), "unanswerable": len(U)}
# ---------- evidence for answering: best sentence score and top BM25 score per word of the question
def evidence(query):
    a = answer(query); idx, sc = search(query, 1)
    qn = max(1, len(set(tokens(query))))
    return dict(best=a["best"], bm25=float(sc[idx[0]]) / qn, a=a)
EA = [dict(evidence(q["question"]), ok=has(answer(q["question"])["text"], q)) for q in Q]
EU = [evidence(u["question"]) for u in U]
def auc(pos, neg): return float(np.mean([(p > n) + 0.5 * (p == n) for p in pos for n in neg]))
R["auc"] = {f: round(auc([e[f] for e in EA], [e[f] for e in EU]), 3) for f in ("best", "bm25")}
# ---------- the threshold sweep on the best sentence score
def outcome(tau, feat="best"):
    ar = [e for e in EA if e[feat] >= tau]
    return dict(tau=tau, answered=len(ar), right=sum(e["ok"] for e in ar), wrong=sum(not e["ok"] for e in ar),
                refused_answerable=len(EA) - len(ar), answered_unanswerable=sum(e[feat] >= tau for e in EU))
R["sweep"] = [outcome(t) for t in (0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)]
R["sweep_bm25"] = [outcome(t, "bm25") for t in (0.0, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0)]
R["bm25_unanswerable"] = sorted(round(e["bm25"], 2) for e in EU); R["bm25_answerable"] = sorted(round(e["bm25"], 2) for e in EA)
R["scores_unanswerable"] = sorted(round(e["best"], 2) for e in EU)
R["scores_answerable_ok"] = sorted(round(e["best"], 2) for e in EA if e["ok"])
R["scores_answerable_wrong"] = sorted(round(e["best"], 2) for e in EA if not e["ok"])
R["high_unanswerable"] = [dict(q=u["question"], best=round(e["best"], 2), sent=e["a"]["parts"][0]["text"][:160] if e["a"]["parts"] else "") for u, e in zip(U, EU) if e["best"] >= 0.7]
# ---------- a third signal: a question word the collection never uses
VOCAB = set(bm.idf); STEMS = {w[:5] for w in VOCAB}
def unknown(query, stem=False): return sorted(w for w in set(tokens(query)) if (w[:5] not in STEMS if stem else w not in VOCAB))
R["unknown"] = {mode: dict(answerable=sum(bool(unknown(q["question"], mode == "first 5 letters")) for q in Q),
                           unanswerable=sum(bool(unknown(u["question"], mode == "first 5 letters")) for u in U))
                for mode in ("whole word", "first 5 letters")}
R["unknown_examples"] = dict(answerable=[unknown(q["question"]) for q in Q if unknown(q["question"])],
                             answerable_stem=[unknown(q["question"], True) for q in Q if unknown(q["question"], True)],
                             unanswerable_missed=[u["question"] for u in U if not unknown(u["question"], True)])
def combined(tau, stem=True):
    ar = [(e, q) for e, q in zip(EA, Q) if e["bm25"] >= tau and not unknown(q["question"], stem)]
    return dict(tau=tau, answered=len(ar), right=sum(e["ok"] for e, _ in ar), wrong=sum(not e["ok"] for e, _ in ar),
                refused_answerable=len(Q) - len(ar), answered_unanswerable=sum(e["bm25"] >= tau and not unknown(u["question"], stem) for e, u in zip(EU, U)))
R["sweep_combined"] = [combined(t) for t in (0.0, 1.0, 1.5, 2.0, 2.5, 3.0)]
# ---------- drop weak sentences: keep a sentence only if it scores at least half the best
def trimmed(query, frac=0.5):
    a = answer(query); keep = [p for p in a["parts"] if p["score"] >= frac * a["best"]]; return a, keep
tr = dict(before_sents=0, after_sents=0, before_cites_ok=0, after_cites_ok=0, before_span=0, after_span=0, before_cites=0, after_cites=0)
for q in Q:
    a, keep = trimmed(q["question"])
    for tag, ps in (("before", a["parts"]), ("after", keep)):
        tr[tag + "_sents"] += len(ps); cs = list(dict.fromkeys(p["chunk"] for p in ps))
        tr[tag + "_cites"] += len(cs); tr[tag + "_cites_ok"] += sum(has(C[i]["text"], q) for i in cs)
        tr[tag + "_span"] += has(" ".join(p["text"] for p in ps), q)
R["trim"] = tr
# ---------- a support check that does not assume copying
STOPW = set()
def content(s): return [w for w in tokens(s)]
def support(sentence, chunk_text, need=0.8):
    """Share of the sentence's content words found in the cited chunk, and whether every number in it is there."""
    sw = content(sentence); cw = set(content(chunk_text))
    share = sum(w in cw for w in sw) / max(1, len(sw))
    NUM = r"(?<![\d.])\d+(?:\.\d+)?(?![\d.])"; nums_ok = set(re.findall(NUM, sentence)) <= set(re.findall(NUM, chunk_text))
    return share, nums_ok, (share >= need and nums_ok)
rng = random.Random(83)
def damaged(kind, s, i):
    """Stand-ins for a model's mistakes: change one number, swap in a rare word from another lesson, or cite the wrong chunk."""
    if kind == "number":
        ns = re.findall(r"\d+(?:\.\d+)?", s)
        if not ns: return None
        n = rng.choice(ns); m = str(int(float(n)) + rng.choice([1, 2, 3, 7])) if "." not in n else f"{float(n) + 0.3:.1f}"
        return s.replace(n, m, 1), i
    if kind == "word":
        ws = [w for w in tokens(s) if bm.idf.get(w, 0) > 3.0]
        if not ws: return None
        other = rng.choice([c for c in C if c["doc"] != C[i]["doc"]]); ow = [w for w in tokens(other["text"]) if bm.idf.get(w, 0) > 3.0 and w not in C[i]["text"].lower()]
        if not ow: return None
        w = rng.choice(ws); return re.sub(r"\b" + re.escape(w) + r"\b", rng.choice(ow), s, count=1, flags=re.I), i
    if kind == "cite":
        j = rng.choice([k for k in range(len(C)) if C[k]["doc"] != C[i]["doc"]]); return s, j
pairs = []
for q in Q:
    for p in answer(q["question"])["parts"]: pairs.append((p["text"], p["chunk"]))
chk = {}
for need in (0.6, 0.7, 0.8, 0.9, 1.0):
    row = {"copied": [0, 0]}
    for text, i in pairs:
        row["copied"][0] += support(text, C[i]["text"], need)[2]; row["copied"][1] += 1
    for kind in ("number", "word", "cite"):
        caught = n = 0
        rng.seed(83)
        for text, i in pairs:
            d = damaged(kind, text, i)
            if d is None: continue
            n += 1; caught += not support(d[0], C[d[1]]["text"], need)[2]
        row[kind] = [caught, n]
    chk[need] = row
R["support"] = {str(k): v for k, v in chk.items()}
t0 = time.perf_counter()
for text, i in pairs: support(text, C[i]["text"])
R["support_us"] = round((time.perf_counter() - t0) / len(pairs) * 1e6, 1)
R["lab"] = dict(a=[[round(e["best"], 3), round(e["bm25"], 3), int(e["ok"]), int(bool(unknown(q["question"], True)))] for e, q in zip(EA, Q)], u=[[round(e["best"], 3), round(e["bm25"], 3), int(bool(unknown(u["question"], True)))] for e, u in zip(EU, U)])
json.dump(R, open("r.json", "w"), indent=1)
print(json.dumps({k: v for k, v in R.items() if k != "lab"}, indent=1))
# ---------- choose the threshold on half the questions, report it on the other half (heldout.py in the experiment folder)
def ev_score(query):
    idx, sc = search(query, 1); return float(sc[idx[0]]) / max(1, len(set(tokens(query))))
HA = [dict(ev=ev_score(q["question"]), unk=bool(unknown(q["question"], True)), ok=has(answer(q["question"])["text"], q)) for q in Q]
HU = [dict(ev=ev_score(u["question"]), unk=bool(unknown(u["question"], True))) for u in U]
def half_score(As, Us, t):
    ans = [a for a in As if not a["unk"] and a["ev"] >= t]
    return dict(answered=len(ans), right=sum(a["ok"] for a in ans), refused_answerable=len(As) - len(ans),
                answered_unanswerable=sum(1 for u in Us if not u["unk"] and u["ev"] >= t), n_a=len(As), n_u=len(Us))
grid = [round(x * 0.25, 2) for x in range(0, 17)]
cost = lambda s: 2 * s["answered_unanswerable"] + s["refused_answerable"]      # a wrong answer counts twice a wrong refusal
tau_pick = min(grid, key=lambda t: (cost(half_score(HA[0::2], HU[0::2], t)), t))
R["heldout"] = dict(tau=tau_pick, pick=half_score(HA[0::2], HU[0::2], tau_pick), test=half_score(HA[1::2], HU[1::2], tau_pick))
