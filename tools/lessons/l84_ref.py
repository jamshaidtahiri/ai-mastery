"""Lesson 84 experiment: a scorecard for the whole system, a retry step measured as an agent, three program judges against 20 answers
marked one by one, and a verbosity test."""
import sys, json, time, math; sys.path.insert(0, "/home/user/s13")
from s13kit import *
import numpy as np
R = {}
VOCAB = set(bm.idf); STEMS = {w[:5] for w in VOCAB}
def unknown(query): return sorted(w for w in set(tokens(query)) if w[:5] not in STEMS)
def per_word(query, idx, sc): return float(sc[idx[0]]) / max(1, len(set(tokens(query))))
def system(query, tau=1.5, retry=False, k=5):
    """The Stage 13 pipeline so far: refuse on an unknown word or weak evidence, answer, drop weak sentences. With retry, weak evidence
    first triggers a second search with the question's three rarest words, and the better of the two is used."""
    steps = 1; t0 = time.perf_counter()
    if unknown(query): return dict(refused=True, steps=steps, ms=(time.perf_counter() - t0) * 1000, text="", parts=[], context=[])
    idx, sc = search(query, k); ev = per_word(query, idx, sc); q2 = query
    if retry and ev < tau:
        rare = " ".join(sorted(set(tokens(query)), key=lambda w: -bm.idf.get(w, 0))[:3])
        idx2, sc2 = search(rare, k); steps += 1
        ev2 = float(sc2[idx2[0]]) / max(1, len(set(tokens(rare))))
        if ev2 > ev: ev, q2 = ev2, rare
    if ev < tau: return dict(refused=True, steps=steps, ms=(time.perf_counter() - t0) * 1000, text="", parts=[], context=[])
    a = answer(q2, k=k); keep = [p for p in a["parts"] if p["score"] >= 0.5 * a["best"]]
    return dict(refused=False, steps=steps + 1, ms=(time.perf_counter() - t0) * 1000, text=" ".join(p["text"] for p in keep), parts=keep, context=a["context"])
# ---------- scorecard: retrieval, answer, refusal
def ctx_precision(idx, q):
    """RAGAS-style context precision: mean of precision@k over the ranks k that hold a relevant chunk."""
    rel = [relevant_chunk(i, q) for i in idx]; hits = 0; tot = 0.0
    for k, r in enumerate(rel, 1):
        if r: hits += 1; tot += hits / k
    return tot / hits if hits else 0.0
card = {}
rr = []; cp = []; cr = 0; h1 = h5 = 0
for q in Q:
    idx, _ = search(q["question"], 10); rel = [relevant_chunk(i, q) for i in idx]
    h1 += rel[0]; h5 += any(rel[:5]); rr.append(next((1 / (k + 1) for k, r in enumerate(rel) if r), 0.0))
    cp.append(ctx_precision(idx[:5], q)); cr += has(" ".join(C[i]["text"] for i in idx[:5]), q)
card["retrieval"] = dict(hit1=h1, hit5=h5, mrr10=round(float(np.mean(rr)), 3), context_recall=cr, context_precision=round(float(np.mean(cp)), 3))
def score_system(**kw):
    out = [system(q["question"], **kw) for q in Q]; outu = [system(u["question"], **kw) for u in U]
    ans = [(o, q) for o, q in zip(out, Q) if not o["refused"]]
    right = sum(has(o["text"], q) for o, q in ans)
    sup = [set(tokens(p["text"])) <= set(tokens(C[p["chunk"]]["text"])) for o, _ in ans for p in o["parts"]]
    cites = [(p["chunk"], q) for o, q in ans for p in {p["chunk"]: p for p in o["parts"]}.values()]
    ms = sorted(o["ms"] for o in out + outu)
    return dict(answered=len(ans), right=right, refused_answerable=len(Q) - len(ans), answered_unanswerable=sum(not o["refused"] for o in outu),
                faithfulness=round(sum(sup) / max(1, len(sup)), 3), citation_to_answer=round(sum(has(C[i]["text"], q) for i, q in cites) / max(1, len(cites)), 3),
                steps=round(float(np.mean([o["steps"] for o in out + outu])), 2), p50_ms=round(ms[len(ms) // 2], 2), p95_ms=round(ms[int(0.95 * (len(ms) - 1))], 2))
card["system"] = score_system(); card["system_retry"] = score_system(retry=True)
p = card["system"]["right"] / 60; card["margin"] = dict(p=round(p, 3), margin=round(2 * math.sqrt(p * (1 - p) / 60), 3))
R["card"] = card
# ---------- 20 answers marked one by one (0 wrong, 1 partly, 2 right), by reading each answer against its question and lesson
TW = json.load(open("twenty.json"))
HAND = {0: 2, 3: 0, 6: 0, 9: 1, 12: 2, 15: 2, 18: 2, 21: 0, 24: 0, 27: 2, 30: 2, 33: 2, 36: 2, 39: 2, 42: 0, 45: 2, 48: 0, 51: 2, 54: 2, 57: 1}
def f1(a, ref):
    at, rt = tokens(a), tokens(ref)
    if not at or not rt: return 0.0
    common = sum(min(at.count(w), rt.count(w)) for w in set(rt))
    if common == 0: return 0.0
    pr, rc = common / len(at), common / len(rt); return 2 * pr * rc / (pr + rc)
def cover(a, question):
    qt = set(tokens(question)); at = set(tokens(a)); tot = sum(bm.idf.get(w, 0) for w in qt) or 1e-9
    return sum(bm.idf.get(w, 0) for w in qt & at) / tot
JUDGES = {"exact words": lambda t, r: float(t["ref"].lower() in t["answer"].lower()),
          "word overlap with the reference (F1)": lambda t, r: f1(t["answer"], t["ref"]),
          "covers the question's words": lambda t, r: cover(t["answer"], t["question"])}
CUT = {"exact words": 0.5, "word overlap with the reference (F1)": 0.3, "covers the question's words": 0.6}
def kappa(a, b):
    a = np.array(a); b = np.array(b); po = float(np.mean(a == b)); pe = float(np.mean(a) * np.mean(b) + (1 - np.mean(a)) * (1 - np.mean(b)))
    return (po - pe) / (1 - pe) if pe < 1 else 1.0
hand_pass = [int(HAND[t["i"]] == 2) for t in TW]
ag = {}
for name, fn in JUDGES.items():
    sc = [fn(t, None) for t in TW]; jp = [int(s >= CUT[name]) for s in sc]
    ag[name] = dict(scores=[round(s, 2) for s in sc], agree=sum(x == y for x, y in zip(jp, hand_pass)), kappa=round(kappa(jp, hand_pass), 3),
                    passes=sum(jp), false_pass=sum(j and not h for j, h in zip(jp, hand_pass)), false_fail=sum(h and not j for j, h in zip(jp, hand_pass)))
R["hand"] = dict(marks=[HAND[t["i"]] for t in TW], right=sum(hand_pass), partly=sum(HAND[t["i"]] == 1 for t in TW), wrong=sum(HAND[t["i"]] == 0 for t in TW), judges=ag, cut=CUT)
R["twenty"] = [dict(q=t["question"], ref=t["ref"], a=t["answer"], mark=HAND[t["i"]]) for t in TW]
# faithfulness on the 20: every kept sentence is copied, so it scores 1.0 even for the wrong answers
R["hand"]["faithful_wrong"] = sum(1 for t in TW if HAND[t["i"]] == 0)
# ---------- verbosity: add the next two best sentences of the same chunks to every answer
verb = {}
for name, fn in JUDGES.items():
    base = []; pad = []; flips = 0
    for t in TW:
        a = answer(t["question"], max_sents=12, budget=400); extra = [p["text"] for p in a["parts"] if p["text"] not in t["answer"]][:2]
        longer = dict(t, answer=t["answer"] + " " + " ".join(extra))
        s0, s1 = fn(t, None), fn(longer, None); base.append(s0); pad.append(s1)
        flips += (s0 < CUT[name] <= s1) and HAND[t["i"]] == 0
    verb[name] = dict(before=round(float(np.mean(base)), 3), after=round(float(np.mean(pad)), 3), wrong_now_pass=flips)
R["verbosity"] = verb
# ---------- order: a program judge scores one answer at a time, so swapping two answers cannot change its verdicts
sw = 0
for t, u in zip(TW[::2], TW[1::2]):
    for name, fn in JUDGES.items():
        sw += (fn(t, None) > fn(u, None)) != (fn(t, None) > fn(u, None))
R["swap_disagreements"] = sw
json.dump(R, open("r.json", "w"), indent=1)
print(json.dumps({k: v for k, v in R.items() if k not in ("twenty",)}, indent=1)[:4000])
