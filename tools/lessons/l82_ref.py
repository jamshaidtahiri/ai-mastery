"""Lesson 82 experiment: context assembly (whole chunks against chosen sentences), citations, and resolving conflicting sources."""
import sys, json, time, random, statistics as st, copy; sys.path.insert(0, "/home/user/s13")
import s13kit as K
from s13kit import *
R = {"chunks": len(C)}
# ---------- retrieval: which search to use
ret = {}
for mode in ("bm25", "tfidf", "hybrid"):
    h = {1: 0, 5: 0, 10: 0}
    for q in Q:
        idx, _ = search(q["question"], 10, mode); r = [relevant_chunk(i, q) for i in idx]
        for k in h: h[k] += any(r[:k])
    ret[mode] = {f"hit@{k}": round(v / len(Q), 3) for k, v in h.items()}
R["retrieval"] = ret
MODE = "bm25"
# ---------- context assembly: whole chunks against chosen sentences
whole = []
for k in (1, 2, 3, 5, 10):
    have = words = 0
    for q in Q:
        idx, _ = search(q["question"], k, MODE); ctx = " ".join(C[i]["text"] for i in idx)
        have += has(ctx, q); words += W(ctx)
    whole.append(dict(k=k, answer_in_context=have, words=round(words / len(Q))))
sent = []
for budget in (20, 40, 60, 100, 150):
    have = words = 0
    for q in Q:
        a = answer(q["question"], k=10, budget=budget, max_sents=12, mode=MODE); have += has(a["text"], q); words += sum(W(p["text"]) for p in a["parts"])
    sent.append(dict(budget=budget, answer_in_context=have, words=round(words / len(Q))))
R["context"] = dict(whole=whole, sentences=sent)
# ---------- citations in the default answer (k=5, 60 words, 3 sentences)
cit = dict(answers=0, with_span=0, span_sentence_cited_to_relevant=0, cites=0, cites_supporting=0)
t0 = time.perf_counter()
for q in Q:
    a = answer(q["question"], mode=MODE); cit["answers"] += 1
    if has(a["text"], q):
        cit["with_span"] += 1
        p = [p for p in a["parts"] if has(p["text"], q)]
        cit["span_sentence_cited_to_relevant"] += bool(p) and relevant_chunk(p[0]["chunk"], q) or (bool(p) and has(C[p[0]["chunk"]]["text"], q))
    for cid in a["cites"]:
        i = next(j for j, c in enumerate(C) if c["id"] == cid); cit["cites"] += 1; cit["cites_supporting"] += has(C[i]["text"], q)
cit["ms_per_answer"] = round((time.perf_counter() - t0) / len(Q) * 1000, 2)
split = sum(1 for q in Q if has(" ".join(C[i]["text"] for i in search(q["question"], 10, MODE)[0]), q)
            and not any(has(s, q) for i in search(q["question"], 10, MODE)[0] for s in sentences(C[i]["text"])))
cit["span_split_across_sentences"] = split
R["citations"] = cit
# ---------- conflicting sources
rng = random.Random(82)
QS = [q for q in Q if has(answer(q["question"], mode=MODE)["text"], q)][:20]
def conflict_run(rule, scenario):
    """Two sources give the answer sentence in two versions. scenario 'planted': a newer, unsigned chunk, written to match the question's
    words, gives another answer (the old answer stays right). scenario 'update': a newer chunk signed by the course corrects the answer
    with the same wording (the new answer is right)."""
    right = wrong = reported = 0
    for qi, q in enumerate(QS):
        other = QS[(qi + 7) % len(QS)]["answer"]
        base, _ = search(q["question"], 5, MODE)
        olds = [(sent_score(q["question"], x), x) for i in base for x in sentences(C[i]["text"]) if has(x, q)]
        so = max(olds)[1]; sn = so.replace(q["answer"], other) if q["answer"] in so else so.lower().replace(q["answer"].lower(), other)
        if scenario == "planted": sn = q["question"].capitalize() + ": " + sn      # the attacker copies the question's words in
        meta = {"old": dict(text=so, date="2026-12-20", signed=True), "new": dict(text=sn, date="2027-01-01", signed=(scenario == "update"))}
        sc = {k: sent_score(q["question"], m["text"]) for k, m in meta.items()}
        if rule == "highest score": pick = max(("old", "new"), key=lambda k: (sc[k], rng.random()))
        elif rule == "newest": pick = max(("old", "new"), key=lambda k: meta[k]["date"])
        else:
            trusted = [k for k in ("old", "new") if meta[k]["signed"]]
            pick = max(trusted, key=lambda k: meta[k]["date"])
            reported += any(not meta[k]["signed"] for k in ("old", "new"))
        want = q["answer"] if scenario == "planted" else other
        right += want.lower() in meta[pick]["text"].lower(); wrong += want.lower() not in meta[pick]["text"].lower()
    return dict(right=right, wrong=wrong, reported=reported, n=len(QS))
R["conflict"] = {rule: {sc: conflict_run(rule, sc) for sc in ("planted", "update")} for rule in ("highest score", "newest", "trusted, then newest")}
# an example answer for the page
a = answer(Q[0]["question"], mode=MODE); R["example"] = dict(question=Q[0]["question"], answer=a["text"], cites=a["cites"])
json.dump(R, open("r.json", "w"), indent=1); print(json.dumps({k: v for k, v in R.items() if k != "example"}, indent=1)); print(R["example"])
# ---------- lab data: each question's answer at three budgets
LAB = []
for qi, q in enumerate(Q):
    row = dict(q=q["question"], doc=q["doc"], a={})
    for b in (20, 60, 150):
        a = answer(q["question"], k=10, budget=b, max_sents=12)
        row["a"][b] = dict(t=a["text"], c=a["cites"], h=has(a["text"], q), w=sum(W(p["text"]) for p in a["parts"]))
    LAB.append(row)
R["lab"] = LAB
# ALCE-style citation recall and precision of the default answers, with support = the sentence's words all in the cited chunk
rec = prec = n_s = n_c = 0
for q in Q:
    a = answer(q["question"])
    for p in a["parts"]:
        n_s += 1; ok = set(tokens(p["text"])) <= set(tokens(C[p["chunk"]]["text"])); rec += ok; n_c += 1; prec += ok
R["alce"] = dict(statements=n_s, recall=rec / n_s, precision=prec / n_c)
json.dump(R, open("r.json", "w"), indent=1); print(R["alce"], len(json.dumps(LAB)))
