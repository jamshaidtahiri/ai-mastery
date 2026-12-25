YT = [
(3, "summaries for a narrower question",
 "Write `focused(q, level=\"C0\", k=3)`: rank the summaries at that level by BM25-style word overlap with the question (use `BM25([x[\"summary\"] for x in LEVELS[level]]).scores(q)`) and return the first three hub names of the top `k` communities. Try \"What does the course say about uncertainty and noisy sensors?\".",
'''def focused(q, level="C0", k=3):
    S = LEVELS[level]
    sc = ...                     # one score per summary
    best = ...                   # indices of the k highest scores
    return [[E[e]["name"] for e in S[i]["hubs"][:3]] for i in best]

print(focused("What does the course say about uncertainty and noisy sensors?"))''',
'''try:
    def _f(q, level="C0", k=3):
        S2 = LEVELS[level]; sc = BM25([x["summary"] for x in S2]).scores(q); b = list(np.argsort(-sc)[:k])
        return [[E[e]["name"] for e in S2[i]["hubs"][:3]] for i in b]
    qq = ["What does the course say about uncertainty and noisy sensors?", "How do machines hear speech?"]
    if all(focused(x, lv) == _f(x, lv) for x in qq for lv in ("C0", "C1")):
        print("Right:", focused(qq[0]), "- the word \"noisy\" pulls the diffusion community first, ahead of the Kalman filter's. Choosing which summaries to map over answers a narrower question cheaply, but word overlap on short summaries is crude; a model, or vectors, would rank them better.")
    else:
        print("Not yet. sc = BM25([x['summary'] for x in S]).scores(q); best = list(np.argsort(-sc)[:k]).")
except (TypeError, ValueError, KeyError):
    print("Not yet: run the cells above first. sc = BM25([x['summary'] for x in S]).scores(q); best = list(np.argsort(-sc)[:k]).")''',
'''def focused(q, level="C0", k=3):
    S = LEVELS[level]
    sc = BM25([x["summary"] for x in S]).scores(q)
    best = list(np.argsort(-sc)[:k])
    return [[E[e]["name"] for e in S[i]["hubs"][:3]] for i in best]'''),
(5, "a bigger search budget",
 "Write `ss_stages(budget)`: take search results for the global question `q`, in order, until adding the next chunk would pass `budget` words, and return how many of the 8 stages their lessons cover. Try 1,088, 4,000 and 16,000 words.",
'''def ss_stages(budget):
    picked, used = [], 0
    for i in np.argsort(-bm.scores(q)):
        ...
    return len(stages_in_chunks(picked))

print([ss_stages(b) for b in (1088, 4000, 16000)])''',
'''try:
    def _ss(b):
        p, u = [], 0
        for i in np.argsort(-bm.scores(q)):
            n = len(T[i].split())
            if u + n > b: break
            p.append(i); u += n
        return len(stages_in_chunks(p))
    got = [ss_stages(b) for b in (1088, 4000, 16000)]; want = [_ss(b) for b in (1088, 4000, 16000)]
    if got == want:
        print(f"Right: {got[0]}, {got[1]} and {got[2]} stages of 8 for 1,088, 4,000 and 16,000 words. The C0 summaries reached all 8 with 1,088.")
    else:
        print(f"Not yet: got {got}. Inside the loop: n = len(T[i].split()); if used + n > budget: break; picked.append(i); used += n.")
except (TypeError, ValueError, NameError):
    print("Not yet: run the cells above first, and fill the loop.")''',
'''def ss_stages(budget):
    picked, used = [], 0
    for i in np.argsort(-bm.scores(q)):
        n = len(T[i].split())
        if used + n > budget: break
        picked.append(i); used += n
    return len(stages_in_chunks(picked))'''),
]
