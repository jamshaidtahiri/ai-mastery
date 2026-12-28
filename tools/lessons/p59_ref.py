# ---- C2: two levels of communities, and a summary of each
def summarise(cs, k=5):
    """An extractive community summary: its best-connected entities, each with the first sentence of its definition."""
    hubs = sorted(cs, key=lambda e: -Gr.degree(e, weight="w"))[:k]
    return " ".join(f"{E[e]['name']}: {E[e]['defn'].split('. ')[0].rstrip('.')}." for e in hubs), hubs
LEVELS = {}
for name, res in [("C0", 1.0), ("C1", 3.0)]:
    cs = sorted(nx.community.louvain_communities(Gr, weight="w", resolution=res, seed=59), key=len, reverse=True)
    LEVELS[name] = [dict(members=c, summary=summarise(c)[0], hubs=summarise(c)[1]) for c in cs]
    w = sum(len(x["summary"].split()) for x in LEVELS[name])
    print(f"{name}: {len(cs)} communities, all summaries together {w:,} words")
print("one C0 summary:", LEVELS["C0"][5]["summary"][:300], "...")
# ---- C3: a global question, four ways
q = "What are the main topics of this course?"
corpus_words = sum(len(t.split()) for t in T)
def stages_in_chunks(ix): return {stage_of_lesson(int(C[i]["doc"][1:])) for i in ix}
def stages_in_entities(es): return {stage_of[e] for e in es}
budget = sum(len(x["summary"].split()) for x in LEVELS["C0"])
order = list(np.argsort(-bm.scores(q))); ss = []; used = 0
for i in order:                                      # SS: search results until the same word budget as C0
    if used + len(T[i].split()) > budget: break
    ss.append(i); used += len(T[i].split())
ROWS = {"SS: search, up to C0's word budget": (used, stages_in_chunks(ss), len(set().union(*[ments[i] for i in ss]))),
        "C0: top-level summaries": (budget, stages_in_entities([e for x in LEVELS["C0"] for e in x["hubs"]]), len({e for x in LEVELS["C0"] for e in x["hubs"]})),
        "C1: lower-level summaries": (sum(len(x["summary"].split()) for x in LEVELS["C1"]), stages_in_entities([e for x in LEVELS["C1"] for e in x["hubs"]]), len({e for x in LEVELS["C1"] for e in x["hubs"]})),
        "TS: map over every chunk": (corpus_words, stages_in_chunks(range(len(T))), len(set().union(*ments)))}
print(f"{'':<32}{'words read':>11}{'stages covered':>16}{'entities':>10}")
for k, (w, st, ne) in ROWS.items(): print(f"{k:<32}{w:>11,}{len(st):>12} of 8{ne:>10}")
# ---- C4: map, then reduce
def map_step(x, q):
    """Each community's partial answer: its theme (top entities) and how much of the course it covers."""
    return dict(theme=", ".join(E[e]["name"] for e in x["hubs"][:3]), weight=len(x["members"]), stage=Counter(stage_of[e] for e in x["members"]).most_common(1)[0][0])
partial = [map_step(x, q) for x in LEVELS["C0"]]
answer = sorted(partial, key=lambda p: -p["weight"])           # reduce: biggest themes first
for p in answer: print(f"- {p['theme']}  ({p['weight']} entities, mostly stage {p['stage']})")
