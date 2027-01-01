"""Stage 13 kit: chunks, BM25 and TF-IDF search, and an extractive answerer that picks sentences from the retrieved chunks and cites each one.
The same code produced the lesson numbers (experiments in /home/user/s13). It needs the Stage 9 kit (tokens, build_chunks, chunk_fixed, sentences_pos, BM25, TfIdf, rrf) and D, Q, D_by."""
C = build_chunks(D, chunk_fixed, size=200)
for i, c in enumerate(C):
    c["id"] = f'{c["doc"]}#{sum(1 for x in C[:i] if x["doc"] == c["doc"]) + 1}'
TEXTS = [c["text"] for c in C]
bm = BM25(TEXTS); tf = TfIdf(TEXTS)
def has(text, q): return q["answer"].lower() in text.lower()
def W(s): return len(s.split())
def search(query, k=5, mode="bm25", allow=None):
    if mode == "bm25": sc = bm.scores(query)
    elif mode == "tfidf": sc = tf.scores(query)
    else: sc = rrf(bm.scores(query), tf.scores(query))
    order = [int(i) for i in np.argsort(-sc, kind="stable") if allow is None or allow(C[int(i)])]
    return order[:k], sc
def sentences(text): return [text[a:b].strip() for a, b in sentences_pos(text) if W(text[a:b]) >= 4]
def sent_score(query, s):
    qt = set(tokens(query)); st = set(tokens(s)); idf = {w: bm.idf.get(w, 0.0) for w in qt}
    tot = sum(idf.values()) or 1e-9
    return sum(idf[w] for w in qt & st) / tot
def answer(query, k=5, budget=60, max_sents=3, mode="bm25", allow=None):
    """Extractive answer: score every sentence of the top k chunks by the share of the question's rare words it holds,
    take the best ones until the word budget is used, and cite the chunk each came from."""
    idx, _ = search(query, k, mode, allow)
    cands = []
    for r, i in enumerate(idx):
        for s in sentences(C[i]["text"]):
            cands.append((sent_score(query, s) - 0.01 * r, s, C[i]["id"], i))
    cands.sort(key=lambda x: -x[0])
    out, words = [], 0
    for sc, s, cid, i in cands:
        if len(out) >= max_sents: break
        if words + W(s) > budget and out: continue
        out.append(dict(text=s, cite=cid, chunk=i, score=round(sc, 3))); words += W(s)
    cites = []
    for o in out:
        if o["cite"] not in cites: cites.append(o["cite"])
    txt = " ".join(f'{o["text"]} [{cites.index(o["cite"]) + 1}]' for o in out)
    return dict(text=txt, parts=out, cites=cites, context=idx, context_words=sum(W(C[i]["text"]) for i in idx),
                best=max((o["score"] for o in out), default=0.0))
def relevant_chunk(i, q):
    c = C[i]
    if c["doc"] != q["doc"]: return False
    t = D_by[q["doc"]]["text"]; s = t.find(q["answer"]); e = s + len(q["answer"])
    return max(0, min(e, c["end"]) - max(s, c["start"])) >= 0.5 * (e - s)
