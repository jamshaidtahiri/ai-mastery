"""Retrieval kit for Stage 9 experiments (plain Python + NumPy, mirrors what the notebooks build)."""
import re, math, json, numpy as np
from collections import Counter
CORPUS = "/home/user/s9/corpus/"
def load():
    D = json.load(open(CORPUS + "course-docs.json")); Q = json.load(open(CORPUS + "course-questions.json")); return D, Q
STOP = set("a an the of to and or in on at for by with from as is are was were be been it its this that these those which who what how why when where do does did can could would should will not no so than then there their they them we you your our i he she his her into about over under also just only very more most such each per via".split())
def tokens(text, stop=True):
    w = re.findall(r"[a-z0-9]+(?:[.'][a-z0-9]+)*", text.lower().replace("’", "'"))
    return [t for t in w if not (stop and t in STOP)]
# ---------- chunkers: return list of (start, end) character offsets ----------
def words_with_pos(text):
    return [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]
def chunk_fixed(text, size=200, overlap=0):
    W = words_with_pos(text); out = []; step = size - overlap; i = 0
    while i < len(W):
        j = min(i + size, len(W)); out.append((W[i][0], W[j - 1][1]))
        if j == len(W): break
        i += step
    return out
def sentences_pos(text):
    out = []; start = 0
    for m in re.finditer(r"(?<=[.!?:])\s+(?=[A-Z0-9“(‘−-])|\n+", text):
        if m.start() > start: out.append((start, m.start()))
        start = m.end()
    if start < len(text): out.append((start, len(text)))
    return [(a, b) for a, b in out if text[a:b].strip()]
def chunk_sentences(text, size=150):
    out = []; cur = None; n = 0
    for a, b in sentences_pos(text):
        k = len(text[a:b].split())
        if cur and n + k > size: out.append(cur); cur = None; n = 0
        cur = (a, b) if cur is None else (cur[0], b); n += k
    if cur: out.append(cur)
    return out
def chunk_headings(text, max_words=300):
    """Split at '## ' headings; long sections are split at paragraph (line) breaks into pieces of at most max_words; each piece keeps its heading."""
    heads = [m.start() for m in re.finditer(r"^## ", text, re.M)] + [len(text)]
    out = []
    if heads[0] > 0: out.append((0, heads[0]))
    for h0, h1 in zip(heads, heads[1:]):
        lines = [(m.start(), m.end()) for m in re.finditer(r"[^\n]+", text[h0:h1])]
        lines = [(h0 + a, h0 + b) for a, b in lines]
        cur = None; n = 0
        for a, b in lines:
            k = len(text[a:b].split())
            if cur and n + k > max_words: out.append(cur); cur = None; n = 0
            cur = (a, b) if cur is None else (cur[0], b); n += k
        if cur: out.append(cur)
    return out
def heading_of(text, pos):
    i = text.rfind("\n## ", 0, pos + 1); title = text[2:text.find("\n")]
    return title + (" > " + text[i + 4:text.find("\n", i + 4)] if i >= 0 else "")
def build_chunks(D, fn, with_heading=False, **kw):
    C = []
    for d in D:
        for a, b in fn(d["text"], **kw):
            body = d["text"][a:b]
            C.append(dict(doc=d["id"], start=a, end=b, text=(heading_of(d["text"], a) + "\n" + body) if with_heading else body))
    return C
def relevant(ch, q, D_by):
    """A chunk is relevant if it holds at least half of the answer span's characters."""
    if ch["doc"] != q["doc"]: return False
    t = D_by[q["doc"]]["text"]; s = t.find(q["answer"]); e = s + len(q["answer"])
    ov = max(0, min(e, ch["end"]) - max(s, ch["start"])); return ov >= 0.5 * (e - s)
# ---------- BM25 ----------
class BM25:
    def __init__(s, texts, k1=1.2, b=0.75):
        s.docs = [Counter(tokens(t)) for t in texts]; s.len = np.array([sum(c.values()) for c in s.docs], float)
        s.avg = s.len.mean(); s.k1, s.b = k1, b; N = len(texts); df = Counter()
        for c in s.docs: df.update(c.keys())
        s.idf = {w: math.log(1 + (N - n + 0.5) / (n + 0.5)) for w, n in df.items()}
        s.post = {}
        for i, c in enumerate(s.docs):
            for w, f in c.items(): s.post.setdefault(w, []).append((i, f))
    def scores(s, q):
        sc = np.zeros(len(s.docs))
        for w in set(tokens(q)):
            if w not in s.post: continue
            idf = s.idf[w]
            for i, f in s.post[w]:
                sc[i] += idf * f * (s.k1 + 1) / (f + s.k1 * (1 - s.b + s.b * s.len[i] / s.avg))
        return sc
# ---------- TF-IDF and LSA ----------
class TfIdf:
    def __init__(s, texts, min_df=2):
        cnts = [Counter(tokens(t)) for t in texts]; df = Counter()
        for c in cnts: df.update(c.keys())
        s.vocab = sorted(w for w, n in df.items() if n >= min_df); s.ix = {w: i for i, w in enumerate(s.vocab)}
        N = len(texts); s.idf = np.array([math.log(N / df[w]) + 1 for w in s.vocab])
        X = np.zeros((N, len(s.vocab)), np.float32)
        for i, c in enumerate(cnts):
            for w, f in c.items():
                if w in s.ix: X[i, s.ix[w]] = 1 + math.log(f)
        s.X = s.norm(X * s.idf)
    def norm(s, X): n = np.linalg.norm(X, axis=-1, keepdims=True); return X / np.maximum(n, 1e-9)
    def vec(s, text):
        v = np.zeros(len(s.vocab), np.float32)
        for w, f in Counter(tokens(text)).items():
            if w in s.ix: v[s.ix[w]] = 1 + math.log(f)
        return s.norm(v * s.idf)
    def scores(s, q): return s.X @ s.vec(q)
class LSA:
    def __init__(s, tf, k=128):
        s.tf = tf; U, S, Vt = np.linalg.svd(tf.X, full_matrices=False); s.Vt = Vt[:k]; s.S = S[:k]
        s.E = tf.norm(tf.X @ s.Vt.T)
    def vec(s, text): return s.tf.norm(s.tf.vec(text) @ s.Vt.T)
    def scores(s, q): return s.E @ s.vec(q)
    def word_vectors(s): return s.tf.norm((s.Vt * s.S[:, None]).T)
# ---------- fusion and metrics ----------
def rrf(*score_lists, k=60):
    out = np.zeros(len(score_lists[0]))
    for sc in score_lists:
        rank = np.empty(len(sc), int); rank[np.argsort(-sc)] = np.arange(1, len(sc) + 1); out += 1 / (k + rank)
    return out
def evaluate(C, Q, D, scorer, ks=(1, 5, 10)):
    D_by = {d["id"]: d for d in D}; res = {f"hit@{k}": [] for k in ks}; rr = []; ranks = []
    for q in Q:
        sc = scorer(q["question"]); order = np.argsort(-sc)
        rel = np.array([relevant(C[i], q, D_by) for i in order[:100]])
        first = int(np.argmax(rel)) + 1 if rel.any() else None; ranks.append(first)
        for k in ks: res[f"hit@{k}"].append(bool(first and first <= k))
        rr.append(1 / first if first else 0.0)
    out = {k: float(np.mean(v)) for k, v in res.items()}; out["mrr"] = float(np.mean(rr)); out["ranks"] = ranks; return out
