# BM25 from Lesson 54, and four ways to keep a person's search inside what they may read.
STOP = set("the a an of for to and is at in on if from be by its it after before next during".split())
def tok(t): return [w for w in re.findall(r"[a-z0-9]+", t.lower()) if w not in STOP]
class BM25:
    def __init__(s, docs, k1=1.2, b=0.75):
        s.docs = docs; s.tf = [Counter(tok(d["text"])) for d in docs]; s.len = [sum(c.values()) for c in s.tf]
        s.avg = sum(s.len) / len(docs); s.N = len(docs); s.df = Counter(w for c in s.tf for w in c); s.k1, s.b = k1, b
    def idf(s, w): return math.log(1 + (s.N - s.df[w] + 0.5) / (s.df[w] + 0.5))
    def score(s, i, q):
        c = s.tf[i]; out = 0
        for w in q:
            if w in c: f = c[w]; out += s.idf(w) * f * (s.k1 + 1) / (f + s.k1 * (1 - s.b + s.b * s.len[i] / s.avg))
        return out
    def search(s, query, k, allow=None):
        q = tok(query); idx = range(s.N) if allow is None else [i for i in range(s.N) if allow(s.docs[i])]
        return sorted(idx, key=lambda i: -s.score(i, q))[:k]
INDEX = BM25(DOCS)
Q = [(f"what is known about the {p} of drone {d}", (d, p)) for d in DRONES for p in PARTS]
K = 5
def method(name, user, q):
    ok = lambda d: may_read(user, d)
    if name == "no filter": return INDEX.search(q, K)
    if name == "filter after top 5": return [i for i in INDEX.search(q, K) if ok(DOCS[i])]
    if name == "filter after top 20": return [i for i in INDEX.search(q, 20) if ok(DOCS[i])][:K]
    if name == "filter before ranking": return INDEX.search(q, K, allow=ok)
for m in ["no filter", "filter after top 5", "filter after top 20", "filter before ranking"]:
    leak = n = 0; rec = []
    for u in USERS:
        for q, tp in Q:
            got = method(m, u, q); n += 1; leak += any(not may_read(u, DOCS[i]) for i in got)
            rel = {i for i, d in enumerate(DOCS) if d["topic"][:2] == tp and may_read(u, d)}
            rec.append(len(rel & {i for i in got if may_read(u, DOCS[i])}) / min(K, len(rel)))
    print(f"{m:<22} leaked in {leak / n:6.1%} of searches   recall@5 {sum(rec) / len(rec):.3f}")