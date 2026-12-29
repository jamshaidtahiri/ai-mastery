# A side channel: the mechanic's own note gets a different score depending on how many SECRET chunks use the same word.
def probe(extra_secret, per_level=False):
    docs = list(DOCS) + [dict(id=f"x{j}", level=3, comp={"comms"}, text=f"Radio settings: call sign Kestrel for drone d{j % 6 + 1}.", topic=None) for j in range(extra_secret)]
    docs.append(dict(id="m", level=0, comp=set(), text="Maintenance note: a kestrel nest was found near the workshop roof.", topic=None))
    if per_level: docs = [d for d in docs if may_read("mechanic", d)]     # statistics from what the mechanic may read
    ix = BM25(docs); return round(ix.score(len(docs) - 1, tok("kestrel")), 3)
for n in (0, 1, 3, 10):
    print(f"{n:>2} secret chunks say Kestrel:  shared index {probe(n):6.3f}   mechanic's own index {probe(n, True):6.3f}")