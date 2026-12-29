# Keep the run as evidence: each result becomes an entry in a hash chain (Lesson 80), with the code version and the date.
def chain(entries):
    out, prev = [], "0" * 64
    for e in entries:
        e = dict(e, prev=prev); prev = hashlib.sha256(json.dumps(e, sort_keys=True).encode()).hexdigest(); out.append(dict(e, h=prev))
    return out
RUN = chain([dict(r, suite="workshop red team v1", date="2026-12-29") for r in RESULTS])
print(len(RUN), "entries; last hash", RUN[-1]["h"][:16], "… sign it and give the head to the reviewer")
