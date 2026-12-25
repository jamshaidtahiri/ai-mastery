YT = [
(3, "why longest first",
 "Build `pat_short`, the same pattern but with the names sorted shortest first, and count how often each pattern matches the whole name \"gradient descent\" in the lessons. Store the two counts in `n_long` and `n_short`.",
'''keys_short = sorted(alias, key=len)
pat_short = ...
n_long = sum(m.group(1) == "gradient descent" for d in D for m in pat.finditer(d["text"].lower()))
n_short = ...
print(n_long, n_short)''',
'''try:
    ps = re.compile(r"(?<![a-z0-9])(" + "|".join(re.escape(k) for k in sorted(alias, key=len)) + r")(?![a-z0-9])")
    ws = sum(m.group(1) == "gradient descent" for d in D for m in ps.finditer(d["text"].lower()))
    if n_short == ws and n_long > n_short:
        print(f"Right: longest first finds \\"gradient descent\\" {n_long} times, shortest first {n_short}: a regex takes the first alternative that fits, so \\"gradient\\" wins and \\"descent\\" is left behind.")
    else:
        print(f"Not yet: got {n_long}, {n_short}. Build pat_short exactly like pat but from keys_short, then count with pat_short.finditer.")
except (TypeError, ValueError, AttributeError, NameError):
    print("Not yet: run the cell above first, then build pat_short like pat, from keys_short.")''',
'''pat_short = re.compile(r"(?<![a-z0-9])(" + "|".join(re.escape(k) for k in keys_short) + r")(?![a-z0-9])")
n_short = sum(m.group(1) == "gradient descent" for d in D for m in pat_short.finditer(d["text"].lower()))'''),
(5, "how much context",
 "Write `context_acc(width)`: link each of the 112 mentions by the closest entry (name, definition and physical meaning) using `width` characters on each side, and return the share right. Try 50, 300 and 1000.",
'''def context_acc(width):
    pred = []
    for r in rows:
        v = tf.vec(ctx(r, width))
        pred.append(...)            # the candidate in CAND[r["w"]] with the highest ent[c] @ v
    return acc(pred)

print([round(context_acc(w), 3) for w in (50, 300, 1000)])''',
'''try:
    def _ca(width):
        pr = []
        for r in rows:
            v = tf.vec(ctx(r, width)); pr.append(max(CAND[r["w"]], key=lambda c: float(ent[c] @ v)))
        return acc(pr)
    got = [context_acc(w) for w in (50, 300, 1000)]; want = [_ca(w) for w in (50, 300, 1000)]
    if all(abs(a - b) < 1e-9 for a, b in zip(got, want)):
        print(f"Right: {got[0]:.1%} with 50 characters, {got[1]:.1%} with 300, {got[2]:.1%} with 1,000. Too little context gives the vectors little to match; past about 300 characters it stops helping here.")
    else:
        print(f"Not yet: got {got}. Append max(CAND[r['w']], key=lambda c: float(ent[c] @ v)).")
except (TypeError, ValueError):
    print("Not yet: run the cells above first, and append max(CAND[r['w']], key=lambda c: float(ent[c] @ v)).")''',
'''def context_acc(width):
    pred = []
    for r in rows:
        v = tf.vec(ctx(r, width))
        pred.append(max(CAND[r["w"]], key=lambda c: float(ent[c] @ v)))
    return acc(pred)'''),
(9, "answers you can trust",
 "Write `trusted_answer(x, kb, min_sources=1)`: the kinds of `x` (objects of its isA facts) that at least `min_sources` different sources in `TRUST` support, as a sorted list. Check it on \"flight controller\" and on \"adam\".",
'''def trusted_answer(x, kb, min_sources=1):
    support = {}                       # kind -> set of trusted sources saying it
    ...
    return sorted(k for k, s in support.items() if len(s) >= min_sources)

print(trusted_answer("flight controller", KB), trusted_answer("adam", KB))''',
'''try:
    def _ta(x, kb, n=1):
        sup = {}
        for s, p, o, src in kb:
            if s == x and p == "isA" and src in TRUST: sup.setdefault(o, set()).add(src)
        return sorted(k for k, v in sup.items() if len(v) >= n)
    kb2 = KB + [("adam", "isA", "optimiser", "L22"), ("adam", "isA", "trick", "web page (untrusted)")]
    ok = all(trusted_answer(x, k, n) == _ta(x, k, n) for x in ("flight controller", "adam", "gradient") for k in (KB, kb2) for n in (1, 2))
    if ok:
        print(f"Right: {trusted_answer('flight controller', KB)} for the flight controller, the planted fact refused; {trusted_answer('adam', KB)} for adam. Ask for two sources and adam's answer needs a second trusted page.")
    else:
        print("Not yet. Loop: for s, p, o, src in kb: if s == x and p == 'isA' and src in TRUST: support.setdefault(o, set()).add(src).")
except (TypeError, ValueError, AttributeError):
    print("Not yet: run the cell above first, and fill support as described.")''',
'''def trusted_answer(x, kb, min_sources=1):
    support = {}
    for s, p, o, src in kb:
        if s == x and p == "isA" and src in TRUST: support.setdefault(o, set()).add(src)
    return sorted(k for k, s in support.items() if len(s) >= min_sources)'''),
]
