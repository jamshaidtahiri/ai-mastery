YT = [
(1, "IDF by hand",
 "Write `idf(word)`: count the chunks in `T` whose words (from `tokens`) include `word`, and return log(N ÷ df) + 1. Compare with the vocabulary's value for “kalman” and “drone”.",
'''def idf(word):
    df = ...                     # how many chunks contain the word
    return ...

print(round(idf("kalman"), 2), round(idf("drone"), 2))''',
'''try:
    ok = all(abs(idf(w) - tf.idf[tf.ix[w]]) < 1e-9 for w in ("kalman", "drone", "filter", "barometer"))
    if ok:
        print(f"Right: kalman {idf('kalman'):.2f}, drone {idf('drone'):.2f}. Eight chunks against 91: the rarer word weighs twice as much.")
    else:
        print(f"Not yet: got {idf('kalman')}, expected {tf.idf[tf.ix['kalman']]:.4f}. df = sum(word in set(tokens(t)) for t in T); return math.log(len(T) / df) + 1.")
except (TypeError, ValueError, ZeroDivisionError):
    print("Not yet: run the cell above first. df = sum(word in set(tokens(t)) for t in T); return math.log(len(T) / df) + 1.")''',
'''def idf(word):
    df = sum(word in set(tokens(t)) for t in T)
    return math.log(len(T) / df) + 1'''),
(3, "how alike are two texts?",
 "Write `lsa_cos(a, b)`: the cosine of two texts in the 128-number LSA built below (`ls_k.vec` gives a unit vector). Then try two texts with the same meaning and few shared words.",
'''ls_k = LSA(tf, 128)
def lsa_cos(a, b):
    return ...

print(round(lsa_cos("speech recognition offline", "turning spoken words into text without a network"), 2))''',
'''try:
    pairs = [("speech recognition offline", "turning spoken words into text without a network"), ("kalman filter", "barometer and accelerometer"), ("chess engine", "voice banking")]
    got = [lsa_cos(a, b) for a, b in pairs]; want = [float(ls_k.vec(a) @ ls_k.vec(b)) for a, b in pairs]
    if np.allclose(got, want):
        print(f"Right: {got[0]:.2f}, {got[1]:.2f} and {got[2]:.2f}. The Kalman pair shares no word yet scores high, because those words share lessons; the unrelated pair is near zero.")
    else:
        print("Not yet. Return float(ls_k.vec(a) @ ls_k.vec(b)).")
except (TypeError, ValueError):
    print("Not yet: run the cell above first, and replace the ... with float(ls_k.vec(a) @ ls_k.vec(b)).")''',
'''def lsa_cos(a, b):
    return float(ls_k.vec(a) @ ls_k.vec(b))'''),
(7, "count matching bits",
 "With one bit per number, a vector is its signs. Write `bit_score(Eb, qb)`: for every row of the True/False array `Eb`, how many of its bits equal the question's bits `qb`. More matching bits means more alike.",
'''def bit_score(Eb, qb):
    return ...                   # one count per row

Eb = E > 0; qb = QV[0] > 0
print(bit_score(Eb, qb)[:5])''',
'''try:
    Eb = E > 0; qb = QV[0] > 0; got = np.asarray(bit_score(Eb, qb))
    if got.shape == (len(E),) and np.array_equal(got, (Eb == qb).sum(1)):
        same = np.array_equal(np.argsort(-got, kind="stable")[:5], np.argsort(-(np.where(Eb, 1, -1) @ np.where(qb, 1, -1)), kind="stable")[:5])
        print(f"Right: the best chunk matches {got.max()} of 128 bits. Ranking by matching bits is the same as the ±1 dot product{' (same top 5 here)' if same else ''}, and a processor counts bits in one instruction.")
    else:
        print("Not yet. Return (Eb == qb).sum(axis=1): compare every bit, then count the matches in each row.")
except (TypeError, ValueError):
    print("Not yet: run the cells above first, and replace the ... with (Eb == qb).sum(axis=1).")''',
'''def bit_score(Eb, qb):
    return (Eb == qb).sum(axis=1)'''),
]
