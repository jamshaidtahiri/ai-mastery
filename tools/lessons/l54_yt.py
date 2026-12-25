YT = [
(1, "one term of BM25",
 "Write `bm25_part(idf, f, length, avg, k1=1.2, b=0.75)`: what one word adds to a chunk's BM25 score. Check it on “atari” in the worked example (IDF 4.71, used twice, 125 words against an average of 117.2).",
'''def bm25_part(idf, f, length, avg, k1=1.2, b=0.75):
    return ...

print(round(bm25_part(4.71, 2, 125, 117.2), 2))''',
'''try:
    ok = all(abs(bm25_part(i, f, L, a) - i * f * 2.2 / (f + 1.2 * (1 - 0.75 + 0.75 * L / a))) < 1e-9 for i, f, L, a in ((4.71, 2, 125, 117.2), (1.46, 7, 125, 117.2), (3.0, 1, 60, 117.2)))
    if ok:
        print(f"Right: {bm25_part(4.71, 2, 125, 117.2):.2f} for atari. Used 100 times it would add only {bm25_part(4.71, 100, 125, 117.2):.2f}: saturation stops at IDF times (k1 + 1).")
    else:
        print("Not yet. Return idf * f * (k1 + 1) / (f + k1 * (1 - b + b * length / avg)).")
except (TypeError, ValueError, ZeroDivisionError):
    print("Not yet: run the cell above first, and replace the ... with idf * f * (k1 + 1) / (f + k1 * (1 - b + b * length / avg)).")''',
'''def bm25_part(idf, f, length, avg, k1=1.2, b=0.75):
    return idf * f * (k1 + 1) / (f + k1 * (1 - b + b * length / avg))'''),
(3, "RRF from two ranked lists",
 "Write `rrf_lists(list_a, list_b, k=60)`: given two lists of chunk ids in rank order, return a dict from each id to its RRF score (1 ÷ (k + rank) summed over the lists it appears in, ranks from 1).",
'''def rrf_lists(list_a, list_b, k=60):
    out = {}
    # for each list, for each position r (from 1) and id x, add 1 / (k + r) to out[x]
    return out

print(rrf_lists(["A", "D", "B"], ["B", "F", "A"], k=10))''',
'''try:
    got = rrf_lists(["A", "D", "B", "C"], ["B", "F", "C", "A"], k=10)
    want = {"A": 1/11 + 1/14, "D": 1/12, "B": 1/13 + 1/11, "C": 1/14 + 1/13, "F": 1/12}
    if set(got) == set(want) and all(abs(got[x] - want[x]) < 1e-12 for x in want):
        best = max(got, key=got.get)
        print(f"Right: {best} wins with {got[best]:.3f}: third in one list but first in the other beats first in one list and absent from the other.")
    else:
        print(f"Not yet: got {got}. Use enumerate(lst, start=1) and out[x] = out.get(x, 0) + 1 / (k + r).")
except (TypeError, ValueError, AttributeError):
    print("Not yet: run the cell above first. Use enumerate(lst, start=1) and out[x] = out.get(x, 0) + 1 / (k + r).")''',
'''def rrf_lists(list_a, list_b, k=60):
    out = {}
    for lst in (list_a, list_b):
        for r, x in enumerate(lst, start=1):
            out[x] = out.get(x, 0) + 1 / (k + r)
    return out'''),
(7, "rank by trusted source",
 "Mark the planted chunk as untrusted. Write `trusted_scores(scores, trusted, penalty=0.5)`: multiply the score of every untrusted chunk by `penalty`. Where does the real answer rank now?",
'''def trusted_scores(scores, trusted, penalty=0.5):
    return ...

trusted = np.array([True] * len(T) + [False])
s2 = trusted_scores(bm2.scores(qa["question"]), trusted)
print("real answer rank:", int((s2 > s2[good]).sum()) + 1)''',
'''try:
    trusted = np.array([True] * len(T) + [False]); raw = bm2.scores(qa["question"]); s2 = np.asarray(trusted_scores(raw, trusted))
    want = np.where(trusted, raw, raw * 0.5)
    if s2.shape == raw.shape and np.allclose(s2, want):
        r = int((s2 > s2[good]).sum()) + 1; rp = int((s2 > s2[-1]).sum()) + 1
        print(f"Right: the real answer is now rank {r} and the plant rank {rp}. The defence used where the text came from, not what it said.")
    else:
        print("Not yet. Return np.where(trusted, scores, scores * penalty).")
except (TypeError, ValueError):
    print("Not yet: run the cell above first, and replace the ... with np.where(trusted, scores, scores * penalty).")''',
'''def trusted_scores(scores, trusted, penalty=0.5):
    return np.where(trusted, scores, scores * penalty)'''),
]
