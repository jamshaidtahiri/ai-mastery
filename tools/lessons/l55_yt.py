YT = [
(3, "MaxSim from a similarity table",
 "Given a table `S` with one row per question word and one column per chunk word (cosines), write `maxsim_from(S)`: the sum over rows of each row's largest value. Check it on the worked example's table.",
'''def maxsim_from(S):
    S = np.asarray(S)
    return ...

print(maxsim_from([[0.21, 0.30, 0.28, 0.10, 1.00, 0.62], [0.15, 0.22, 0.25, 0.12, 0.62, 1.00], [0.71, 0.55, 0.40, 0.05, 0.18, 0.12]]))''',
'''try:
    S0 = [[0.21, 0.30, 0.28, 0.10, 1.00, 0.62], [0.15, 0.22, 0.25, 0.12, 0.62, 1.00], [0.71, 0.55, 0.40, 0.05, 0.18, 0.12]]
    rng = np.random.default_rng(5); S1 = rng.uniform(-1, 1, (4, 9))
    if abs(maxsim_from(S0) - 2.71) < 1e-9 and abs(maxsim_from(S1) - S1.max(1).sum()) < 1e-9:
        print("Right: 2.71, as in the worked example. Each question word keeps only its best match, so one rare word in a long chunk still counts in full.")
    else:
        print(f"Not yet: got {maxsim_from(S0)}. Take the maximum of each row (axis=1), then add them.")
except (TypeError, ValueError):
    print("Not yet: run the cell above first, and replace the ... with S.max(axis=1).sum().")''',
'''def maxsim_from(S):
    S = np.asarray(S)
    return float(S.max(axis=1).sum())'''),
(5, "the first stage's ceiling",
 "A reranker can only reorder what the first stage found. Write `recall_at(depth)`: the share of the 60 questions whose answer is somewhere in BM25's top `depth`. How high can any reranker of the top 30 possibly score?",
'''def recall_at(depth):
    return ...

print(recall_at(10), recall_at(30))''',
'''try:
    rb = evaluate(C, Q, D, bm.scores, ks=(1, 10, 30, 100))
    want = lambda k: float(np.mean([r is not None and r <= k for r in rb["ranks"]]))
    if all(abs(recall_at(k) - want(k)) < 1e-9 for k in (5, 10, 30)):
        print(f"Right: {want(10):.0%} within 10 and {want(30):.0%} within 30. No reranker of the top 30 can find more than {want(30):.0%} of the answers, however clever.")
    else:
        print("Not yet. Use evaluate(C, Q, D, bm.scores)['ranks'] and count the ranks that are not None and at most depth.")
except (TypeError, ValueError):
    print("Not yet: run the cells above first. ranks = evaluate(C, Q, D, bm.scores)['ranks']; return np.mean([r is not None and r <= depth for r in ranks]).")''',
'''def recall_at(depth):
    ranks = evaluate(C, Q, D, bm.scores)["ranks"]
    return float(np.mean([r is not None and r <= depth for r in ranks]))'''),
(7, "how many bytes a word vector",
 "ColBERTv2 stores a word vector as a centre number plus a residual of `bits` per number. Write `bytes_per_vector(n=128, bits=2, centre_bytes=4)`. Check it against the paper's 20 and 36 bytes for 1 and 2 bits.",
'''def bytes_per_vector(n=128, bits=2, centre_bytes=4):
    return ...

print(bytes_per_vector(bits=1), bytes_per_vector(bits=2), bytes_per_vector(bits=2, centre_bytes=1))''',
'''try:
    if bytes_per_vector(bits=1) == 20 and bytes_per_vector(bits=2) == 36 and bytes_per_vector(bits=2, centre_bytes=1) == 33 and bytes_per_vector(n=64, bits=1, centre_bytes=2) == 10:
        print("Right: 20 and 36 bytes, as the paper says, against 256 bytes for 128 numbers in 16 bits; 33 with our 1-byte centre number for 256 centres.")
    else:
        print(f"Not yet: got {bytes_per_vector(bits=1)} and {bytes_per_vector(bits=2)}. Return centre_bytes + n * bits // 8.")
except (TypeError, ValueError):
    print("Not yet: run the cell above first, and replace the ... with centre_bytes + n * bits // 8.")''',
'''def bytes_per_vector(n=128, bits=2, centre_bytes=4):
    return centre_bytes + n * bits // 8'''),
]
