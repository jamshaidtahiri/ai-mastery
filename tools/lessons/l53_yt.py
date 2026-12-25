YT = [
(1, "recall at ten",
 "Write `recall10(ids, true_set)`: the share of the true ten nearest (a set) that appear among the returned `ids`. Try it on a made-up answer that keeps the best seven and adds three wrong ones.",
'''def recall10(ids, true_set):
    return ...

best = list(np.argsort(-(X @ Qv[0]))[:7]) + [0, 1, 2]
print(recall10(best, truth[0]))''',
'''try:
    best = list(np.argsort(-(X @ Qv[0]))[:7]) + [N - 1, N - 2, N - 3]; t0 = truth[0]
    want = len(t0 & set(best)) / 10
    if abs(recall10(best, t0) - want) < 1e-9 and abs(recall10(list(t0), t0) - 1) < 1e-9 and abs(recall10([], t0)) < 1e-9:
        print(f"Right: {recall10(best, t0):.1f} for the made-up answer, 1.0 for the exact one, 0 for nothing.")
    else:
        print("Not yet. Return len(true_set & set(ids)) / 10.")
except (TypeError, ValueError):
    print("Not yet: run the cell above first, and replace the ... with len(true_set & set(ids)) / 10.")''',
'''def recall10(ids, true_set):
    return len(true_set & set(ids)) / 10'''),
(3, "the cheapest setting that is good enough",
 "Write `cheapest_nprobe(target)`: the smallest number of IVF lists (1 to 141) whose average recall@10 over the 200 questions reaches `target`. Which setting gives 95%?",
'''def cheapest_nprobe(target):
    for npb in range(1, 142):
        rec = ...                # average recall@10 over the 200 questions with npb lists
        if rec >= target:
            return npb

print(cheapest_nprobe(0.95))''',
'''try:
    def _rec(npb): return np.mean([len(tr & set(ivf.search(q, 10, npb)[0])) / 10 for q, tr in zip(Qv, truth)])
    want = next(n for n in range(1, 142) if _rec(n) >= 0.95); got = cheapest_nprobe(0.95)
    if got == want:
        print(f"Right: {got} lists reach 95% here, comparing about {np.mean([ivf.search(q, 10, got)[1] for q in Qv]):.0f} of {N:,} vectors. Pick the target first, then the setting.")
    else:
        print(f"Not yet: got {got}, expected {want}. rec = np.mean([len(tr & set(ivf.search(q, 10, npb)[0])) / 10 for q, tr in zip(Qv, truth)]).")
except (TypeError, ValueError):
    print("Not yet: run the cells above first. rec = np.mean([len(tr & set(ivf.search(q, 10, npb)[0])) / 10 for q, tr in zip(Qv, truth)]).")''',
'''def cheapest_nprobe(target):
    for npb in range(1, 142):
        rec = np.mean([len(tr & set(ivf.search(q, 10, npb)[0])) / 10 for q, tr in zip(Qv, truth)])
        if rec >= target:
            return npb'''),
(7, "only what the user may see",
 "Write `allowed_top10(q)`: exact search over only the vectors whose `allowed` flag is True, returning the indices of the ten best. Check that no restricted vector ever comes back.",
'''def allowed_top10(q):
    ok = np.where(allowed)[0]
    return ...                   # the ten best of X[ok], as indices into X

print(allowed_top10(Qv[0]))''',
'''try:
    good = True
    for q in Qv[:50]:
        ids = np.asarray(allowed_top10(q)); ok = np.where(allowed)[0]; want = ok[np.argsort(-(X[ok] @ q))[:10]]
        good &= len(ids) == 10 and bool(allowed[ids].all()) and set(ids.tolist()) == set(want.tolist())
    if good:
        print("Right: always ten results, never a restricted one, and nothing restricted was ranked at all. Databases do the same with a metadata filter inside the index.")
    else:
        print("Not yet. Score only X[ok], take the ten best positions, and map them back with ok[...].")
except (TypeError, ValueError, IndexError):
    print("Not yet: run the cell above first. Return ok[np.argsort(-(X[ok] @ q))[:10]].")''',
'''def allowed_top10(q):
    ok = np.where(allowed)[0]
    return ok[np.argsort(-(X[ok] @ q))[:10]]'''),
]
