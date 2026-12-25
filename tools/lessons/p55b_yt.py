YT = [
(1, "score a chunk by its centres",
 "Write `approx_score(qv, i)`: centroid interaction for chunk `i`. Score the question vectors `qv` against all centres (`qv @ Cn.T`), keep only the columns of the centres chunk `i` uses (`np.unique(cent_of[i])`), and add each question word's best. Compare it with the exact `full_maxsim`.",
'''def approx_score(qv, i):
    S = qv @ Cn.T
    return ...

qv = qvecs("which spacecraft computer used a Kalman filter")
print(round(approx_score(qv, 0), 3), round(full_maxsim(qv, 0), 3))''',
'''try:
    qv = qvecs("which spacecraft computer used a Kalman filter"); ok = True
    for i in (0, 5, 100, 354):
        ok &= abs(approx_score(qv, i) - float((qv @ Cn.T)[:, np.unique(cent_of[i])].max(1).sum())) < 1e-6
    if ok:
        a = np.array([approx_score(qv, i) for i in range(len(T))]); e = np.array([full_maxsim(qv, i) for i in range(len(T))])
        print(f"Right. Over all chunks the centre score and the exact score correlate at {np.corrcoef(a, e)[0, 1]:.2f}: good enough to decide which few deserve the exact one.")
    else:
        print("Not yet. Return float(S[:, np.unique(cent_of[i])].max(axis=1).sum()).")
except (TypeError, ValueError, IndexError):
    print("Not yet: run the cell above first, and replace the ... with float(S[:, np.unique(cent_of[i])].max(axis=1).sum()).")''',
'''def approx_score(qv, i):
    S = qv @ Cn.T
    return float(S[:, np.unique(cent_of[i])].max(axis=1).sum())'''),
(3, "read the paper's table",
 "From the paper's Table 3 (MS MARCO, top 10, milliseconds): plain ColBERTv2 3485.1 on 1 CPU, 921.8 on 8 CPUs, 53.4 on a GPU; PLAID 185.5, 31.5 and 11.5. Write `speedups()`: the three ratios plain ÷ PLAID, rounded to one decimal.",
'''def speedups():
    plain = (3485.1, 921.8, 53.4); fast = (185.5, 31.5, 11.5)
    return ...

print(speedups())''',
'''try:
    want = [round(a / b, 1) for a, b in zip((3485.1, 921.8, 53.4), (185.5, 31.5, 11.5))]
    if list(speedups()) == want:
        print(f"Right: {want[0]}x on one CPU, {want[1]}x on eight, {want[2]}x on a GPU at this setting. The abstract's 45x and 7x are the best cases across settings.")
    else:
        print(f"Not yet: got {speedups()}. Return [round(a / b, 1) for a, b in zip(plain, fast)].")
except (TypeError, ValueError):
    print("Not yet: run the cell above first, and return [round(a / b, 1) for a, b in zip(plain, fast)].")''',
'''def speedups():
    plain = (3485.1, 921.8, 53.4); fast = (185.5, 31.5, 11.5)
    return [round(a / b, 1) for a, b in zip(plain, fast)]'''),
]
