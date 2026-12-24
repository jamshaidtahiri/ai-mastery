YT = [
(1, "the assign step",
 "Write k-means' first half yourself: for each point, the number of its nearest centre.",
'''def assign(points, centres):
    points, centres = np.asarray(points, float), np.asarray(centres, float)
    labels = []
    for pnt in points:
        d2 = ((centres - pnt) ** 2).sum(axis=1)      # squared distance to every centre
        labels.append(...)                          # the number of the nearest one
    return labels

print(assign(P, [[1, 1], [5, 6]]))''',
'''try:
    got = [int(v) for v in assign(P, [[1, 1], [5, 6]])]; got2 = [int(v) for v in assign([[0, 0], [10, 0], [6, 0]], [[0, 0], [10, 0]])]
    if got == [0, 0, 1, 1, 1, 1] and got2 == [0, 1, 1]:
        print(f"Right: {got}. The point (3, 4) is nearer (5, 6) than (1, 1). Moving each centre to the mean of its points, then assigning again, is all of k-means.")
    else:
        print(f"Not yet: got {got}, expected [0, 0, 1, 1, 1, 1]. Append int(np.argmin(d2)).")
except (TypeError, ValueError):
    print("Not yet: run the cell above first, and replace the ... with int(np.argmin(d2)).")''',
'''def assign(points, centres):
    points, centres = np.asarray(points, float), np.asarray(centres, float)
    labels = []
    for pnt in points:
        d2 = ((centres - pnt) ** 2).sum(axis=1)
        labels.append(int(np.argmin(d2)))
    return labels'''),
(7, "how much one direction explains",
 "PCA's first direction carries the largest share of the spread. Compute that share from the eigenvalues of the covariance matrix.",
'''def first_share(X):
    X = np.asarray(X, float)
    vals = np.linalg.eigvalsh(np.cov(X.T))           # spread along each principal direction
    return ...                                       # the largest, as a share of the total

print(first_share(T))''',
'''try:
    s = float(first_share(T)); rng_ = np.random.default_rng(0); iso = rng_.normal(size=(4000, 2))
    want = np.linalg.eigvalsh(np.cov(np.asarray(T, float).T)); want = want.max() / want.sum()
    if abs(s - want) < 1e-9 and abs(first_share(iso) - 0.5) < 0.05:
        print(f"Right: the first direction holds {s:.1%} of the thermometers' spread, so one number per reading loses little. Round noise with no direction gives about 50%: nothing to compress.")
    else:
        print(f"Not yet: got {s}, expected {want:.4f}. Return vals.max() / vals.sum().")
except (TypeError, ValueError):
    print("Not yet: run the cell above first, and replace the ... with vals.max() / vals.sum().")''',
'''def first_share(X):
    X = np.asarray(X, float)
    vals = np.linalg.eigvalsh(np.cov(X.T))
    return vals.max() / vals.sum()'''),
]
