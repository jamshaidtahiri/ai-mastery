# One generated token reads every weight once. Time a matrix-vector product, which does exactly that, for growing sizes.
rng = np.random.default_rng(0)
print(f"{'weights':>10} {'MB':>7} {'ms a token':>11} {'GB/s':>6}")
for n in (1024, 2048, 4096, 6144):
    W = rng.standard_normal((n, n), dtype=np.float32); x = rng.standard_normal(n, dtype=np.float32)
    t = []
    for r in range(9):
        s = time.perf_counter(); W @ x; t.append(time.perf_counter() - s)
    ms = float(np.median(t[2:])) * 1000
    print(f"{n * n:>10,} {W.nbytes / 1e6:>7.1f} {ms:>11.2f} {W.nbytes / ms / 1e6:>6.1f}")
print("Time grows with the bytes; GB/s stays about the same once the matrix no longer fits in the cache.")
