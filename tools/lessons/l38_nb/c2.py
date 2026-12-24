rng = np.random.default_rng(0); x0 = Xte[0]; eps = rng.normal(size=64)
steps = [1, 50, 100, 250, 500, 750, 1000]
show([np.sqrt(abar[t - 1]) * x0 + np.sqrt(1 - abar[t - 1]) * eps for t in steps], [f"t = {t}" for t in steps])
for t in steps: print(f"t = {t:4d}: keep {np.sqrt(abar[t - 1]):.3f} of the digit, add {np.sqrt(1 - abar[t - 1]):.3f} of noise")
