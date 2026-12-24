try:
    e = np.random.default_rng(3).normal(size=64)
    a = noisy_at(Xte[0], 250, e); b = np.sqrt(abar[249]) * Xte[0] + np.sqrt(1 - abar[249]) * e
    if np.allclose(a, b):
        print(f"Right: at t = 250 the digit keeps sqrt(abar) = {np.sqrt(abar[249]):.3f} of itself and gets {np.sqrt(1 - abar[249]):.3f} of noise. The two weights squared always add to 1, so the total size stays the same.")
    elif np.allclose(a, abar[249] * Xte[0] + (1 - abar[249]) * e):
        print("Not yet: use the square roots, np.sqrt(ab) and np.sqrt(1 - ab). Without them the picture shrinks as it is noised.")
    else:
        print("Not yet: return np.sqrt(ab) * x0 + np.sqrt(1 - ab) * eps.")
except (TypeError, NameError, ValueError):
    print("Not yet: run the cell above first, and replace the ... with np.sqrt(ab) * x0 + np.sqrt(1 - ab) * eps.")
