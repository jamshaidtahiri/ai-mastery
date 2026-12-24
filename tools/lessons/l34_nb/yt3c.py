try:
    t = quant4(np.array([[0.7, -0.35, 0.1, 0.0]]), group=4); print(t)
    w = np.random.default_rng(5).normal(size=(6, 40)); e = np.abs(quant4(w) - w).max(-1) / np.abs(w).max(-1)
    if np.allclose(t, [[0.7, -0.4, 0.1, 0.0]]) and (e <= 1 / 14 + 1e-9).all():
        print("Right: the scale is 0.7 / 7 = 0.1, so -0.35 becomes -3.5, rounds to -4 and comes back as -0.4. No number moves more than half a step.")
    else:
        print(f"Not yet: got {t}. Use np.clip(np.round(g / scale), -8, 7).")
except (TypeError, NameError, ValueError):
    print("Not yet: run the cell above first, and replace the ... with np.clip(np.round(g / scale), -8, 7).")
