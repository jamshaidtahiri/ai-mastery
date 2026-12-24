try:
    rng = np.random.default_rng(4); e = rng.normal(size=(1, 64)); xt = np.sqrt(abar[300]) * Xte[:1] + np.sqrt(1 - abar[300]) * e
    if np.allclose(guess_clean(xt, 300, e), Xte[:1]):
        x6 = np.sqrt(abar[600]) * Xte[:1] + np.sqrt(1 - abar[600]) * e; g = np.clip(guess_clean(x6, 600, eps_model(x6, 600, yte[:1])), -1, 1)
        print(f"Right: with the true noise you get the digit back exactly. With the model's guess at step 600, the guessed digit is {np.abs(g - Xte[:1]).mean():.2f} away per pixel on average, from a picture that is mostly noise.")
        show(np.vstack([Xte[:1], x6, g]), ["the digit", "step 600", "model's guess"])
    else:
        print("Not yet: solve x_t = sqrt(ab) x0 + sqrt(1 - ab) eps for x0: (x_t - np.sqrt(1 - abar[t]) * eps_hat) / np.sqrt(abar[t]).")
except (TypeError, NameError, ValueError):
    print("Not yet: run the cell above first, and replace the ... with (x_t - np.sqrt(1 - abar[t]) * eps_hat) / np.sqrt(abar[t]).")
