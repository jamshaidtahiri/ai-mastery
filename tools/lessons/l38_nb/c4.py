from sklearn.neural_network import MLPClassifier
judge = MLPClassifier(hidden_layer_sizes=(64,), max_iter=600, random_state=0).fit(Xtr, ytr)   # a reader trained on real digits
print(f"the judge reads {judge.score(Xte, yte):.1%} of real test digits right")
c = np.repeat(np.arange(10), 10); t0 = time.time(); xs, _ = sample(c, np.random.default_rng(5))
print(f"100 generated digits in {time.time() - t0:.0f} s; the judge reads {np.mean(judge.predict(xs) == c):.0%} of them as the digit asked for")
show(xs[::10], [str(k) for k in range(10)])
