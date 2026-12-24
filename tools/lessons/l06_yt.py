YT = [
(5, "entropy in your own words",
 "Write entropy yourself: the average surprise, each outcome's surprise weighted by its chance. Skip outcomes with chance 0.",
'''def my_entropy(p):
    total = 0.0
    for pi in p:
        if pi > 0:
            total += ...             # chance x surprise in bits
    return total

try:
    print(my_entropy([0.5, 0.5]), my_entropy([0.9, 0.1]))
except TypeError:
    print("Fill in the ... above, then run this cell again.")''',
'''try:
    cases = [[0.5, 0.5], [0.9, 0.1], [1, 0], [0.25] * 4, [0.7, 0.2, 0.1]]
    got = [float(my_entropy(c)) for c in cases]; want = [entropy(c) for c in cases]
    if np.allclose(got, want):
        print(f"Right: a fair coin is 1 bit, a 90/10 coin {got[1]:.3f}, a sure thing 0, four equal outcomes 2 bits.")
    else:
        print(f"Not yet: got {np.round(got, 3)}, expected {np.round(want, 3)}. Add pi * surprise(pi), or pi * -np.log2(pi).")
except (TypeError, ValueError):
    print("Not yet: run the cell above first, and replace the ... with pi * -np.log2(pi).")''',
'''def my_entropy(p):
    total = 0.0
    for pi in p:
        if pi > 0:
            total += pi * -np.log2(pi)
    return total'''),
(11, "the loss of a whole batch",
 "A classifier sees many examples at once. Complete `batch_loss`: the mean, over examples, of −ln(probability given to the right class).",
'''def batch_loss(probs, labels):
    """probs: one row of class probabilities per example; labels: the right class of each."""
    probs = np.asarray(probs, float)
    right = ...                      # the probability each row gives its right class
    return float(np.mean(-np.log(right)))

P3 = np.array([[0.7, 0.2, 0.1], [0.1, 0.8, 0.1], [0.3, 0.3, 0.4]])
print(batch_loss(P3, [0, 1, 2]))''',
'''try:
    P3 = np.array([[0.7, 0.2, 0.1], [0.1, 0.8, 0.1], [0.3, 0.3, 0.4]])
    a = batch_loss(P3, [0, 1, 2]); b = batch_loss(P3, [2, 2, 0])
    wa = np.mean(-np.log([0.7, 0.8, 0.4])); wb = np.mean(-np.log([0.1, 0.1, 0.3]))
    if abs(a - wa) < 1e-9 and abs(b - wb) < 1e-9:
        print(f"Right: {a:.3f} nats when the model favours the right classes, {b:.3f} when it does not. Training lowers exactly this number; its exponential, {np.exp(a):.2f}, is the perplexity.")
    else:
        print(f"Not yet: got {a}, expected {wa:.3f}. right = probs[np.arange(len(labels)), labels].")
except (TypeError, ValueError, IndexError):
    print("Not yet: run the cell above first, and replace the ... with probs[np.arange(len(labels)), labels].")''',
'''def batch_loss(probs, labels):
    probs = np.asarray(probs, float)
    right = probs[np.arange(len(labels)), labels]
    return float(np.mean(-np.log(right)))'''),
]
