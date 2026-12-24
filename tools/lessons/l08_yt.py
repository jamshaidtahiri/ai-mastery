YT = [
(3, "one training step",
 "Write one step of gradient descent for logistic regression on a single motor: the gradient is (p − y) × x for w and (p − y) for b.",
'''def step(w, b, xi, yi, lr=0.1):
    p = sigmoid(w * xi + b)
    new_w = ...
    new_b = ...
    return new_w, new_b

print(step(1.0, -3.0, 4.0, 0))''',
'''try:
    w1, b1 = step(1.0, -3.0, 4.0, 0)
    pp = sigmoid(1.0); ew, eb = 1.0 - 0.1 * pp * 4.0, -3.0 - 0.1 * pp
    if abs(w1 - ew) < 1e-9 and abs(b1 - eb) < 1e-9:
        print(f"Right: the motor was fine but the model said {pp:.2f} faulty, so both weights move down, to ({w1:.3f}, {b1:.3f}). Ten motors, many steps: that is section 3.")
    else:
        print(f"Not yet: got ({w1}, {b1}), expected ({ew:.3f}, {eb:.3f}). new_w = w - lr * (p - yi) * xi; new_b = b - lr * (p - yi).")
except (TypeError, ValueError):
    print("Not yet: run the cell above first. new_w = w - lr * (p - yi) * xi and new_b = b - lr * (p - yi).")''',
'''def step(w, b, xi, yi, lr=0.1):
    p = sigmoid(w * xi + b)
    new_w = w - lr * (p - yi) * xi
    new_b = b - lr * (p - yi)
    return new_w, new_b'''),
(11, "a softmax that does not overflow",
 "np.exp(1000) is infinite, so the plain softmax breaks on large scores. Subtracting the largest score first changes nothing in the answer and keeps the numbers small. Complete `safe_softmax`.",
'''def safe_softmax(s):
    s = np.asarray(s, float)
    e = ...                          # exp of each score minus the largest score
    return e / e.sum()

print(safe_softmax([2.0, 1.0, 0.1]), safe_softmax([1000.0, 999.0]))''',
'''try:
    a = safe_softmax([2.0, 1.0, 0.1]); b = safe_softmax([1000.0, 999.0])
    if np.allclose(a, probs) and np.allclose(b, [sigmoid(1.0), 1 - sigmoid(1.0)]) and np.isfinite(b).all():
        print(f"Right: the same {a.round(3)} as before, and scores of 1000 and 999 give {b.round(3)} instead of nan. Every real softmax is written this way.")
    else:
        print(f"Not yet: got {a} and {b}. e = np.exp(s - s.max()).")
except (TypeError, ValueError):
    print("Not yet: run the cell above first, and replace the ... with np.exp(s - s.max()).")''',
'''def safe_softmax(s):
    s = np.asarray(s, float)
    e = np.exp(s - s.max())
    return e / e.sum()'''),
]
