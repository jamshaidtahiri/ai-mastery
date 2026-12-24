YT = [
(3, "the descent loop",
 "Write gradient descent yourself: repeat `w = w - lr * slope(w)` and stop when the step becomes tiny.",
'''def descend_until(w=100.0, lr=0.05, tol=0.01, max_steps=1000):
    """Return (final w, number of steps) once a step moves w by less than tol."""
    for step in range(1, max_steps + 1):
        new_w = ...
        if abs(new_w - w) < tol:
            return new_w, step
        w = new_w
    return w, max_steps

try:
    print(descend_until())
except TypeError:
    print("Fill in the ... above, then run this cell again.")''',
'''try:
    w_end, n = descend_until()
    if abs(w_end - best) < 0.05 and n < 50:
        print(f"Right: w settles at {w_end:.2f} (the best is {best:.2f}) after {n} steps. Try lr = 0.13: the steps bounce from side to side and it takes longer.")
    else:
        print(f"Not yet: ended at w = {w_end} after {n} steps. new_w = w - lr * slope(w).")
except (TypeError, ValueError):
    print("Not yet: run the cell above first, and replace the ... with w - lr * slope(w).")''',
'''def descend_until(w=100.0, lr=0.05, tol=0.01, max_steps=1000):
    for step in range(1, max_steps + 1):
        new_w = w - lr * slope(w)
        if abs(new_w - w) < tol:
            return new_w, step
        w = new_w
    return w, max_steps'''),
(8, "the gradient for two weights",
 "For price = w × kg + b, complete the two partial slopes of the mean squared error, then compare with `grad2`.",
'''def my_grad(w, b):
    e = w * kg + b - price         # errors
    dw = ...                       # mean of 2 * e * kg
    db = ...                       # mean of 2 * e
    return dw, db

print(my_grad(100.0, 0.0))''',
'''try:
    ok = all(np.allclose(my_grad(w_, b_), grad2(np.array([w_, b_]))) for w_, b_ in [(100.0, 0.0), (140.0, 20.0), (150.0, -5.0)])
    if ok:
        print(f"Right: at (100, 0) the slopes are {tuple(round(float(v), 1) for v in my_grad(100.0, 0.0))}. Both are negative, so both weights should grow.")
    else:
        print(f"Not yet: at (100, 0) you gave {my_grad(100.0, 0.0)}, expected {tuple(grad2(np.array([100.0, 0.0])))}. dw = np.mean(2 * e * kg) and db = np.mean(2 * e).")
except (TypeError, ValueError):
    print("Not yet: run the cell above first. dw = np.mean(2 * e * kg) and db = np.mean(2 * e).")''',
'''def my_grad(w, b):
    e = w * kg + b - price
    dw = np.mean(2 * e * kg)
    db = np.mean(2 * e)
    return dw, db'''),
]
