YT = [
(5, "the best line as a function",
 "Package the five sums of section 2 into a function that returns the best w and b for any data.",
'''def fit_line(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    dx, dy = x - x.mean(), y - y.mean()
    w = ...                          # sum of dx*dy over sum of dx**2
    b = ...                          # the line passes through the two averages
    return w, b

print(fit_line(x, y))''',
'''try:
    w_, b_ = fit_line(x, y); w2, b2 = fit_line([0, 1, 2, 3], [1, 3, 5, 7])
    if abs(w_ - 38) < 1e-9 and abs(b_ - 72) < 1e-9 and abs(w2 - 2) < 1e-9 and abs(b2 - 1) < 1e-9:
        print("Right: w = 38 rupees per km and b = 72 rupees, the same as section 2; and points exactly on y = 2x + 1 give back 2 and 1.")
    else:
        print(f"Not yet: got ({w_}, {b_}), expected (38, 72). w = (dx * dy).sum() / (dx ** 2).sum(); b = y.mean() - w * x.mean().")
except (TypeError, ValueError):
    print("Not yet: run the cell above first. w = (dx * dy).sum() / (dx ** 2).sum() and b = y.mean() - w * x.mean().")''',
'''def fit_line(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    dx, dy = x - x.mean(), y - y.mean()
    w = (dx * dy).sum() / (dx ** 2).sum()
    b = y.mean() - w * x.mean()
    return w, b'''),
(12, "R² for any line",
 "Complete `r_squared`: one minus the line's squared error over the squared error of always guessing the average.",
'''def r_squared(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    sse = ...                        # squared misses of the line
    sst = ...                        # squared misses of always guessing the average
    return 1 - sse / sst

print(r_squared(y, predict(38, 72)))''',
'''try:
    a = r_squared(y, predict(38, 72)); b = r_squared(y, np.full(5, y.mean())); c = r_squared(y, y)
    if abs(a - (1 - sse / sst)) < 1e-9 and abs(b) < 1e-9 and abs(c - 1) < 1e-9:
        print(f"Right: the best line explains {a:.1%} of the spread; guessing the average scores 0 and a perfect fit 1. A line worse than the average would score below 0.")
    else:
        print(f"Not yet: got {a}, expected {1 - sse / sst:.4f}. sse = ((y_true - y_pred) ** 2).sum(); sst = ((y_true - y_true.mean()) ** 2).sum().")
except (TypeError, ValueError, ZeroDivisionError):
    print("Not yet: run the cell above first. sse = ((y_true - y_pred) ** 2).sum() and sst = ((y_true - y_true.mean()) ** 2).sum().")''',
'''def r_squared(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    sse = ((y_true - y_pred) ** 2).sum()
    sst = ((y_true - y_true.mean()) ** 2).sum()
    return 1 - sse / sst'''),
]
