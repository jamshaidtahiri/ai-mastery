YT = [
(3, "the information gain of any cut",
 "Package the calculation of section 2: the gain of asking \"is the feature at most this value?\". `H` is the entropy function above.",
'''def gain(feature, labels, cut):
    left, right = labels[feature <= cut], labels[feature > cut]
    after = ...                      # entropy of each side, weighted by its share of the flights
    return H(labels) - after

print(round(gain(wt, yt, 21.5), 3))''',
'''try:
    g = gain(wt, yt, 21.5); g_all = gain(wt, yt, wt.max())
    want = H(yt) - (len(yt[wt <= 21.5]) * H(yt[wt <= 21.5]) + len(yt[wt > 21.5]) * H(yt[wt > 21.5])) / len(yt)
    if abs(g - want) < 1e-9 and abs(g_all) < 1e-9:
        print(f"Right: {g:.3f} bits for the wind cut at 21.5, as in section 2. A cut above every value sends all flights left and gains nothing.")
    else:
        print(f"Not yet: got {g}, expected {want:.3f}. after = (len(left) * H(left) + len(right) * H(right)) / len(labels).")
except (TypeError, ValueError, ZeroDivisionError):
    print("Not yet: run the cell above first. after = (len(left) * H(left) + len(right) * H(right)) / len(labels).")''',
'''def gain(feature, labels, cut):
    left, right = labels[feature <= cut], labels[feature > cut]
    after = (len(left) * H(left) + len(right) * H(right)) / len(labels)
    return H(labels) - after'''),
(9, "boosting is fitting the leftovers",
 "Each boosting round fits a small model to what is still wrong. Complete `residuals`, the target of the next round.",
'''def residuals(y_true, pred_so_far):
    """What the next small model should learn: the part of y the ensemble still misses."""
    return ...

print(residuals(np.array([110.0, 140, 200]), np.array([100.0, 150, 190])))''',
'''try:
    r = np.asarray(residuals(np.array([110.0, 140, 200]), np.array([100.0, 150, 190])), float)
    if np.allclose(r, [10, -10, 10]):
        print("Right: +10, -10, +10. The next tree is trained on these, and its prediction is added (times a small learning rate) to the ensemble.")
    elif np.allclose(r, [-10, 10, -10]):
        print("Not yet: the sign is flipped. It is truth minus prediction, so adding it moves the prediction towards the truth.")
    else:
        print(f"Not yet: got {r}. Return y_true - pred_so_far.")
except (TypeError, ValueError):
    print("Not yet: run the cell above first, and replace the ... with y_true - pred_so_far.")''',
'''def residuals(y_true, pred_so_far):
    return y_true - pred_so_far'''),
]
