try:
    rng = np.random.default_rng(3); W0, A, B = rng.normal(size=(5, 4)), rng.normal(size=(2, 4)), rng.normal(size=(5, 2))
    ok_full = np.allclose(merge(W0, A, B, 2.0), W0 + 2 * B @ A)
    ok_off = np.allclose(merge(W0, A, B, 2.0, strength=0.0), W0)
    if ok_full and ok_off:
        print("Right: the merged weight is W0 + scale * B A, and strength 0 gives W0 back exactly. That is why an adapter can be switched off without a copy of the model.")
    else:
        print("Not yet: check the order B @ A (B is out x r, A is r x in) and that strength multiplies the change only, not W0.")
except (TypeError, NameError):
    print("Not yet: run the cell above first, and replace the ... with W0 + strength * scale * (B @ A).")
