YT = [
(5, "matrix times vector by hand",
 "Write the multiply yourself: one dot product for each row of `M`, with plain loops and no `@`.",
'''def matvec(M, v):
    """M times v: a list with one dot product per row of M."""
    out = []
    for row in M:
        out.append(...)              # the dot product of this row with v
    return out

print(matvec(P, x))''',
'''try:
    got = [float(t) for t in matvec(P, x)]; got2 = [float(t) for t in matvec(np.array([[1, 0], [0, 2], [3, 4]]), np.array([5, 6]))]
    if np.allclose(got, P @ x) and np.allclose(got2, [5, 12, 39]):
        print(f"Right: {got}, the two shop bills. A matrix times a vector is nothing more than this loop; NumPy's @ runs the same arithmetic in fast compiled code.")
    else:
        print(f"Not yet: got {got}, expected {list(P @ x)}. Append sum(row[j] * v[j] for j in range(len(v))).")
except (TypeError, ValueError):
    print("Not yet: run the cell above first, and replace the ... with sum(row[j] * v[j] for j in range(len(v))).")''',
'''def matvec(M, v):
    out = []
    for row in M:
        out.append(sum(row[j] * v[j] for j in range(len(v))))
    return out'''),
(16, "the shape rule",
 "Before multiplying, check that the shapes fit. Complete `product_shape`: the shape of A @ B for two 2-D shapes, or `None` when they do not fit.",
'''def product_shape(a_shape, b_shape):
    """(rows, cols) of A @ B, or None if the inner sizes differ."""
    ...

print(product_shape((2, 3), (3, 2)), product_shape((2, 3), (2, 3)))''',
'''try:
    tests = {((2, 3), (3, 2)): (2, 2), ((2, 3), (2, 3)): None, ((1, 3), (3, 1)): (1, 1), ((3, 1), (1, 3)): (3, 3), ((6, 3), (3, 1)): (6, 1)}
    got = {k: product_shape(*k) for k in tests}
    if all((v is None and got[k] is None) or (v is not None and got[k] is not None and tuple(got[k]) == v) for k, v in tests.items()):
        print("Right: the inner sizes must match and the outer ones survive. (1, 3) @ (3, 1) is one number, (3, 1) @ (1, 3) a whole 3 x 3 table: order matters.")
    else:
        print(f"Not yet: got {got}. If a_shape[1] == b_shape[0], return (a_shape[0], b_shape[1]); otherwise return None.")
except (TypeError, ValueError, IndexError):
    print("Not yet: run the cell above first. If a_shape[1] == b_shape[0], return (a_shape[0], b_shape[1]); otherwise return None.")''',
'''def product_shape(a_shape, b_shape):
    if a_shape[1] != b_shape[0]:
        return None
    return (a_shape[0], b_shape[1])'''),
]
