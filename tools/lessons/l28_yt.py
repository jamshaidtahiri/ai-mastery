YT = [
(1, "one query, written out",
 "Complete `attend`: scaled scores of the query against every key, softmax, then the weighted sum of the values.",
'''def attend(q, K, V):
    w = softmax(K @ q / np.sqrt(len(q)))
    return ...                       # the weighted average of the rows of V

print(attend(q, K, V).round(2))''',
'''try:
    a = np.asarray(attend(q, K, V), float); b = np.asarray(attend(np.array([0.0, 0.0]), K, V), float)
    if np.allclose(a, ws @ V) and np.allclose(b, V.mean(0)):
        print(f"Right: {a.round(2)}. A query of zeros scores every key the same, so it gets the plain average of the values, {b.round(2)}.")
    else:
        print(f"Not yet: got {a}. Return w @ V.")
except (TypeError, ValueError):
    print("Not yet: run the cell above first, and replace the ... with w @ V.")''',
'''def attend(q, K, V):
    w = softmax(K @ q / np.sqrt(len(q)))
    return w @ V'''),
(5, "the causal mask",
 "Complete `causal_mask`: an n × n table that is 0 where step i may look at step j (j ≤ i) and −inf where it may not.",
'''def causal_mask(n):
    m = np.zeros((n, n))
    m[...] = -np.inf                 # the places above the diagonal
    return m

print(causal_mask(3))''',
'''try:
    m = causal_mask(4); ok = np.array_equal(np.isinf(m), np.triu(np.ones((4, 4), bool), 1))
    if ok and np.allclose(softmax(np.zeros((4, 4)) + m)[0], [1, 0, 0, 0]):
        print("Right: step 1 can only see itself, step 4 sees all four. Added to the scores before softmax, this is how a language model is stopped from reading the next word.")
    else:
        print("Not yet: m[np.triu_indices(n, 1)] = -np.inf puts -inf above the diagonal only.")
except (TypeError, ValueError, IndexError):
    print("Not yet: run the cell above first, and replace m[...] with m[np.triu_indices(n, 1)].")''',
'''def causal_mask(n):
    m = np.zeros((n, n))
    m[np.triu_indices(n, 1)] = -np.inf
    return m'''),
]
