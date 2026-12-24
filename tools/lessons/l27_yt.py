YT = [
(1, "run the RNN on any sequence",
 "Complete `rnn_states`: the hidden number after each input, with h = tanh(w·h + u·x) and h starting at 0.",
'''def rnn_states(xs, w, u):
    h, hs = 0.0, []
    for x in xs:
        h = ...
        hs.append(h)
    return hs

print([round(v, 3) for v in rnn_states([1, 0, 0], 0.5, 1.0)])''',
'''try:
    a = rnn_states([1, 0, 0], 0.5, 1.0); b = rnn_states([1] + [0] * 9, 0.5, 1.0)
    if np.allclose(a, hs) and abs(b[-1]) < 0.005:
        print(f"Right: {[round(v, 3) for v in a]} as above. After nine empty steps the first input has faded to {b[-1]:.4f}: a plain RNN forgets fast.")
    else:
        print(f"Not yet: got {a}. h = math.tanh(w * h + u * x).")
except (TypeError, ValueError):
    print("Not yet: run the cell above first, and replace the ... with math.tanh(w * h + u * x).")''',
'''def rnn_states(xs, w, u):
    h, hs = 0.0, []
    for x in xs:
        h = math.tanh(w * h + u * x)
        hs.append(h)
    return hs'''),
(3, "how long an LSTM remembers",
 "With nothing new written (input gate 0), the cell keeps a fraction f each step. Complete `memory_left`: what is left of c after n steps.",
'''def memory_left(c, f, n):
    return ...

print(memory_left(0.8, sig(2), 10), memory_left(0.8, 0.99, 10))''',
'''try:
    a = float(memory_left(0.8, sig(2), 10)); b = float(memory_left(0.8, 0.99, 10)); c = float(memory_left(0.8, 0.99, 100))
    if abs(a - 0.8 * sig(2) ** 10) < 1e-12 and abs(b - 0.8 * 0.99 ** 10) < 1e-12:
        print(f"Right: with f = {sig(2):.3f}, {a:.3f} is left after 10 steps; a learned f of 0.99 keeps {b:.3f}, and still {c:.3f} after 100. The forget gate is the LSTM's memory dial.")
    else:
        print(f"Not yet: got {a}. Return c * f ** n.")
except (TypeError, ValueError):
    print("Not yet: run the cell above first, and replace the ... with c * f ** n.")''',
'''def memory_left(c, f, n):
    return c * f ** n'''),
]
