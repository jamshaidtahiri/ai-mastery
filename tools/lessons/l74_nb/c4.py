# AWQ on one layer: scale each input channel by (mean |input|)^alpha before rounding, divide the input by the same amount
store = {}
for ids in CAL: forward(ids, W0, grab=(1, store))
X = np.concatenate(store["q"]); w = W0["blocks.1.q.weight"]; Y = X @ w.T; a = np.abs(X).mean(0)
print(f"largest input channel / typical one: {a.max() / np.median(a):.1f}")
for al in (0.0, 0.25, 0.5, 0.75, 1.0):
    s = np.maximum(a, 1e-5) ** al; s = s / np.sqrt(s.max() * s.min())
    Wq = rtn(w * s, 3) / s
    print(f"alpha {al:4.2f}: output error {np.mean((X @ Wq.T - Y) ** 2):.6f}")
print("alpha 0 is plain rounding. With few large channels there is little for AWQ to protect.")
