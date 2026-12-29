YT = [
(3, "bits a weight, scales included",
 "Write `bits_per_weight(bits, group, scale_bits=16, zero=True)`: the bits stored for each weight when every `group` weights share one `scale_bits` scale and, if `zero` is True, one `scale_bits` zero point. Then use it to compare groups of 32 and 128 at 3 bits.",
'''def bits_per_weight(bits, group, scale_bits=16, zero=True):
    ...

print(bits_per_weight(3, 32), bits_per_weight(3, 128))''',
'''try:
    got = [bits_per_weight(4, 32), bits_per_weight(3, 128), bits_per_weight(8, 32, zero=False), bits_per_weight(2, 64, scale_bits=8)]
    want = [5.0, 3.25, 8.5, 2.25]
    if all(abs(g - w) < 1e-9 for g, w in zip(got, want)):
        print("Right: 4 bits in groups of 32 cost 5.0, 3 bits in groups of 128 cost 3.25, and Q8_0's layout (one 16-bit scale for 32 weights) costs 8.5, as Lesson 35 said. A 600-million-weight model at 5 bits a weight is about 375 MB.")
    else:
        print(f"Not yet: got {got}, want {want}. Each group stores group * bits for the weights plus scale_bits (and scale_bits again with a zero point); divide by group.")
except TypeError:
    print("Not yet: return a number.")''',
'''def bits_per_weight(bits, group, scale_bits=16, zero=True):
    return bits + scale_bits * (2 if zero else 1) / group'''),
(5, "the error GPTQ is fighting",
 "Write `output_error(w, wq, X)`: the mean squared difference between the layer's outputs with the original weights and with the quantised ones, `X @ w.T` against `X @ wq.T`. Then measure one layer at 3 bits with round to nearest and with GPTQ.",
'''def output_error(w, wq, X):
    ...

store = {}
for ids in CAL: forward(ids, W0, grab=(2, store))
X = np.concatenate(store["up"]); w = W0["blocks.2.up.weight"]
print("rounding:", output_error(w, rtn(w, 3), X), " GPTQ:", output_error(w, gptq(w, X, 3), X))''',
'''try:
    rng = np.random.default_rng(0); A = rng.normal(size=(5, 4)); B = A + 0.1; Xt = rng.normal(size=(7, 4))
    e1 = output_error(A, A, Xt); e2 = output_error(A, B, Xt); want = float(np.mean((Xt @ A.T - Xt @ B.T) ** 2))
    store = {}
    for ids in CAL[:4]: forward(ids, W0, grab=(2, store))
    X = np.concatenate(store["up"]); w = W0["blocks.2.up.weight"]
    r, g = output_error(w, rtn(w, 3), X), output_error(w, gptq(w, X, 3), X)
    if abs(e1) < 1e-12 and abs(e2 - want) < 1e-9 and g < r:
        print(f"Right: on block 2's up layer GPTQ's output error is {g:.5f} against {r:.5f} for rounding, {r / g:.1f} times smaller, although every single weight is still rounded to the same levels. GPTQ minimises exactly this number.")
    else:
        print(f"Not yet: return float(np.mean((X @ w.T - X @ wq.T) ** 2)).")
except (TypeError, ValueError):
    print("Not yet: return a number.")''',
'''def output_error(w, wq, X):
    return float(np.mean((X @ w.T - X @ wq.T) ** 2))'''),
(7, "how big is the key-value cache?",
 "Write `kv_mib(layers, kv_heads, head_dim, tokens, bytes_per_number)`: the size in MiB of the keys and values for `tokens` tokens (a key and a value for each layer, head and head dimension). Then work out Qwen3-0.6B (28 layers, 8 key-value heads, head dimension 128) at 4,096 tokens, at 16 bits (2 bytes) and in q8_0 (34 bytes for 32 numbers).",
'''def kv_mib(layers, kv_heads, head_dim, tokens, bytes_per_number):
    ...

print(kv_mib(28, 8, 128, 4096, 2), kv_mib(28, 8, 128, 4096, 34 / 32))''',
'''try:
    a = kv_mib(28, 8, 128, 4096, 2); b = kv_mib(28, 8, 128, 4096, 34 / 32); c = kv_mib(4, 4, 32, 128, 2)
    if abs(a - 448) < 1e-6 and abs(b - 238) < 1e-6 and abs(c - 0.25) < 1e-9:
        print("Right: 448 MiB at 16 bits and 238 MiB at 8 bits for 4,096 tokens, as on the page, and 0.25 MiB for our little model's full 128 tokens. The cache grows with every token; the weights do not.")
    else:
        print(f"Not yet: got {a}, {b}, {c}. Size = 2 (key and value) x layers x kv_heads x head_dim x tokens x bytes_per_number, then divide by 1024 * 1024.")
except TypeError:
    print("Not yet: return a number.")''',
'''def kv_mib(layers, kv_heads, head_dim, tokens, bytes_per_number):
    return 2 * layers * kv_heads * head_dim * tokens * bytes_per_number / (1024 * 1024)'''),
]
