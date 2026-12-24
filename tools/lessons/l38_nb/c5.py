w = sum(v.size for v in W.values()); per_call = sum(W[f"w{i}"].size for i in range(4))
t0 = time.time(); sample(np.array([3]), np.random.default_rng(0)); dt = time.time() - t0
print(f"weights {w:,} ({w * 4 / 1e6:.2f} MB as float32)")
print(f"one digit = 1,000 calls of the network, about {per_call * 1000 / 1e6:.0f} million multiply-adds; {dt:.2f} s here")
print("the cost is steps x network: halving either halves the time")
