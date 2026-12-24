cnn_params = (1 * 8 * 9 + 8) + (8 * 16 * 9 + 16) + (64 * 10 + 10)
vit_params = sum(np.size(v) for k, v in M.items() if k not in ("cfg", "L", "test", "n_wrong")) + sum(np.size(v) for L in M["L"] for v in L.values())
print(f"CNN {cnn_params:,} weights | ViT {vit_params:,} weights")
t0 = time.perf_counter(); [vit(x) for x in Xte[:50]]
print(f"NumPy ViT: {1000 * (time.perf_counter() - t0) / 50:.1f} ms a digit on this machine")
