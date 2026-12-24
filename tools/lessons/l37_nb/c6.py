t0 = time.time(); n = 10
for p in PICS[:n]: read(NOISY, p)
print(f"NumPy: {(time.time() - t0) / n * 1000:.0f} ms per label on this machine")
w = sum(v.size for v in NOISY[0].values())
print(f"weights {w:,}: {w * 4 / 1e6:.2f} MB as float32, {w * 2 / 1e6:.2f} MB as float16")
for side, patch in ((128, 8), (224, 14), (336, 14), (448, 14)):
    print(f"a {side} x {side} picture in {patch} x {patch} patches: {(side // patch) ** 2} picture tokens")
