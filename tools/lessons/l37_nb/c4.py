rng = np.random.default_rng(0)
def noisy(pic, s): return np.clip(pic + rng.normal(0, s, pic.shape), 0, 1).astype(np.float32)
for name, R in (("clean-trained", CLEAN), ("noise-trained", NOISY)):
    right = [read(R, noisy(p, 0.2))[0] == t for p, t in zip(PICS[:20], TEXTS[:20])]
    print(f"{name}: {sum(right)} of 20 noisy pictures read exactly")
junk = np.clip(rng.normal(0.2, 0.25, (4, 32, 128)), 0, 1).astype(np.float32)   # pictures with no text at all
for name, R in (("clean-trained", CLEAN), ("noise-trained", NOISY)):
    print(name, "on pure noise writes:", [read(R, j)[0] for j in junk])
