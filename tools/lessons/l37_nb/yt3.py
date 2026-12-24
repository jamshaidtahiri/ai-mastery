def needs_check(probs, threshold=0.7):
    """True when a reading should go to a person: no characters at all, or any character below the threshold."""
    return ...

junk = np.clip(np.random.default_rng(1).normal(0.2, 0.25, (10, 32, 128)), 0, 1).astype(np.float32)
flag_junk = [needs_check(read(NOISY, j)[1]) for j in junk]
flag_real = [needs_check(read(NOISY, p)[1]) for p in PICS[:20]]
print("pure-noise pictures flagged:", sum(bool(f) for f in flag_junk), "of 10; real labels flagged:", sum(bool(f) for f in flag_real), "of 20")
