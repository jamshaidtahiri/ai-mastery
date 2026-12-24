def positions_read(prompt, new, cache):
    """How many positions go through the model to write `new` characters after a prompt."""
    if cache: return prompt + new                          # each position once; old keys and values are kept
    return sum(prompt + k for k in range(new))             # every step reads the whole text again
for p, n in ((20, 100), (20, 40), (1000, 200)):
    a, b = positions_read(p, n, True), positions_read(p, n, False)
    print(f"prompt {p:5d}, write {n:4d}: with the cache {a:7,} positions, without {b:9,} ({b / a:.0f} times as many)")
