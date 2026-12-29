YT = [
(3, "time for one token",
 "Write `ms_per_token(weights_mb, gb_per_s)`: the milliseconds it takes to read `weights_mb` megabytes at `gb_per_s` gigabytes a second, which is the least time one generated token can take. Use 1 GB = 1,000 MB.",
'''def ms_per_token(weights_mb, gb_per_s):
    ...

print(ms_per_token(335, 102), ms_per_token(617, 24))''',
'''try:
    a, b = ms_per_token(335, 102), ms_per_token(617, 24); c = ms_per_token(1000, 1)
    if abs(a - 3.284) < 0.01 and abs(b - 25.708) < 0.01 and abs(c - 1000) < 1e-9:
        print(f"Right: {a:.2f} ms for Qwen3-0.6B at 4.5 bits on a 102 GB/s board, and {b:.1f} ms for our 617 MB file at the 24 GB/s llama.cpp reached here, which is {1000 / b:.0f} tokens a second, close to the {38.9} we measured.")
    else:
        print(f"Not yet: got {a}, {b}. Time = bytes / speed: weights_mb / (gb_per_s * 1000) seconds, times 1000 for milliseconds.")
except TypeError:
    print("Not yet: return a number.")''',
'''def ms_per_token(weights_mb, gb_per_s):
    return weights_mb / (gb_per_s * 1000) * 1000'''),
(5, "the biggest model that fits",
 "Write `max_weights_m(mem_gb, bits, ctx, kv_kib_token, program_mib=60, keep=0.8)`: the most weights, in millions, that fit when the model may use only `keep` of the board's memory (the rest is for the system and other work), after the cache for `ctx` tokens (at `kv_kib_token` KiB a token) and the program. Use 1 GB = 1024 MiB here.",
'''def max_weights_m(mem_gb, bits, ctx, kv_kib_token, program_mib=60, keep=0.8):
    ...

print(max_weights_m(8, 4.5, 4096, 59.5))''',
'''try:
    a = max_weights_m(8, 4.5, 4096, 59.5); b = max_weights_m(8, 16, 4096, 59.5); c = max_weights_m(1, 4.5, 512, 112)
    want_a = (8 * 1024 * 0.8 - 4096 * 59.5 / 1024 - 60) * 2**20 * 8 / 4.5 / 1e6
    if abs(a - want_a) < 1 and b < a and abs(c - (1024 * 0.8 - 56 - 60) * 2**20 * 8 / 4.5 / 1e6) < 1:
        print(f"Right: on an 8 GB board, with 4,096 tokens of 8-bit cache, about {a / 1000:.1f} billion weights fit at 4.5 bits and {b / 1000:.1f} billion at 16. Fitting is only half the question: at 4.5 bits that model reads {a * 4.5 / 8 / 1000:.1f} GB a token, so a 102 GB/s board writes at most {102 / (a * 4.5 / 8 / 1000):.0f} tokens a second.")
    else:
        print(f"Not yet: got {a}. MiB left = mem_gb * 1024 * keep - ctx * kv_kib_token / 1024 - program_mib; weights = MiB left * 2**20 * 8 / bits / 1e6.")
except TypeError:
    print("Not yet: return a number.")''',
'''def max_weights_m(mem_gb, bits, ctx, kv_kib_token, program_mib=60, keep=0.8):
    left_mib = mem_gb * 1024 * keep - ctx * kv_kib_token / 1024 - program_mib
    return left_mib * 2**20 * 8 / bits / 1e6'''),
(7, "choose the bits for a speed you need",
 "Write `choose_bits(target_tps, gb_per_s, weights_m, options=(16, 8.5, 4.5), share=0.43)`: the largest number of bits in `options` whose expected writing speed, `share` of the ceiling `gb_per_s * 1000 / (weights_m * bits / 8)`, reaches `target_tps`, or None if none does. More bits keep more quality, so take the most you can afford.",
'''def choose_bits(target_tps, gb_per_s, weights_m, options=(16, 8.5, 4.5), share=0.43):
    ...

print(choose_bits(20, 102, 596), choose_bits(200, 102, 596))''',
'''try:
    got = [choose_bits(20, 102, 596), choose_bits(60, 102, 596), choose_bits(200, 102, 596), choose_bits(10, 54, 1700)]
    want = [16, 8.5, None, 8.5]
    if got == want:
        print("Right: for 20 tokens a second on the Orin, Qwen3-0.6B can stay at 16 bits; for 60 it needs 8.5; 200 is out of reach at any of these. Quality first, then the fewest bits that still meet the speed you need.")
    else:
        print(f"Not yet: got {got}, want {want}. Loop over sorted(options, reverse=True) and return the first bits where share * gb_per_s * 1000 / (weights_m * bits / 8) >= target_tps.")
except TypeError:
    print("Not yet: return a number or None.")''',
'''def choose_bits(target_tps, gb_per_s, weights_m, options=(16, 8.5, 4.5), share=0.43):
    for bits in sorted(options, reverse=True):
        if share * gb_per_s * 1000 / (weights_m * bits / 8) >= target_tps:
            return bits
    return None'''),
]
