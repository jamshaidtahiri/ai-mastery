def budget(weights_m, bits, ctx, kv_kib_token_16bit, kv_bits=16, runtime_mib=60):
    """Memory in MiB for weights, key-value cache and runtime, and the bytes read for each generated token."""
    w = weights_m * 1e6 * bits / 8 / 2**20
    kv = ctx * kv_kib_token_16bit * kv_bits / 16 / 1024
    return dict(weights=round(w), kv=round(kv), runtime=runtime_mib, total=round(w + kv + runtime_mib), read_mb_token=round(weights_m * bits / 8, 1))
def tokens_ceiling(bandwidth_gbps, read_mb_token): return bandwidth_gbps * 1000 / read_mb_token
# Qwen3-0.6B: 596 million weights, 112 KiB of keys and values a token at 16 bits (Lessons 34 and 35)
for bits in (16, 8.5, 4.5):
    b = budget(596, bits, 4096, 112, kv_bits=8.5)
    print(f"{bits:>4} bits a weight: {b}  ceiling on a 102 GB/s board: {tokens_ceiling(102, b['read_mb_token']):.0f} tokens/s")
