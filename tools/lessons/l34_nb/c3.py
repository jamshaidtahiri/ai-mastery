# Qwen3-0.6B, from its config.json: hidden 1024, 16 query heads and 8 key-value heads of 128, MLP 3072, 28 layers
QWEN_LAYER = {"q": (2048, 1024), "k": (1024, 1024), "v": (1024, 1024), "o": (1024, 2048),
              "gate": (3072, 1024), "up": (3072, 1024), "down": (1024, 3072)}     # (out, in) of each matrix
QWEN_TOTAL = 151936 * 1024 + 28 * (sum(o * i for o, i in QWEN_LAYER.values()) + 2 * 1024 + 2 * 128) + 1024
print(f"Qwen3-0.6B weights, counted from its config: {QWEN_TOTAL:,}")
