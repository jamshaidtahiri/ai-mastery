import time
QWEN_LORA8 = 28 * sum(8 * (i + o) for o, i in QWEN_LAYER.values())
def train_bytes(trainable): return 3 * trainable * 4      # a gradient and Adam's two running averages, 4 bytes each
rows = [("full fine-tune, this model", 800_000), ("LoRA rank 4, this model", 39_040),
        ("full fine-tune, Qwen3-0.6B", QWEN_TOTAL), ("LoRA rank 8, Qwen3-0.6B", QWEN_LORA8)]
for name, n in rows:
    print(f"{name:28s} {n:>12,} trained numbers  {train_bytes(n) / 1e6:9.1f} MB for gradients and Adam")
t = time.perf_counter(); apply_adapter(1.0); apply_adapter(0.0)
print(f"merging and unmerging the adapter here took {1000 * (time.perf_counter() - t):.1f} ms")
