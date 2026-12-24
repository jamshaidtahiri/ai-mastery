try:
    a, b, c = kv_bytes(256, 4, 4, 32), kv_bytes(256, 4, 4, 32, bits=8.5), kv_bytes(32768, 28, 8, 128)
    if a == 524288 and abs(b - 278528) < 1 and c == 3758096384:
        print(f"Right: {a / 2**20:.2f} MiB in 16-bit and {b / 2**20:.2f} MiB in Q8_0, as llama.cpp reported for the course model; Qwen3-0.6B at 32,768 tokens needs {c / 2**30:.1f} GiB.")
    else:
        print(f"Not yet: got {a}, {b}, {c}. Use 2 * layers * kv_heads * head_dim * tokens * bits / 8.")
except (TypeError, NameError):
    print("Not yet: run the cell above first, and replace the ... with 2 * layers * kv_heads * head_dim * tokens * bits / 8.")
