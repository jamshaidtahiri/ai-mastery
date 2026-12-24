def kv_bytes(tokens, layers, kv_heads, head_dim, bits=16):
    return 2 * layers * kv_heads * head_dim * tokens * bits / 8
