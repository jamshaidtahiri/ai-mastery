def kv_bytes(tokens, layers, kv_heads, head_dim, bits=16):
    """Key-value cache: a key and a value vector per token, per layer, per key-value head."""
    return ...                                # 2 (key and value) x layers x kv_heads x head_dim x tokens x bits / 8

print("the course model, 256 cells:", kv_bytes(256, 4, 4, 32), "bytes")
