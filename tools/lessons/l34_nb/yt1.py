def lora_count(layer, r):
    """Numbers in rank-r adapters for one layer: each (out, in) matrix gets A (r x in) and B (out x r)."""
    return ...                                # add up r * (in + out) over the matrices in `layer`

print("one Qwen3 layer at rank 8:", lora_count(QWEN_LAYER, 8))
