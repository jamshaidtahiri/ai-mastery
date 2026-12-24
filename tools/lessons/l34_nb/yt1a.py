def lora_count(layer, r):
    return sum(r * (i + o) for o, i in layer.values())
