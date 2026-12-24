try:
    a, b = lora_count({"w": (4, 3)}, 1), lora_count(QWEN_LAYER, 8)
    if a == 7 and b == 180_224:
        print(f"28 layers: {28 * b:,} numbers, {100 * 28 * b / QWEN_TOTAL:.2f}% of the model.")
        print("Right: one rank-1 adapter on a 4 x 3 matrix is 3 + 4 = 7 numbers; rank 8 on one Qwen3 layer is 180,224, so 5,046,272 for 28 layers, under 1% of the model.")
    else:
        print(f"Not yet: got {a} and {b}. For each (out, in) pair add r * (in + out); a 4 x 3 matrix at rank 1 gives 7.")
except (TypeError, NameError):
    print("Not yet: run the cells above first, and replace the ... with sum(r * (i + o) for o, i in layer.values()).")
