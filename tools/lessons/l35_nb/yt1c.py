try:
    got = {name: bits_per_weight(n, nb) for name, n, nb in TTYPES.values()}
    if abs(got["Q8_0"] - 8.5) < 1e-9 and abs(got["Q4_0"] - 4.5) < 1e-9 and got["F16"] == 16:
        print("Right: Q8_0 keeps 32 eight-bit numbers plus one 16-bit scale, 34 bytes for 32 weights = 8.5 bits each; Q4_0 is 18 bytes = 4.5 bits.")
    else:
        print(f"Not yet: got {got}. Multiply the bytes by 8, then divide by the numbers in the block.")
except (TypeError, NameError):
    print("Not yet: run the cells above first, and replace the ... with 8 * bytes_per_block / numbers_per_block.")
