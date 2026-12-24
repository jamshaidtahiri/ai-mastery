def bits_per_weight(numbers_per_block, bytes_per_block):
    """Average bits stored for each weight in a block format."""
    return ...                                # bytes per block, in bits, shared by the numbers in the block

for t, (name, n, nb) in TTYPES.items():
    print(name, bits_per_weight(n, nb))
