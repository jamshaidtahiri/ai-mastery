try:
    t = [tokens(8, 2), tokens(8, 4), tokens(224, 16), tokens(224, 8)]
    if t == [17, 5, 197, 785]:
        print(f"Right: 224 x 224 in 16 x 16 patches is 14 x 14 = 196 patches plus the class token, 197. Halving the patch size makes 785 tokens, and attention compares every pair: about {785 ** 2 / 197 ** 2:.0f} times the work.")
    else:
        print(f"Not yet: got {t}. Use (img_side // patch) ** 2 + 1.")
except (TypeError, NameError):
    print("Not yet: run the cell above first, and replace the ... with (img_side // patch) ** 2 + 1.")
