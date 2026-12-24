try:
    mine, ref = my_prefix_mask(3, 3), prefix_mask(3, 3)
    if np.array_equal(mine, ref) and np.array_equal(my_prefix_mask(64, 5), prefix_mask(64, 5)):
        print("Right: the picture block is all 0 (the picture is read as a whole), the picture rows are -inf over the text, and the text block is causal, as in Lesson 32.")
    elif np.isinf(mine[:3, :3]).any():
        print("Not yet: picture tokens should all see each other. The top-left n_pic x n_pic block must be 0.")
    elif not np.isinf(mine[:3, 3:]).all():
        print("Not yet: picture tokens must not see the text. Set m[:n_pic, n_pic:] = -np.inf.")
    else:
        print("Not yet: a text token may see itself and earlier text, never later text. Set the text block's entries above the diagonal to -np.inf.")
except (TypeError, NameError, ValueError):
    print("Not yet: run the cell above first, and replace the ... with lines that set the -inf entries.")
