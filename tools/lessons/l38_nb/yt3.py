def nearest_distance(a, B):
    """For each row of a, the distance to the nearest row of B (Lesson 1's distance, in 64 dimensions)."""
    return ...

gen_d = nearest_distance(xs, Xtr); test_d = nearest_distance(Xte, Xtr)
print("first distances:", gen_d if gen_d is ... else np.round(gen_d[:3], 2))
