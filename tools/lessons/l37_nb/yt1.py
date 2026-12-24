def my_prefix_mask(n_pic, n_text):
    """Return a (n_pic + n_text) square array: 0 where token i may look at token j, -inf where it may not.
    Rules: every token sees every picture token; picture tokens never see text; a text token sees itself and earlier text."""
    L = n_pic + n_text
    m = np.zeros((L, L))
    ...                        # your lines here
    return m

print(my_prefix_mask(3, 3))
