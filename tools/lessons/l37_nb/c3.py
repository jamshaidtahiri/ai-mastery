import matplotlib.pyplot as plt
i = 0; text, probs, attn = read(CLEAN, PICS[i])
fig, ax = plt.subplots(len(text) + 1, 1, figsize=(6, 1.1 * (len(text) + 1)))
ax[0].imshow(PICS[i], cmap="gray"); ax[0].set_title(f"the picture; the reader writes {text!r}"); ax[0].axis("off")
for k, ch in enumerate(text):
    A = np.kron(attn[k].reshape(4, 16), np.ones((8, 8)))      # each picture token covers 8 x 8 pixels
    ax[k + 1].imshow(PICS[i], cmap="gray"); ax[k + 1].imshow(A, cmap="Reds", alpha=0.55); ax[k + 1].axis("off")
    ax[k + 1].set_title(f"writing {ch!r} ({probs[k]:.0%} sure): where it looks", fontsize=9)
plt.tight_layout(); plt.show()
