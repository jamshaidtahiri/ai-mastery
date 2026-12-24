fig, ax = plt.subplots(2, 5, figsize=(10, 4.4))
for k, a in enumerate(ax.flat):
    i = int(np.where(yte == k)[0][0]); p, attn = vit(Xte[i])
    a.imshow(Xte[i], cmap="gray_r")
    a.imshow(np.kron(attn.reshape(4, 4), np.ones((2, 2))), cmap="Reds", alpha=0.45)   # each patch's share, 2 x 2 pixels each
    a.set_title(f"{k}: says {p.argmax()} ({p.max():.0%})"); a.axis("off")
plt.suptitle("where the class token looks in the last layer"); plt.show()
