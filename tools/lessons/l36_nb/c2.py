img = Xte[0]
P = img.reshape(4, 2, 4, 2).transpose(0, 2, 1, 3).reshape(16, 4)       # 4 x 4 grid of 2 x 2 patches, row by row
print("digit", yte[0], "-> 16 patches of 4 numbers:", P.shape)
print("patch 0 (top-left):", P[0], "| patch 5:", np.round(P[5], 2))
fig, ax = plt.subplots(1, 2, figsize=(6, 3))
ax[0].imshow(img, cmap="gray_r"); ax[0].set_title(f"digit {yte[0]}")
for k in range(1, 4): ax[0].axhline(2 * k - 0.5, color="tab:red"); ax[0].axvline(2 * k - 0.5, color="tab:red")
ax[1].imshow(P, cmap="gray_r", aspect="auto"); ax[1].set_title("16 tokens of 4 numbers"); ax[1].set_xlabel("pixel in patch"); ax[1].set_ylabel("token")
for a in ax: a.set_xticks([]); a.set_yticks([])
plt.show()
