rng = np.random.default_rng(0)
d, r, s = 8, 2, 2.0                                   # size, rank, scale alpha/r
W0 = rng.normal(size=(d, d))                          # the frozen "pretrained" weight
true_change = rng.normal(size=(d, r)) @ rng.normal(size=(r, d)) * 0.3   # the new task needs a rank-2 change
X = rng.normal(size=(d, 200)); Y = (W0 + true_change) @ X               # 200 examples of the new task

A = rng.normal(size=(r, d)) / np.sqrt(d)              # random start
B = np.zeros((d, r))                                  # zero start: at step 0 the model is exactly W0
lr = 0.02
for step in range(301):
    err = (W0 + s * B @ A) @ X - Y                    # W0 is used but never changed
    G = 2 * err @ X.T / X.shape[1]                    # gradient of the mean squared error for the whole weight
    gB, gA = s * G @ A.T, s * B.T @ G                 # chain rule: only A and B get updates
    B -= lr * gB; A -= lr * gA
    if step % 100 == 0: print(f"step {step:3d}  error {np.mean(err ** 2):.5f}")
print("trained numbers:", A.size + B.size, "of", W0.size, "| W0 unchanged, and the learned change matches:",
      np.allclose(s * B @ A, true_change, atol=1e-2))
