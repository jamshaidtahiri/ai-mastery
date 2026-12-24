# a 3 x 4 matrix built from a column of 3 and a row of 4: rank 1
B = np.array([[1.], [2.], [3.]])          # 3 x 1
A = np.array([[1., 0., 2., 1.]])          # 1 x 4
M = B @ A
print(M)
print("numbers stored:", B.size + A.size, "instead of", M.size, "| rank:", np.linalg.matrix_rank(M))
d, r = 128, 4
print(f"a {d} x {d} change at rank {r}: {r * (d + d):,} numbers instead of {d * d:,} ({d * d // (r * 2 * d)} times fewer)")
