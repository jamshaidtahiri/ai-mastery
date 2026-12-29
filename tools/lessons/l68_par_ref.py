"""Edge corner: six workers' model calls on one 4-core machine, run one after another or side by side.
Each 'call' is a fixed amount of matrix arithmetic (a stand-in for a small model's forward pass), one thread per process."""
import os, time, json, sys
os.environ["OMP_NUM_THREADS"] = "1"; os.environ["OPENBLAS_NUM_THREADS"] = "1"
from multiprocessing import Pool
def call(_):
    import numpy as np
    a = np.random.default_rng(0).standard_normal((384, 384)).astype(np.float32)
    t = time.perf_counter()
    for _ in range(60): a = np.tanh(a @ a / 20)
    return time.perf_counter() - t
if __name__ == "__main__":
    R = {}
    one = [call(0) for _ in range(5)]; R["one_call_s"] = round(sorted(one)[2], 3)
    for procs in (1, 2, 3, 4, 6):
        ts = []
        for rep in range(3):
            t = time.perf_counter()
            with Pool(procs) as p: p.map(call, range(6))
            ts.append(time.perf_counter() - t)
        R[str(procs)] = round(sorted(ts)[1], 3)
    R["cores"] = os.cpu_count()
    json.dump(R, open("l68/par.json", "w")); print(R)
