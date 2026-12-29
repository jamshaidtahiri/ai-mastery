import time, numpy as np
def read_speed(mb=200, rounds=7):
    """GB a second this machine can read from memory: sum a large array, several times, take the median."""
    a = np.ones(mb * 1_000_000 // 8); v = []
    for r in range(rounds):
        t = time.perf_counter(); a.sum(); v.append(a.nbytes / (time.perf_counter() - t) / 1e9)
    return float(np.median(v[2:]))
print(f"memory read speed here, one thread: {read_speed():.1f} GB/s")
