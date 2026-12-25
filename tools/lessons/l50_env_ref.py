import numpy as np
GR, DRAG = 9.81, 0.3
SIM_DT, CTRL_EVERY = 0.005, 4                 # physics at 200 Hz, policy at 50 Hz
T = 8.0; STEPS = int(T / SIM_DT)
def rollout(policy, params, B, rng, mass=1.2, lag=0.05, noise=0.0, delay=0, target=2.0, return_traj=False, umax=2.0):
    """Run B drones at once. mass, lag, noise, delay may be arrays of length B (domain randomisation).
    policy(params, obs) -> thrust command in units of the nominal hover thrust (1.2 kg). Returns cost per drone (lower is better)."""
    mass = np.broadcast_to(np.asarray(mass, float), (B,)).copy(); lag = np.broadcast_to(np.asarray(lag, float), (B,)).copy()
    noise = np.broadcast_to(np.asarray(noise, float), (B,)).copy(); delay = np.broadcast_to(np.asarray(delay, int), (B,)).copy()
    z = np.zeros(B); v = np.zeros(B); th = np.zeros(B); u = np.zeros(B); I = np.zeros(B)
    hist = [np.zeros((B, 2)) for _ in range(8)]
    cost = np.zeros(B); hold = np.zeros(B); nh = 0; traj = []; peak = np.zeros(B)
    for k in range(STEPS):
        if k % CTRL_EVERY == 0:
            meas = np.stack([z + noise * rng.standard_normal(B), v + 2 * noise * rng.standard_normal(B)], 1)
            hist.insert(0, meas); hist.pop()
            m = np.stack([hist[d][i] for i, d in enumerate(delay)]) if delay.any() else meas
            e = target - m[:, 0]; I = np.clip(I + e * SIM_DT * CTRL_EVERY, -5, 5)
            obs = np.stack([e / 2, -m[:, 1] / 2, I / 2], 1)
            u = np.clip(policy(params, obs), 0, umax) * 1.2 * GR
        th += SIM_DT / lag * (u - th)
        f = th - mass * GR - DRAG * mass * v; v += f / mass * SIM_DT; z += v * SIM_DT
        hit = z < 0; z[hit] = 0; v[hit] = np.maximum(v[hit], 0)
        err = np.abs(z - target); cost += err * SIM_DT; peak = np.maximum(peak, z)
        if k * SIM_DT >= 4.0: hold += (z - target) ** 2; nh += 1
        if return_traj and k % 10 == 0: traj.append(z.copy())
    out = dict(cost=cost, hold_rms=np.sqrt(hold / nh), peak=peak)
    if return_traj: out["traj"] = np.array(traj)
    return out
def mlp(params, obs, H=16):
    W1 = params[:3 * H].reshape(3, H); b1 = params[3 * H:4 * H]; W2 = params[4 * H:5 * H]; b2 = params[5 * H]
    return 1.0 + np.tanh(obs @ W1 + b1) @ W2 + b2          # around hover
NP = 5 * 16 + 1
def pid_policy(params, obs):
    kp, ki, kd = params                                    # gains in units of hover thrust per (2 m)
    return 1.0 + kp * obs[:, 0] + ki * obs[:, 2] + kd * obs[:, 1]
def mlp_batch(P, obs, H=16):
    """One set of weights per drone: P has shape (B, NP), obs (B, 3)."""
    W1 = P[:, :3 * H].reshape(-1, 3, H); b1 = P[:, 3 * H:4 * H]; W2 = P[:, 4 * H:5 * H]; b2 = P[:, 5 * H]
    h = np.tanh(np.einsum("bi,bih->bh", obs, W1) + b1)
    return 1.0 + (h * W2).sum(1) + b2
