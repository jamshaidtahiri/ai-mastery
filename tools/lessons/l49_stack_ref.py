import numpy as np, heapq, math
class Bus:
    """A tiny publish/subscribe bus in simulated time: topics, subscribers, and per-topic loss and delay."""
    def __init__(s, seed=0):
        s.subs = {}; s.q = []; s.t = 0.0; s.n = 0; s.rng = np.random.default_rng(seed); s.qos = {}; s.sent = {}; s.lost = {}
    def subscribe(s, topic, fn): s.subs.setdefault(topic, []).append(fn)
    def set_qos(s, topic, loss=0.0, delay=0.0): s.qos[topic] = (loss, delay)
    def publish(s, topic, msg):
        loss, delay = s.qos.get(topic, (0.0, 0.0)); s.sent[topic] = s.sent.get(topic, 0) + 1
        if s.rng.random() < loss: s.lost[topic] = s.lost.get(topic, 0) + 1; return
        s.n += 1; heapq.heappush(s.q, (s.t + delay, s.n, topic, msg))
    def deliver_until(s, t):
        while s.q and s.q[0][0] <= t + 1e-12:
            tt, _, topic, msg = heapq.heappop(s.q); s.t = tt
            for fn in s.subs.get(topic, []): fn(msg)
        s.t = t
M, GR, DRAG, TAU, UMAX, DT = 1.2, 9.81, 0.3, 0.05, 2 * 1.2 * 9.81, 0.0025
def fly(T=30.0, loss=0.0, delay=0.0, watchdog=True, seed=0, est_dies_at=None, plan=((0, 2.0), (10, 5.0), (20, 1.0))):
    bus = Bus(seed); bus.set_qos("/height_estimate", loss, delay)
    rng = np.random.default_rng(seed + 100)
    st = dict(z=0.0, v=0.0, thrust=0.0, u=0.0)
    # estimator node: 3-state Kalman filter (height, speed, accelerometer bias)
    F = np.array([[1, DT, -0.5 * DT * DT], [0, 1, -DT], [0, 0, 1]]); B = np.array([0.5 * DT * DT, DT, 0])
    est = dict(x=np.zeros(3), P=np.diag([1.0, 1.0, 0.1]), alive=True)
    Q = 0.09 * np.outer(B, B) + np.diag([0, 0, 1e-8])
    est["count"] = 0
    def on_accel(a):
        if not est["alive"]: return
        est["x"] = F @ est["x"] + B * a; est["P"] = F @ est["P"] @ F.T + Q
        est["count"] += 1
        if est["count"] % 4 == 0:                         # publish at 100 Hz, like an autopilot's estimator
            bus.publish("/height_estimate", (bus.t, float(est["x"][0]), float(est["x"][1])))
    def on_baro(z):
        if not est["alive"]: return
        P = est["P"]; K = P[:, 0] / (P[0, 0] + 0.09); est["x"] = est["x"] + K * (z - est["x"][0]); est["P"] = P - np.outer(K, P[0])
    bus.subscribe("/imu", on_accel); bus.subscribe("/baro", on_baro)
    # planner node: publishes the setpoint
    ctl = dict(sp=0.0, zhat=0.0, vhat=0.0, stamp=-1.0, I=0.0, prev=None, landing=False, land_t=None)
    bus.subscribe("/setpoint", lambda sp: ctl.__setitem__("sp", sp))
    def on_est(m): ctl["stamp"], ctl["zhat"], ctl["vhat"] = m
    bus.subscribe("/height_estimate", on_est)
    kp, ki, kd, dtc = 10, 6, 6, 0.01
    def control(t):
        if watchdog and t - ctl["stamp"] > 0.5 and t > 1.0 and not ctl["landing"]:
            ctl["landing"] = True; ctl["land_t"] = t
        if ctl["landing"]:
            return M * GR * 0.96                          # open-loop gentle descent: a little under hover thrust
        e = ctl["sp"] - ctl["zhat"]; d = -ctl["vhat"]                  # D from the estimated speed
        trial = kp * e + ki * (ctl["I"] + e * dtc) + kd * d
        if 0 < trial < UMAX: ctl["I"] += e * dtc
        return kp * e + ki * ctl["I"] + kd * d
    n = int(T / DT); zs = np.zeros(n); zh = np.zeros(n); land_t = None; touch = None; maxv_touch = 0.0
    a_prev = 0.0
    for k in range(n):
        t = k * DT
        if est_dies_at is not None and t >= est_dies_at: est["alive"] = False
        for t0, sp in plan:
            if abs(t - t0) < DT / 2: bus.publish("/setpoint", sp)
        # sensors: IMU 400 Hz (every step), baro 10 Hz
        acc_true = (st["thrust"] - M * GR - DRAG * M * st["v"]) / M if st["z"] > 0 or st["thrust"] > M * GR else 0.0
        bus.publish("/imu", acc_true + 0.05 + 0.3 * rng.standard_normal())
        if k % 40 == 0: bus.publish("/baro", st["z"] + 0.3 * rng.standard_normal())
        bus.deliver_until(t)
        if k % 4 == 0: st["u"] = float(np.clip(control(t), 0, UMAX))
        st["thrust"] += DT / TAU * (st["u"] - st["thrust"])
        f = st["thrust"] - M * GR - DRAG * M * st["v"]; st["v"] += f / M * DT; st["z"] += st["v"] * DT
        if st["z"] < 0:
            if touch is None and t > 1.0: touch = t; maxv_touch = -st["v"]
            st["z"], st["v"] = 0.0, max(st["v"], 0.0)
        zs[k] = st["z"]; zh[k] = ctl["zhat"]
    return dict(z=zs, zhat=zh, land_t=ctl["land_t"], touch=touch, touch_speed=maxv_touch, sent=bus.sent.get("/height_estimate", 0), lost=bus.lost.get("/height_estimate", 0))
def score(o, plan=((0, 2.0), (10, 5.0), (20, 1.0)), T=30.0):
    z = o["z"]; t = np.arange(len(z)) * DT; sp = np.zeros_like(z)
    for t0, s in plan: sp[t >= t0] = s
    hold = np.zeros_like(z, bool)
    for t0, s in plan: hold |= (t >= t0 + 4) & (t < t0 + 10)
    return dict(rms_hold=round(float(np.sqrt(np.mean((z[hold] - sp[hold]) ** 2))), 3), max_over=round(float(np.max(z - sp)), 2), maxz=round(float(z.max()), 2))
