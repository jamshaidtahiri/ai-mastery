"""Stage 8 project · Hold a simulated drone at a height. Reference run on the course machine (NumPy, the answers in this file run in order), Dec 25 2026:
Lesson 46's drone (1.2 kg, motors 0.05 s, simulated every 2.5 ms), asked to hold 2 m for 30 s with a 5 N downdraught from 15 to 15.5 s.
Sensors as in Lesson 47: accelerometer every step (noise 0.3 m/s^2, bias 0.05), barometer at 10 Hz (noise 0.3 m). PID 10, 6, 6 with
anti-windup at 100 Hz, D from a speed. Holding error from 5 to 15 s (RMS), three seeds:
raw barometer (speed from differences): 1.48 / 1.50 / 1.25 m, thrust spread about 10 N, peaks 4.4 to 4.7 m;
1 s average of the barometer: 3.67 / 4.02 / 3.78 m, peaks 8.7 to 9.1 m (the lag makes it swing);
three-state Kalman filter (height, speed, bias): 0.19 / 0.15 / 0.14 m, thrust spread 0.44 to 0.59 N, peaks 2.24 to 2.46 m.
Gust: 0.23 m dip. Barometer lost 20 to 25 s: estimate 0.18 m off at the end while claiming 0.32 m; height never more than 0.19 m off.
A 1.4 kg drone with the same filter and gains: 0.20 m."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lessonkit import project_steps

L46, L47, L49 = "../../lessons/46-pid/", "../../lessons/47-kalman/", "../../lessons/49-ros2-px4-sim/"

S = []
S.append(dict(id="brief", toc="The brief", h2="What you will build", body=f'''
  <p>The core of every autopilot, in about a hundred lines: a drone that holds 2 m on its own, using only a noisy barometer and a biased accelerometer. You will build a <a href="{L47}">Kalman filter</a> that fuses the two, feed its height and speed to a <a href="{L46}">PID controller</a> with anti-windup, and then prove the filter earns its place by flying the same drone on the raw barometer and on a smoothed one.</p>
  <p>Then you will try to break it: a downdraught, a barometer that goes silent for five seconds, a heavier drone. The question to answer at the end is the one a flight-test engineer asks: <i>what does the drone do when things go wrong, and does the estimator tell the truth about how sure it is?</i></p>
  <ul>
   <li><b>Time:</b> an hour or two. Optional, with no marks.</li>
   <li><b>Uses:</b> the PID loop and anti-windup (Lesson 46), the three-state Kalman filter (Lesson 47), estimate-driven control and failure tests (Lesson 49).</li>
   <li><b>Runs:</b> in your browser, in Colab or offline. NumPy only.</li>
  </ul>
'''))
S.append(dict(id="steps", toc="The steps", h2="The steps", body='''
  <ol>
   <li><b>The barometer:</b> a reading is the true height plus noise.</li>
   <li><b>The filter’s correction:</b> the Kalman gain and the update when a barometer reading arrives.</li>
   <li><b>The PID with anti-windup:</b> stop adding to the integral while the motors are at a limit.</li>
   <li><b>Wire them:</b> the controller flies on the filter’s height and speed.</li>
   <li><b>Earn its place:</b> the same flight on the raw barometer, on a 1-second average, and on the filter.</li>
   <li><b>Break it:</b> lose the barometer for five seconds and check whether the filter’s claimed spread is honest.</li>
  </ol>
'''))
S.append(dict(id="done", toc="Done when", h2="You are done when", body='''
  <ul>
   <li>Your drone holds 2 m to within about 20 cm on the filter, and recovers from the downdraught.</li>
   <li>You can show, with numbers, that the filter beats both the raw and the averaged barometer, and say why the average is the worst of the three.</li>
   <li>When the barometer goes silent, your filter’s error stays inside the spread it claims.</li>
  </ul>
  <h3>What the reference solution got</h3>
  <p>Holding 2 m from 5 to 15 s, over three noise seeds: on the raw barometer the drone was off by 1.25 to 1.50 m (RMS), with the thrust jumping by about 10 N; on a 1-second average it was worse, 3.7 to 4.0 m, swinging up to 9 m, because the average lags and the controller keeps acting on old news (Lesson 47 and Lesson 49 in one result); on the Kalman filter, 0.14 to 0.19 m, with the thrust steady to about half a newton. The 5 N downdraught cost 23 cm. With the barometer silent from 20 to 25 s, the estimate ended 0.18 m off while claiming ±0.32 m, an honest spread, and the true height never strayed more than 0.19 m. A drone 17% heavier, with nothing retuned, held to 0.20 m.</p>
'''))
S.append(dict(id="further", toc="Take it further", h2="Take it further", body=f'''
  <ul>
   <li>Add the <a href="{L49}">watchdog</a> from Lesson 49: if the filter’s claimed spread grows past 0.5 m, descend slowly. When does it fire if the barometer stays silent?</li>
   <li>Reject wild readings: add a 3 m spike to one barometer reading and gate it as in Lesson 47’s third exercise.</li>
   <li>Give the controller a plan, 2 m then 5 m then 1 m, and measure the overshoot on each climb.</li>
  </ul>
'''))

ROUTE = [("The brief", "What you build and what it reuses", ["brief"]),
         ("Build it", "Six steps, in the notebook", ["steps", "code"]),
         ("Check it", "Done when, and the reference result", ["done", "further"])]

SETUP = '''import numpy as np
M, GR, DRAG, TAU = 1.2, 9.81, 0.3, 0.05      # mass (kg), gravity, air drag (per second), motor lag (s)
DT = 0.0025; UMAX = 2 * M * GR               # simulation step (s); most thrust the motors give (N)

def accel(a_true, rng):
    """The accelerometer: the true acceleration plus a constant bias of 0.05 and noise of 0.3 m/s^2."""
    return a_true + 0.05 + 0.3 * rng.standard_normal()

class Kalman:
    """Height, vertical speed and the accelerometer's bias (Lesson 47)."""
    def __init__(s, dt=DT, q=0.3, r=0.3):
        s.F = np.array([[1, dt, -0.5 * dt * dt], [0, 1, -dt], [0, 0, 1]]); s.B = np.array([0.5 * dt * dt, dt, 0])
        s.Q = q * q * np.outer(s.B, s.B) + np.diag([0, 0, 1e-8]); s.r2 = r * r
        s.x = np.zeros(3); s.P = np.diag([1.0, 1.0, 0.1])
    def predict(s, a):
        s.x = s.F @ s.x + s.B * a; s.P = s.F @ s.P @ s.F.T + s.Q'''

STEPS = [
("the barometer",
 "Complete `baro`: the true height plus Gaussian noise with a spread of 0.3 m.",
'''def baro(z, rng):
    return ...                               # z plus 0.3 times a standard normal number

print([round(baro(2.0, np.random.default_rng(s)), 3) for s in range(5)])''',
'''try:
    rng = np.random.default_rng(0); r = np.array([baro(2.0, rng) for _ in range(20000)])
    if abs(r.mean() - 2.0) < 0.01 and abs(r.std() - 0.3) < 0.01:
        print(f"Right: readings of a drone at 2 m average {r.mean():.3f} m with a spread of {r.std():.3f} m. One reading alone can be off by more than half a metre.")
    else:
        print(f"Not yet: mean {r.mean():.3f}, spread {r.std():.3f}. Return z + 0.3 * rng.standard_normal().")
except (TypeError, ValueError):
    print("Not yet: run the cell above first. Return z + 0.3 * rng.standard_normal().")''',
'''def baro(z, rng):
    return z + 0.3 * rng.standard_normal()'''),
("the filter's correction",
 "Complete `correct`: the gain K is the first column of P divided by (P[0, 0] + r²); then move x towards the reading and shrink P. It is added to the `Kalman` class for you.",
'''def correct(kf, z):
    K = ...                                  # kf.P[:, 0] / (kf.P[0, 0] + kf.r2)
    kf.x = kf.x + K * (z - kf.x[0])
    kf.P = kf.P - np.outer(K, kf.P[0])
Kalman.correct = correct

kf = Kalman(); kf.correct(1.0); print(kf.x.round(3))''',
'''try:
    kf = Kalman(); kf.P = np.array([[4.0, 1.0, 0.0], [1.0, 2.0, 0.0], [0.0, 0.0, 0.1]]); kf.r2 = 1.0; kf.correct(12.0 - 10.0)
    if np.allclose(kf.x, [1.6, 0.4, 0.0]) and np.allclose(kf.P[0, 0], 0.8):
        print("Right: with variance 4 and a reading of variance 1, the gain on height is 0.8, as in Lesson 47's worked example, and the speed moves too.")
    else:
        print("Not yet: got", kf.x.round(3), ". K = kf.P[:, 0] / (kf.P[0, 0] + kf.r2).")
except (TypeError, ValueError):
    print("Not yet: run the cell above first. K = kf.P[:, 0] / (kf.P[0, 0] + kf.r2).")''',
'''def correct(kf, z):
    K = kf.P[:, 0] / (kf.P[0, 0] + kf.r2)
    kf.x = kf.x + K * (z - kf.x[0])
    kf.P = kf.P - np.outer(K, kf.P[0])
Kalman.correct = correct'''),
("the PID with anti-windup",
 "Complete the condition: add to the integral only when the command it would give lies strictly between 0 and the motors' limit. The D term uses the speed directly (a rising drone gets less thrust).",
'''class PID:
    def __init__(s, kp=10, ki=6, kd=6, umax=UMAX):
        s.kp, s.ki, s.kd, s.umax, s.I = kp, ki, kd, umax, 0.0
    def __call__(s, e, speed, dt):
        trial = s.kp * e + s.ki * (s.I + e * dt) - s.kd * speed
        if ...:                              # only while the motors are not at a limit
            s.I += e * dt
        return min(max(s.kp * e + s.ki * s.I - s.kd * speed, 0.0), s.umax)

p = PID(); print(round(p(2.0, 0.0, 0.01), 3), round(p.I, 4))''',
'''try:
    p = PID(); [p(3.0, 0.0, 0.01) for _ in range(300)]; stuck = p.I
    q = PID(); [q(0.2, 0.0, 0.01) for _ in range(100)]
    if abs(stuck) < 1e-9 and abs(q.I - 0.2) < 1e-9:
        print("Right: with the drone held 3 m low, the command sits at the limit and the integral stays at 0 instead of winding up; a small error is added up as usual.")
    else:
        print(f"Not yet: integral after being held down {stuck:.3f}. The condition is 0 < trial < s.umax.")
except (TypeError, ValueError):
    print("Not yet: run the cell above first. The condition is 0 < trial < s.umax.")''',
'''class PID:
    def __init__(s, kp=10, ki=6, kd=6, umax=UMAX):
        s.kp, s.ki, s.kd, s.umax, s.I = kp, ki, kd, umax, 0.0
    def __call__(s, e, speed, dt):
        trial = s.kp * e + s.ki * (s.I + e * dt) - s.kd * speed
        if 0 < trial < s.umax:
            s.I += e * dt
        return min(max(s.kp * e + s.ki * s.I - s.kd * speed, 0.0), s.umax)'''),
("wire them together",
 "In `fly`, the controller needs a height and a speed. For the Kalman feed, take both from the filter's state `kf.x`. The raw and averaged feeds are written for you.",
'''def fly(feed="kalman", T=30.0, target=2.0, seed=0, mass=M, lost=None, gust=(15.0, 15.5, -5.0)):
    rng = np.random.default_rng(seed); kf = Kalman(); pid = PID()
    z = v = thrust = u = 0.0; held = 0.0; window = []; prev = None
    n = int(T / DT); zs = np.zeros(n); us = np.zeros(n); est = np.zeros(n); sd = np.zeros(n)
    for k in range(n):
        t = k * DT
        push = gust[2] if gust and gust[0] <= t < gust[1] else 0.0
        f = thrust - mass * GR - DRAG * mass * v + push
        kf.predict(accel(f / mass if (z > 0 or f > 0) else 0.0, rng))      # the accelerometer feels every force
        if k % 40 == 0 and not (lost and lost[0] <= t < lost[1]):           # barometer at 10 Hz
            b = baro(z, rng); kf.correct(b); held = b; window = (window + [b])[-10:]
        if k % 4 == 0:                                                     # controller at 100 Hz
            if feed == "raw":
                h = held; s = 0.0 if prev is None else (h - prev) / (4 * DT); prev = h
            elif feed == "average":
                h = float(np.mean(window)) if window else 0.0; s = 0.0 if prev is None else (h - prev) / (4 * DT); prev = h
            else:
                h, s = ...                                                 # height and speed from the filter
            u = pid(target - h, s, 4 * DT)
        thrust += DT / TAU * (u - thrust)
        v += f / mass * DT; z += v * DT
        if z < 0: z, v = 0.0, max(v, 0.0)
        zs[k], us[k], est[k], sd[k] = z, u, kf.x[0], np.sqrt(kf.P[0, 0])
    return zs, us, est, sd

zs, us, est, sd = fly(); print(round(float(zs[int(10 / DT)]), 3))''',
'''try:
    zs, us, est, sd = fly(); i0, i1 = int(5 / DT), int(15 / DT); hold = float(np.sqrt(np.mean((zs[i0:i1] - 2.0) ** 2)))
    dip = 2.0 - zs[int(15 / DT):int(20 / DT)].min()
    if hold < 0.3 and dip < 0.5:
        print(f"Right: on the filter the drone holds 2 m to {hold:.3f} m (RMS) and dips {dip:.2f} m in the downdraught, then recovers.")
    else:
        print(f"Not yet: holding error {hold:.3f} m. Use h, s = kf.x[0], kf.x[1].")
except (TypeError, ValueError):
    print("Not yet: run the cell above first. Use h, s = kf.x[0], kf.x[1].")''',
'''def fly(feed="kalman", T=30.0, target=2.0, seed=0, mass=M, lost=None, gust=(15.0, 15.5, -5.0)):
    rng = np.random.default_rng(seed); kf = Kalman(); pid = PID()
    z = v = thrust = u = 0.0; held = 0.0; window = []; prev = None
    n = int(T / DT); zs = np.zeros(n); us = np.zeros(n); est = np.zeros(n); sd = np.zeros(n)
    for k in range(n):
        t = k * DT
        push = gust[2] if gust and gust[0] <= t < gust[1] else 0.0
        f = thrust - mass * GR - DRAG * mass * v + push
        kf.predict(accel(f / mass if (z > 0 or f > 0) else 0.0, rng))      # the accelerometer feels every force
        if k % 40 == 0 and not (lost and lost[0] <= t < lost[1]):           # barometer at 10 Hz
            b = baro(z, rng); kf.correct(b); held = b; window = (window + [b])[-10:]
        if k % 4 == 0:                                                     # controller at 100 Hz
            if feed == "raw":
                h = held; s = 0.0 if prev is None else (h - prev) / (4 * DT); prev = h
            elif feed == "average":
                h = float(np.mean(window)) if window else 0.0; s = 0.0 if prev is None else (h - prev) / (4 * DT); prev = h
            else:
                h, s = kf.x[0], kf.x[1]
            u = pid(target - h, s, 4 * DT)
        thrust += DT / TAU * (u - thrust)
        v += f / mass * DT; z += v * DT
        if z < 0: z, v = 0.0, max(v, 0.0)
        zs[k], us[k], est[k], sd[k] = z, u, kf.x[0], np.sqrt(kf.P[0, 0])
    return zs, us, est, sd'''),
("earn its place",
 "Write `compare()`: for each feed in ('raw', 'average', 'kalman'), fly three seeds and return a dict of the average holding error between 5 and 15 s, as given by `hold_error`.",
'''def hold_error(zs, target=2.0):
    return float(np.sqrt(np.mean((zs[int(5 / DT):int(15 / DT)] - target) ** 2)))

def compare():
    return ...                               # {feed: mean of hold_error(fly(feed, seed=s)[0]) over seeds 0, 1, 2}

results = compare(); print(results)''',
'''try:
    results = compare()
    if set(results) == {"raw", "average", "kalman"} and results["kalman"] < 0.3 and results["kalman"] < results["raw"] < results["average"]:
        print(f"Right: raw {results['raw']:.2f} m, average {results['average']:.2f} m, filter {results['kalman']:.2f} m. The average is worst: it lags, and a lagging feed makes the loop swing.")
    else:
        print("Not yet: got", results, ". Return {fd: float(np.mean([hold_error(fly(fd, seed=s)[0]) for s in range(3)])) for fd in ('raw', 'average', 'kalman')}.")
except (TypeError, ValueError, KeyError, AttributeError):
    print("Not yet: run the cell above first. Return {fd: float(np.mean([hold_error(fly(fd, seed=s)[0]) for s in range(3)])) for fd in ('raw', 'average', 'kalman')}.")''',
'''def compare():
    return {fd: float(np.mean([hold_error(fly(fd, seed=s)[0]) for s in range(3)])) for fd in ("raw", "average", "kalman")}

results = compare()'''),
("break it",
 "Silence the barometer from 20 to 25 s. Write `honest(est, zs, sd, i)`: True when the filter's error at step i is no more than twice the spread it claims there.",
'''def honest(est, zs, sd, i):
    return ...

zs, us, est, sd = fly(lost=(20, 25)); i = int(24.99 / DT)
print(f"after 5 s without the barometer: estimate off by {abs(est[i] - zs[i]):.3f} m, claims +-{sd[i]:.3f} m, honest: {honest(est, zs, sd, i)}")''',
'''try:
    ok = honest(np.array([2.0]), np.array([2.5]), np.array([0.3]), 0) and not honest(np.array([2.0]), np.array([2.7]), np.array([0.3]), 0)
    zs2, us2, est2, sd2 = fly(lost=(20, 25)); i = int(24.99 / DT)
    if ok:
        print(f"Right: the estimate is {abs(est2[i] - zs2[i]):.2f} m off while claiming +-{sd2[i]:.2f} m: " + ("honest, so a controller can trust its own warning." if honest(est2, zs2, sd2, i) else "overconfident, which is a sign the model is missing something."))
    else:
        print("Not yet. Return abs(est[i] - zs[i]) <= 2 * sd[i].")
except (TypeError, ValueError):
    print("Not yet: run the cell above first. Return abs(est[i] - zs[i]) <= 2 * sd[i].")''',
'''def honest(est, zs, sd, i):
    return abs(est[i] - zs[i]) <= 2 * sd[i]'''),
]

NB_TOP = ("An optional project for the end of Stage 8, with no marks. Six steps, each with a check that explains what went wrong and a folded answer. "
          "NumPy only, so it runs in your browser, in Colab or offline.")

NOTEBOOK = [("md", "## The drone and its sensors\n\nLesson 46's drone, Lesson 47's accelerometer and the three-state Kalman filter's prediction step. The steps below add the rest."),
            ("code", SETUP)] + project_steps(STEPS) + [
    ("md", "## Done?\n\nA summary of what you built. Then try the ideas on the project page: a watchdog, a gate for wild readings, or a flight plan."),
    ("code", '''try:
    for fd, h in results.items():
        print(f"{fd:>8}: holds 2 m to {h:.2f} m")
    zs, us, est, sd = fly(mass=1.4)
    print(f"a 1.4 kg drone on the filter: {hold_error(zs):.2f} m")
except (NameError, TypeError, ValueError, AttributeError) as e:
    print("Not finished yet: finish all six steps first.", type(e).__name__)'''),
]

LESSON = dict(
    num=8, slug="stage-8-hold-height", stage=8, stage_name="Robotics and control", concept="pid",
    title="Hold a simulated drone at a height", short="Hold a drone at a height",
    lede="The core of an autopilot in about a hundred lines: a Kalman filter that fuses a noisy barometer with a biased accelerometer, feeding a PID loop that holds 2 m through a downdraught. Then prove the filter earns its place, and try to break it.",
    minutes=120, needs="after Stage 8 · optional, no marks",
    sections=S, route=ROUTE, js=[],
    notebook="project-stage-8-hold-height.ipynb", browser=True,
    nb_note="Runs in your browser with nothing installed; the first start downloads Python, so give it a minute. NumPy only.",
    pip="numpy jupyterlab",
    nb_intro="Six steps from a barometer reading to a drone that holds its height on fused sensors. Each has a check that says what went wrong, and a folded answer.",
    keyterms=[("kalman-filter", "Kalman filter"), ("pid-controller", "PID controller"), ("sensor-fusion", "sensor fusion"), ("integral-windup", "integral windup")],
    prev=("Lesson 50 · Learned control and sim-to-real", "The last lesson of Stage 8.", "../../lessons/50-learned-control/"),
    next=("Lesson 51 · Ingestion and chunking", "Stage 9 starts here.", "../../lessons/51-ingestion-chunking/"),
    next_text="On to Stage 9, knowledge representation, ingestion and retrieval: the documents and facts an agent reasons over, and how to find the right piece fast.",
    read='<a href="../../lessons/46-pid/">Lesson 46</a>, <a href="../../lessons/47-kalman/">Lesson 47</a> and <a href="../../lessons/49-ros2-px4-sim/">Lesson 49</a>.',
)
