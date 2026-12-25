YT = [
(3, "predict the droop",
 "P alone needs a lasting error to hold the drone up. Write `droop(kp)`: the error at which Kp × error equals the drone's weight in newtons. Then compare it with the simulation.",
'''def droop(kp):
    return ...

print([round(droop(kp), 3) for kp in (10, 20, 40)], "m predicted for Kp 10, 20, 40")''',
'''try:
    ok = all(abs(droop(k) - M * GRAV / k) < 1e-9 for k in (10, 20, 40))
    if ok:
        sim = -(fly(P(20))[0][-int(2 / DT):].mean() - 2.0)
        print(f"Right: {droop(10):.2f}, {droop(20):.2f} and {droop(40):.2f} m. The simulated drone with Kp 20 ends {sim:.2f} m short on average while it still bobs: the formula gives the size of the problem, and the wobble and air drag move the exact figure.")
    else:
        print("Not yet: the weight is M * GRAV newtons, so droop = M * GRAV / kp.")
except (TypeError, ValueError):
    print("Not yet: run the cell above first, and replace the ... with M * GRAV / kp.")''',
'''def droop(kp):
    return M * GRAV / kp'''),
(5, "the PID sum by hand",
 "Complete `pid_command`: the three terms added together. Then check the step worked on the page: height 1.50 m, 1.48 m one step before, error so far 1.2 m·s, gains 10, 6, 6, step 0.02 s.",
'''def pid_command(e, e_before, error_sum, dt, kp=10, ki=6, kd=6):
    return ...                       # P + I + D

print(pid_command(2.0 - 1.50, 2.0 - 1.48, 1.2, 0.02))''',
'''try:
    u = pid_command(0.5, 0.52, 1.2, 0.02)
    if abs(u - 6.2) < 1e-9 and abs(pid_command(1.0, 1.0, 0.0, 0.02, 3, 0, 9) - 3.0) < 1e-9:
        print(f"Right: {u:.1f} N, below the {M * GRAV:.2f} N hover thrust, so the drone slows its climb before it arrives.")
    else:
        print(f"Not yet: got {u}. Return kp * e + ki * error_sum + kd * (e - e_before) / dt.")
except (TypeError, ValueError):
    print("Not yet: run the cell above first, and replace the ... with kp * e + ki * error_sum + kd * (e - e_before) / dt.")''',
'''def pid_command(e, e_before, error_sum, dt, kp=10, ki=6, kd=6):
    return kp * e + ki * error_sum + kd * (e - e_before) / dt'''),
(9, "find the slowest loop that still works",
 "Write `holds(hz)`: fly PID 10, 6, 6 with the loop at `hz` and return True if every height in the last 2 seconds is within 5 cm of 2 m. Then find the slowest rate in the list that holds.",
'''def holds(hz):
    zs, _ = fly(PID(10, 6, 6), ctrl_dt=1 / hz)
    return ...

rates = [400, 50, 20, 10, 7, 5, 4]
print([hz for hz in rates if holds(hz)])''',
'''try:
    got = [hz for hz in [400, 50, 20, 10, 7, 5, 4] if holds(hz)]
    if got == [400, 50, 20, 10, 7]:
        print("Right: it holds down to 7 Hz and fails at 5 and 4 Hz. Height changes slowly; a tilt loop would need far faster.")
    else:
        print(f"Not yet: got {got}. Return bool(np.all(np.abs(zs[-int(2 / DT):] - 2.0) <= 0.05)).")
except (TypeError, ValueError):
    print("Not yet: run the cell above first, and replace the ... with bool(np.all(np.abs(zs[-int(2 / DT):] - 2.0) <= 0.05)).")''',
'''def holds(hz):
    zs, _ = fly(PID(10, 6, 6), ctrl_dt=1 / hz)
    return bool(np.all(np.abs(zs[-int(2 / DT):] - 2.0) <= 0.05))'''),
]
