"""Lesson 72 experiment: your own runtime under kill -9. The nightly check runs in a child process that is killed at random moments and
started again until it finishes; then an approval that waits across processes; then what the journal costs."""
import sys, os, json, time, random, signal, subprocess, tempfile, statistics as stt
sys.path.insert(0, "/home/user/s11")
from s11kit import *
R = {}
RUNNER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runner.py")
def until_done(mode, rng, max_kill_s=0.20):
    d = tempfile.mkdtemp(); kills = 0; t0 = time.time()
    while True:
        p = subprocess.Popen([sys.executable, RUNNER, d, mode], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        p.stdout.readline()                                          # wait until Python has started and loaded the kit
        try:
            p.wait(timeout=rng.uniform(0.0, max_kill_s))             # then kill it at a random moment of its work
            if p.returncode == 0: break
        except subprocess.TimeoutExpired:
            p.send_signal(signal.SIGKILL); p.wait(); kills += 1
    sup = Supplier(os.path.join(d, "supplier.jsonl"))
    j = os.path.join(d, "journal.jsonl")
    return dict(kills=kills, dup=sup.duplicates(), actions=len(sup.actions()), seconds=time.time() - t0,
                journal_lines=sum(1 for _ in open(j)) if os.path.exists(j) else 0, journal_bytes=os.path.getsize(j) if os.path.exists(j) else 0)
R["kill"] = {}
for mode in ("journal-keys", "journal-nokeys", "restart-keys", "restart-nokeys"):
    rng = random.Random(72); rs = [until_done(mode, rng) for _ in range(150)]
    R["kill"][mode] = dict(runs=len(rs), kills=round(stt.mean(r["kills"] for r in rs), 2), dup=round(stt.mean(r["dup"] for r in rs), 3),
                           runs_with_dup=round(sum(r["dup"] > 0 for r in rs) / len(rs), 3), actions=round(stt.mean(r["actions"] for r in rs), 2),
                           seconds=round(stt.mean(r["seconds"] for r in rs), 2), journal_lines=round(stt.mean(r["journal_lines"] for r in rs), 1),
                           journal_bytes=round(stt.mean(r["journal_bytes"] for r in rs)))
# ---------- an approval that waits across processes: each process exits while it waits; the answer is given to a new one
d = tempfile.mkdtemp(); asks = []; answer = "-"; procs = 0
while True:
    out = subprocess.run([sys.executable, RUNNER, d, "journal-keys", answer, "ask"], capture_output=True, text=True); procs += 1
    r = json.loads(out.stdout.splitlines()[-1])
    if r["status"] == "done": break
    asks.append(r["drone"]); answer = "yes"
ev = Journal(os.path.join(d, "journal.jsonl")).events()
R["approval"] = dict(processes=procs, asked_about=asks, answers=[dict(node=e["node"], value=e["value"], by=e["by"]) for e in ev if e["type"] == "answer"],
                     actions=len(Supplier(os.path.join(d, "supplier.jsonl")).actions()), dup=Supplier(os.path.join(d, "supplier.jsonl")).duplicates())
# ---------- a journal cut off in the middle of a line still reads back
d = tempfile.mkdtemp(); j = Journal(os.path.join(d, "j.jsonl")); j.append(dict(type="step", step=1, state={}, next="read"))
open(j.path, "a").write('{"type": "step", "step": 2, "sta')       # what a power cut in the middle of a write can leave
R["torn_line"] = dict(events_read=len(j.events()))
# ---------- what the journal costs in one process (no kills): fsync on and off
def timed(fsync):
    d = tempfile.mkdtemp(); sup = Supplier(os.path.join(d, "s.jsonl"), fsync=fsync); g = nightly(sup, approve="yes")
    t0 = time.perf_counter(); run_journaled(g, dict(START_STATE), Journal(os.path.join(d, "j.jsonl"), fsync=fsync)); return time.perf_counter() - t0
R["cost"] = dict(fsync_ms=round(stt.median(timed(True) for _ in range(20)) * 1000, 2), no_fsync_ms=round(stt.median(timed(False) for _ in range(20)) * 1000, 2))
d = tempfile.mkdtemp(); t0 = time.perf_counter(); subprocess.run([sys.executable, RUNNER, d, "journal-keys"], capture_output=True); R["cost"]["one_process_s"] = round(time.perf_counter() - t0, 3)
json.dump(R, open("l72/r.json", "w"), indent=1); print(json.dumps(R, indent=1))
