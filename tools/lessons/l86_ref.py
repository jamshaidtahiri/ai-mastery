"""Lesson 86 experiment: tracing the Stage 13 workflow, with a small tracer and with the OpenTelemetry SDK 1.46.2; overhead, per-step times,
a planted slow step, sampling, and what a trace file holds."""
import sys, json, time, os, statistics as st; sys.path.insert(0, "/home/user/s13")
from s13kit import *
import numpy as np
exec(open("tracer.py").read()); exec(open("pipeline.py").read())
R = {"machine": "Intel Xeon 2.10 GHz, 4 cores"}
QS = [q["question"] for q in Q] + [u["question"] for u in U]
def run_all(tr, reps=5):
    ts = []
    for _ in range(reps):
        for q in QS:
            t0 = time.perf_counter(); ask(q, tr); ts.append((time.perf_counter() - t0) * 1e6)
    return ts
def pct(xs, p): xs = sorted(xs); return round(xs[int(p * (len(xs) - 1))], 1)
# ---------- overhead
for f in ("t.jsonl", "otel.jsonl"):
    if os.path.exists(f): os.remove(f)
run_all(NoTracer(), 1)                                         # warm up
base = run_all(NoTracer()); mem = run_all(Tracer()); filed = run_all(Tracer("t.jsonl"))
from opentelemetry import trace as ot
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, BatchSpanProcessor, SpanExporter, SpanExportResult
class FileExporter(SpanExporter):
    """Write each finished span as one JSON line to a local file: no network, no collector."""
    def __init__(self, path): self.f = open(path, "a")
    def export(self, spans):
        for s in spans: self.f.write(s.to_json(indent=None) + "\n")
        self.f.flush(); return SpanExportResult.SUCCESS
    def shutdown(self): self.f.close()
def otel_tracer(proc_cls, path):
    prov = TracerProvider(); prov.add_span_processor(proc_cls(FileExporter(path))); t = prov.get_tracer("agentrag")
    class Adapter:
        def span(self, name, **attrs):
            import contextlib
            @contextlib.contextmanager
            def cm():
                with t.start_as_current_span(name, attributes=attrs) as s:
                    holder = {"attributes": {}}
                    yield holder
                    for k, v in holder["attributes"].items(): s.set_attribute(k, v)
            return cm()
    return Adapter(), prov
ot_simple, p1 = otel_tracer(SimpleSpanProcessor, "otel.jsonl"); simple = run_all(ot_simple)
ot_batch, p2 = otel_tracer(BatchSpanProcessor, "otel_batch.jsonl"); batch = run_all(ot_batch); p2.force_flush()
R["overhead_us"] = {name: dict(p50=pct(xs, .5), p95=pct(xs, .95)) for name, xs in
                    (("no tracing", base), ("small tracer, in memory", mem), ("small tracer, to a file", filed),
                     ("OpenTelemetry SDK, simple processor, to a file", simple), ("OpenTelemetry SDK, batch processor, to a file", batch))}
import importlib.metadata as md
R["versions"] = {p: md.version(p) for p in ("opentelemetry-sdk", "opentelemetry-api", "opentelemetry-semantic-conventions")}
R["bytes_per_trace"] = {"small tracer": round(os.path.getsize("t.jsonl") / (5 * len(QS))), "OpenTelemetry SDK": round(os.path.getsize("otel.jsonl") / (5 * len(QS)))}
one = json.loads(open("otel.jsonl").readline()); R["otel_span_keys"] = sorted(one.keys())
# ---------- per-step times from the traces
tr = Tracer(); run_all(tr, 3)
steps = {}
for s in tr.spans: steps.setdefault(s["name"], []).append((s["end_ns"] - s["start_ns"]) / 1e3)
R["steps_us"] = {k: dict(n=len(v), p50=pct(v, .5), p95=pct(v, .95), share=0) for k, v in steps.items()}
tot = sum(sum(v) for k, v in steps.items() if k != "invoke_workflow agentRAG")
for k, v in steps.items():
    if k != "invoke_workflow agentRAG": R["steps_us"][k]["share"] = round(sum(v) / tot, 3)
R["refusals"] = {r: sum(1 for s in tr.spans if s["name"] == "invoke_workflow agentRAG" and s["attributes"].get("agentrag.refused") == r) // 3 for r in ("no", "unknown word", "weak evidence")}
# ---------- a planted slow step: every 10th support check waits 20 ms; can the traces find it?
SLOW["on"] = True; SLOW["n"] = 0
tr2 = Tracer(); ts2 = run_all(tr2, 3)
roots = [s for s in tr2.spans if s["parent_id"] is None]; slow_roots = [s for s in roots if (s["end_ns"] - s["start_ns"]) / 1e6 > 10]
by_trace = {}
for s in tr2.spans: by_trace.setdefault(s["trace_id"], []).append(s)
culprit = {}
for r in slow_roots:
    kids = [s for s in by_trace[r["trace_id"]] if s["parent_id"] == r["span_id"]]
    k = max(kids, key=lambda s: s["end_ns"] - s["start_ns"]); culprit[k["name"]] = culprit.get(k["name"], 0) + 1
R["slow"] = dict(requests=len(roots), slow=len(slow_roots), p50_ms=round(pct(ts2, .5) / 1000, 2), p95_ms=round(pct(ts2, .95) / 1000, 2),
                 p99_ms=round(pct(ts2, .99) / 1000, 2), culprit=culprit)
# ---------- sampling: which traces survive?
samp = {}
for name, kw in (("keep all", dict(sample=1.0)), ("keep 1 in 10 at random", dict(sample=0.1, seed=86)), ("1 in 10, plus every trace over 10 ms", dict(sample=0.1, keep_slow_ms=10, seed=86))):
    SLOW["n"] = 0; t3 = Tracer(**kw); run_all(t3, 3)
    rts = [s for s in t3.spans if s["parent_id"] is None]
    samp[name] = dict(traces=len(rts), slow_kept=sum((s["end_ns"] - s["start_ns"]) / 1e6 > 10 for s in rts), spans=len(t3.spans))
R["sampling"] = samp; R["slow_total"] = len(slow_roots)
SLOW["on"] = False
# ---------- what a trace holds: an example, with query text left out (the conventions make it opt-in)
t4 = Tracer(); ask(Q[0]["question"], t4)
R["example"] = [dict(name=s["name"], parent=s["parent_id"] is not None, us=round((s["end_ns"] - s["start_ns"]) / 1e3, 1), attributes=s["attributes"]) for s in sorted(t4.spans, key=lambda s: s["start_ns"])]
json.dump(R, open("r.json", "w"), indent=1); print(json.dumps(R, indent=1)[:5000])
