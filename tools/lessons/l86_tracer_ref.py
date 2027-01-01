# ---------- a small tracer: spans with ids, parents, times and attributes, written one JSON line each (the shape OpenTelemetry uses)
import json, os, time, secrets, contextlib
class Tracer:
    def __init__(self, path=None, sample=1.0, keep_slow_ms=None, seed=None):
        self.path, self.sample, self.keep_slow_ms = path, sample, keep_slow_ms
        self.stack, self.buffer, self.spans = [], [], []
        import random; self.rng = random.Random(seed)
    @contextlib.contextmanager
    def span(self, name, **attrs):
        parent = self.stack[-1] if self.stack else None
        s = dict(name=name, trace_id=parent["trace_id"] if parent else secrets.token_hex(16), span_id=secrets.token_hex(8),
                 parent_id=parent["span_id"] if parent else None, start_ns=time.time_ns(), attributes=dict(attrs), status="OK")
        self.stack.append(s)
        try:
            yield s
        except Exception as e:
            s["status"] = "ERROR"; s["attributes"]["error.type"] = type(e).__name__; raise
        finally:
            s["end_ns"] = time.time_ns(); self.stack.pop(); self.buffer.append(s)
            if parent is None: self._finish_trace(s)
    def _finish_trace(self, root):
        """Keep or drop the whole trace at its end: head sampling by chance, plus (if set) every slow or failed trace."""
        ms = (root["end_ns"] - root["start_ns"]) / 1e6
        keep = self.rng.random() < self.sample
        if self.keep_slow_ms is not None and (ms >= self.keep_slow_ms or any(s["status"] == "ERROR" for s in self.buffer)): keep = True
        if keep:
            self.spans.extend(self.buffer)
            if self.path:
                with open(self.path, "a") as f:
                    for s in self.buffer: f.write(json.dumps(s) + "\n")
        self.buffer = []
class NoTracer:
    @contextlib.contextmanager
    def span(self, name, **attrs): yield {"attributes": {}}
