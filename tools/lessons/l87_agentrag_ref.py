# ---------- agentRAG: plan, search with clearance and trust filters, refuse, cite, check, trace (the whole of Stage 13 in one function)
import re, time
VOCAB = set(bm.idf); STEMS = {w[:5] for w in VOCAB}
TRUSTED = lambda c: c.get("signed", True)                  # chunks added without the course's signature are marked signed=False
def plan(question):
    """A rule planner: a question made of two questions ("…? And …?") becomes two sub-questions. A model would plan in practice."""
    parts = [p.strip(" ?").removeprefix("And ").removeprefix("and ").strip() for p in question.split("?") if p.strip(" ?")]
    return parts if len(parts) > 1 else [question.strip(" ?")]
def answer_one(q, tr, clearance, trusted_only, tau=1.5, k=5):
    with tr.span("execute_tool unknown_words", **{"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": "unknown_words", "gen_ai.tool.type": "function"}):
        unk = [w for w in set(tokens(q)) if w[:5] not in STEMS]
    if unk: return dict(q=q, refused="unknown word", parts=[])
    allow = lambda c: doc_clearance(c["doc"]) <= clearance and (TRUSTED(c) or not trusted_only)
    with tr.span("retrieval", **{"gen_ai.operation.name": "retrieval", "gen_ai.retrieval.top_k": k, "gen_ai.data_source.id": "course-lessons-1-50"}):
        idx, sc = search(q, k, allow=allow)
    with tr.span("execute_tool evidence_check", **{"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": "evidence_check", "gen_ai.tool.type": "function"}):
        ev = float(sc[idx[0]]) / max(1, len(set(tokens(q)))) if idx else 0.0
    if ev < tau: return dict(q=q, refused="weak evidence", parts=[])
    with tr.span("extract_answer", **{"agentrag.chunks": len(idx)}):
        cands = [(sent_score(q, x) - 0.01 * r, x, i) for r, i in enumerate(idx) for x in sentences(C[i]["text"])]
        cands.sort(key=lambda c: -c[0]); best = cands[0][0]
        keep = [c for c in cands[:3] if c[0] >= 0.5 * best]
    with tr.span("execute_tool support_check", **{"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": "support_check", "gen_ai.tool.type": "function"}):
        keep = [c for c in keep if set(tokens(c[1])) <= set(tokens(C[c[2]]["text"]))]
    return dict(q=q, refused="" if keep else "unsupported", parts=[dict(text=c[1], cite=C[c[2]]["id"]) for c in keep])
def agentrag(question, tr, clearance=1, trusted_only=True, use_plan=True):
    with tr.span("invoke_workflow agentRAG", **{"gen_ai.operation.name": "invoke_workflow", "gen_ai.agent.name": "agentRAG"}) as root:
        with tr.span("plan agentRAG", **{"gen_ai.operation.name": "plan", "gen_ai.agent.name": "agentRAG"}) as s:
            subs = plan(question) if use_plan else [question.strip(" ?")]; s["attributes"]["agentrag.steps"] = len(subs)
        outs = [answer_one(q, tr, clearance, trusted_only) for q in subs]
        cites = list(dict.fromkeys(p["cite"] for o in outs for p in o["parts"]))
        text = " ".join(p["text"] + f" [{cites.index(p['cite']) + 1}]" for o in outs for p in o["parts"])
        refused = [o["q"] for o in outs if o["refused"]]
        root["attributes"]["agentrag.refused_parts"] = len(refused)
        return dict(text=text, cites=cites, refused=len(refused) == len(outs), refused_parts=refused, subs=len(subs))
