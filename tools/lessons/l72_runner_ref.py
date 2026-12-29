"""One process of the runtime: run the nightly check from its journal until done, waiting, or killed."""
import sys, json, os
sys.path.insert(0, "/home/user/s11")
from s11kit import *
folder, mode = sys.argv[1], sys.argv[2]                      # mode: journal-keys, journal-nokeys, restart-keys, restart-nokeys
answer = sys.argv[3] if len(sys.argv) > 3 and sys.argv[3] != "-" else None
ask = len(sys.argv) > 4 and sys.argv[4] == "ask"
print("ready", flush=True)
keys = mode.endswith("-keys"); journal_on = mode.startswith("journal")
sup = Supplier(os.path.join(folder, "supplier.jsonl"), keys=keys)
jpath = os.path.join(folder, "journal.jsonl")
if not journal_on and os.path.exists(jpath): os.remove(jpath)   # no journal: every start is from the beginning
g = nightly(sup, keyed=keys, approve="ask" if ask else "yes")
status, st = run_journaled(g, dict(START_STATE), Journal(jpath), interrupt_before={"order"} if ask else (), answer=answer, by="pcb", work_s=0.003)
print(json.dumps(dict(status=status, drone=st.get("drone"))))
sys.exit(0 if status == "done" else 3)
