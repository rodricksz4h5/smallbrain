"""Start jobs on the deployed Modal app; they keep running without this laptop. modal_start.py FUNC key=value ...  |  modal_start.py status"""
import json, sys, modal
F = ".cache/modal_calls.json"
try: calls = json.load(open(F))
except FileNotFoundError: calls = {}
if sys.argv[1] == "status":
    for n, i in calls.items():
        try: modal.FunctionCall.from_id(i).get(timeout=1); s = "FINISHED"
        except TimeoutError: s = "running"
        except Exception as e: s = f"FAILED {type(e).__name__} {str(e)[:150]}"
        print(n, s)
elif sys.argv[1] == "cancel":
    modal.FunctionCall.from_id(calls.pop(sys.argv[2])).cancel(terminate_containers=True); json.dump(calls, open(F, "w"), indent=1); print("cancelled", sys.argv[2])
else:
    k = {a: int(b) if b.isdigit() else b for a, b in (x.split("=", 1) for x in sys.argv[2:])}
    c = modal.Function.from_name("smallbrain-tmp", sys.argv[1]).spawn(**k); n = sys.argv[1] + ":" + str(k.get("name") or k.get("adapter") or k.get("model")) + (":" + k["shard"] if "shard" in k else ""); calls[n] = c.object_id
    json.dump(calls, open(F, "w"), indent=1); print("started", n, c.object_id)
