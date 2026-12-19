"""Extra test scenes 1033-1049 for frozen policies: python run.py LABEL=POLICY_DIR ..."""
import sys, types, time
sys.path.insert(0, "/mnt/pve/uhome/cjchang/physical-ai26-course-project/scripts/asl")
import cup_batch
cfg = types.SimpleNamespace(execution=types.SimpleNamespace(timeout_s=10800.0))
for arg in sys.argv[1:]:
    name, pol = arg.split("=", 1)
    t = time.time()
    b = cup_batch.run_batch(cfg, pol, "1033:1050", ".", name)
    print("BATCH", name, b.successes, b.n, round(time.time() - t), flush=True)
print("TEST50_DONE", flush=True)
