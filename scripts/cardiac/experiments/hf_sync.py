"""Back up finished finetune checkpoints to the private HF repo and free the local copy.

For every FINISHED finetune run (test metrics exist, log idle for > IDLE_S, best.ckpt present, not yet synced):
  1. upload best.ckpt (+ test metrics json + selected_patients.json) to  <PREFIX>/finetuning/<run>/
  2. verify the remote file size equals the local size
  3. only then delete the local checkpoint files of that run (the run folder keeps selected_patients.json
     and HF_REMOTE.txt saying where the weights are).
Pretraining weights are NEVER touched. Restore a run with scripts/cardiac/experiments/hf_restore.py <run>.
With --threshold-gb T the script does nothing while the home folder is below T GB; above T it syncs
(oldest finished runs first) until the estimated usage is T-10 GB.
usage: python3 hf_sync.py [--once] [--loop SECONDS] [--dry-run] [--max N] [--threshold-gb T]
"""
import argparse, csv, glob, json, os, subprocess, sys, time
from huggingface_hub import HfApi, CommitOperationAdd

REPO = "truongvu2710/pix2repv2-camus-checkpoints"
PREFIX = "session2"
IDLE_S = 1200
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
os.chdir(ROOT)
F = "output/lightning_logs/finetuning/cardiac"
E = "output/evaluation_results/pix2repv2_test"
MAN = "output/hf_sync_manifest.json"


def home_gb():
    out = subprocess.run(["du", "-s", "--apparent-size", os.path.expanduser("~")], capture_output=True, text=True).stdout
    return int(out.split()[0]) * 1024 / 1e9


def load_manifest():
    return json.load(open(MAN)) if os.path.exists(MAN) else {}


def candidates(done):
    orig = {r["local_name"] for r in csv.DictReader(open("output/camus_checkpoints_meta/manifest.csv"))}
    for d in sorted(glob.glob(f"{F}/*/checkpoints")):
        run = d.split("/")[-2]
        if run in done or run in orig:          # originals are already in the repo under current/
            continue
        best = d + "/best.ckpt"
        if not os.path.exists(best):
            continue
        if not os.path.exists(f"{E}/metrics_{run}.json"):
            continue
        log = f"output/logs/{run}.log"
        if os.path.exists(log) and time.time() - os.stat(log).st_mtime < IDLE_S:
            continue
        yield run, d


def sync_one(api, run, d, dry):
    best = os.path.realpath(d + "/best.ckpt")
    size = os.stat(best).st_size
    base = f"{PREFIX}/finetuning/{run}"
    ops = [CommitOperationAdd(f"{base}/best.ckpt", best),
           CommitOperationAdd(f"{base}/test_metrics.json", f"{E}/metrics_{run}.json")]
    sp = d + "/selected_patients.json"
    if os.path.exists(sp):
        ops.append(CommitOperationAdd(f"{base}/selected_patients.json", sp))
    if dry:
        print(f"[dry] {run}: {size/1e6:.0f} MB -> {base}"); return None
    t = time.time()
    api.create_commit(REPO, ops, repo_type="model", commit_message=f"finetune run {run}")
    info = api.get_paths_info(REPO, [f"{base}/best.ckpt"], repo_type="model")
    if not info or info[0].size != size:
        print(f"!! size mismatch for {run}, keeping local copy"); return None
    # verified: free the local weights
    for f in glob.glob(d + "/*.ckpt"):
        if os.path.islink(f) or os.path.isfile(f):
            os.remove(f)
    open(d + "/HF_REMOTE.txt", "w").write(f"{REPO}/{base}/best.ckpt\n")
    print(f"synced {run}: {size/1e6:.0f} MB in {time.time()-t:.0f}s")
    return {"remote": f"{base}/best.ckpt", "size": size, "time": time.strftime("%Y-%m-%d %H:%M:%S")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true"); ap.add_argument("--loop", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true"); ap.add_argument("--max", type=int, default=1000)
    ap.add_argument("--threshold-gb", type=float, default=0.0)
    a = ap.parse_args()
    api = HfApi()
    while True:
        done = load_manifest(); n = 0
        usage = home_gb() if a.threshold_gb else 0.0
        if a.threshold_gb and usage < a.threshold_gb:
            print(f"[{time.strftime('%H:%M:%S')}] home {usage:.0f} GB < {a.threshold_gb:.0f} GB threshold, nothing to do", flush=True)
            if a.once or not a.loop:
                break
            time.sleep(a.loop); continue
        for run, d in list(candidates(done)):
            if n >= a.max or (a.threshold_gb and usage < a.threshold_gb - 10):
                break
            try:
                res = sync_one(api, run, d, a.dry_run)
            except Exception as e:
                print(f"error on {run}: {e!r}"[:300]); continue
            if res:
                done[run] = res; json.dump(done, open(MAN, "w"), indent=1); n += 1
                usage -= res["size"] / 1e9
        print(f"[{time.strftime('%H:%M:%S')}] pass done, {n} runs synced, {len(done)} total in manifest", flush=True)
        if a.once or not a.loop:
            break
        time.sleep(a.loop)


main()
