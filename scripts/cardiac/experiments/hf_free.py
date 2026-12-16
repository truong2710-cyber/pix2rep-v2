"""Disk guard (user Dec 14 02:40: "auto decide what to delete if disk is full; upload to HF before deleting").

Runs alongside hf_sync.py (which already backs up + frees finished fine-tune runs above 80 GB). This script acts only
when the disk is really tight:
  home folder (apparent size; the quota was hit at ~107-130 GB) > --limit-gb (default 95), or < --min-free-gb free on
  the filesystem. Recent "Disk quota exceeded" lines in logs are reported.
It then frees space, in this order, until home < --target-gb (default 85):
  1. Original fine-tune runs listed in output/camus_checkpoints_meta/manifest.csv (already in the HF repo under
     their repo_folder): check every listed file exists remotely with the same size, then delete the local .ckpt files
     (HF_REMOTE.txt left in the run folder).
  2. Pretraining checkpoints epoch=*.ckpt of FINISHED pretrainings (a <exp>_rescaled/checkpoints/best.ckpt exists and the
     pretraining is not running), except the files best.ckpt / last.ckpt point to: upload to
     <PREFIX>/pretraining/<exp>/<file>, verify the size, delete the local file.
  3. last.ckpt (weights + optimizer, only needed to resume) of FINISHED pretrainings, same upload / verify / delete.
Never touched: best.ckpt (and its target) of any pretraining, anything of unfinished or running pretrainings, data/,
.venv, logs, wandb.
Everything deleted is logged to output/hf_free_log.jsonl.
usage: python hf_free.py [--loop SECONDS] [--dry-run] [--force]
"""
import argparse, csv, glob, json, os, re, shutil, subprocess, time
from huggingface_hub import HfApi, CommitOperationAdd

REPO = "truongvu2710/pix2repv2-camus-checkpoints"
PREFIX = "session2"
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
os.chdir(ROOT)
LOG = "output/hf_free_log.jsonl"
FT = "output/lightning_logs/finetuning/cardiac"
PT = "output/lightning_logs/pretraining/cardiac"


def home_gb():
    out = subprocess.run(["du", "-s", "--apparent-size", os.path.expanduser("~")], capture_output=True, text=True).stdout
    return int(out.split()[0]) * 1024 / 1e9


def disk_errors():
    now = time.time()
    for f in glob.glob("output/logs/*.log"):
        if now - os.stat(f).st_mtime > 1800:
            continue
        with open(f, "rb") as fh:
            fh.seek(max(0, os.path.getsize(f) - 20000))
            if re.search(rb"Disk quota exceeded|No space left on device", fh.read()):
                return f
    return None


def running_exps():
    out = subprocess.run(["bash", "-c", "for j in $(squeue --me -h -t R -o %i); do timeout 90 srun --jobid=$j --overlap -N1 -n1 "
                          "ps -u $USER -o args 2>/dev/null; done"], capture_output=True, text=True).stdout
    return set(re.findall(r"--exp_name (\S+)", out))


def record(kind, path, size, remote):
    with open(LOG, "a") as f:
        f.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "kind": kind, "path": path, "size": size, "remote": remote}) + "\n")


def free_originals(api, budget, dry, busy):
    freed = 0
    for r in csv.DictReader(open("output/camus_checkpoints_meta/manifest.csv")):
        if freed >= budget:
            break
        if r["stage"] == "pretrain" or r["local_name"] in busy:
            continue
        d = f"{FT}/{r['local_name']}/checkpoints"
        local = [f for f in glob.glob(d + "/*.ckpt") if os.path.isfile(f) and not os.path.islink(f)]
        if not local:
            continue
        names = [n for n in r["files"].split(";") if n.endswith(".ckpt")]
        info = {p.path: p.size for p in api.get_paths_info(REPO, [f"{r['repo_folder']}/{n}" for n in names], repo_type="model")}
        # a local file is safe if it, or a hard link of it (same inode, e.g. best.ckpt -> epoch=N.ckpt), is in the repo with the same size
        good = {os.stat(f).st_ino for f in local if info.get(f"{r['repo_folder']}/{os.path.basename(f)}") == os.path.getsize(f)}
        ok = all(os.stat(f).st_ino in good for f in local)
        if not ok:
            print(f"  skip {r['local_name']}: not every local file is in the repo with the same size", flush=True); continue
        size = sum(os.path.getsize(f) for f in {os.stat(f).st_ino: f for f in local}.values())
        print(f"  {'[dry] ' if dry else ''}free original {r['local_name']}: {size/1e9:.2f} GB (in repo at {r['repo_folder']})", flush=True)
        if dry:
            freed += size; continue
        for f in glob.glob(d + "/*.ckpt"):
            os.remove(f)
        open(d + "/HF_REMOTE.txt", "w").write(f"{REPO}/{r['repo_folder']}\n")
        record("original_finetune", d, size, r["repo_folder"]); freed += size
    return freed


def finished(exp, busy):
    return (not exp.endswith("_rescaled") and exp not in busy
            and os.path.exists(f"{PT}/{exp}_rescaled/checkpoints/best.ckpt"))


def free_pretrain(api, budget, dry, busy, last):
    freed = 0
    for d in sorted(glob.glob(f"{PT}/*/checkpoints")):
        exp = d.split("/")[-2]
        if freed >= budget or not finished(exp, busy):
            continue
        keep = {os.path.realpath(os.path.join(d, "best.ckpt"))}
        if not last:
            keep.add(os.path.realpath(os.path.join(d, "last.ckpt")))
        files = [d + "/last.ckpt"] if last else sorted(glob.glob(d + "/epoch=*.ckpt"))
        for f in files:
            if not os.path.isfile(f) or os.path.islink(f) or os.path.realpath(f) in keep or freed >= budget:
                continue
            size = os.path.getsize(f); remote = f"{PREFIX}/pretraining/{exp}/{os.path.basename(f)}"
            print(f"  {'[dry] ' if dry else ''}upload+free {exp}/{os.path.basename(f)}: {size/1e9:.2f} GB", flush=True)
            if dry:
                freed += size; continue
            api.create_commit(REPO, [CommitOperationAdd(remote, f)], repo_type="model", commit_message=f"pretraining ckpt {exp}")
            info = api.get_paths_info(REPO, [remote], repo_type="model")
            if not info or info[0].size != size:
                print(f"  !! size mismatch for {remote}, keeping local copy", flush=True); continue
            os.remove(f); record("pretrain_last" if last else "pretrain_epoch", f, size, remote); freed += size
    return freed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--loop", type=int, default=0); ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true", help="act even if the disk is not tight (testing)")
    ap.add_argument("--limit-gb", type=float, default=95); ap.add_argument("--target-gb", type=float, default=85)
    ap.add_argument("--min-free-gb", type=float, default=50)
    a = ap.parse_args()
    api = HfApi()
    while True:
        use = home_gb(); free = shutil.disk_usage(os.path.expanduser("~")).free / 1e9; err = disk_errors()
        tight = a.force or use > a.limit_gb or free < a.min_free_gb  # err is reported only (old lines linger in logs)
        print(f"[{time.strftime('%H:%M:%S')}] home {use:.1f} GB, fs free {free:.0f} GB, disk error: {err or 'none'} -> "
              f"{'FREEING' if tight else 'ok'}", flush=True)
        if tight:
            budget = max((use - a.target_gb) * 1e9, 5e9)
            busy = running_exps()
            got = free_originals(api, budget, a.dry_run, busy)
            if got < budget:
                got += free_pretrain(api, budget - got, a.dry_run, busy, last=False)
            if got < budget:
                got += free_pretrain(api, budget - got, a.dry_run, busy, last=True)
            print(f"  freed {got/1e9:.1f} GB{' (dry run)' if a.dry_run else ''}", flush=True)
        if not a.loop:
            break
        time.sleep(a.loop)


main()
