"""Pull a finetune run's weights back from the HF repo into its checkpoint folder.
usage: python3 hf_restore.py <run_name> [<run_name> ...]    (e.g. finetune_CAMUS_100pct_finetune_ep27rescaled)"""
import os, sys
from huggingface_hub import hf_hub_download
REPO = "truongvu2710/pix2repv2-camus-checkpoints"
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
for run in sys.argv[1:]:
    d = f"{ROOT}/output/lightning_logs/finetuning/cardiac/{run}/checkpoints"
    os.makedirs(d, exist_ok=True)
    p = hf_hub_download(REPO, f"session2/finetuning/{run}/best.ckpt", repo_type="model", local_dir=f"{ROOT}/output/hf_tmp")
    os.replace(p, f"{d}/best.ckpt")
    print("restored", run, "->", f"{d}/best.ckpt")
