import json, sys, wandb
path, exp = sys.argv[1], sys.argv[2]
d = json.load(open(path))
run = wandb.init(project="Pix2Repv2-finetuning", name=f"eval_{exp}_test", job_type="evaluation",
                 tags=["evaluation", "CAMUS", "test"],
                 config={"finetuning_exp_name": exp, "split": "test", "model": d["model"],
                         "inference_strategy": d["inference_strategy"], "post_processing": d["post_processing"],
                         "n_images": d["n_slices"]})
pc = d["per_class_global_dice"]
run.summary.update({"test/mean_global_dice": d["mean_global_dice"],
                    "test/dice_LV": pc["label_1"], "test/dice_MYO": pc["label_2"], "test/dice_LA": pc["label_3"]})
tbl = wandb.Table(columns=["image", "dice"], data=[[k, str(v)] for k, v in d["per_patient_dice_scores"].items()])
run.log({"test/per_image_dice": tbl})
art = wandb.Artifact(f"eval-{exp}", type="evaluation"); art.add_file(path); run.log_artifact(art)
print(run.url); run.finish()
