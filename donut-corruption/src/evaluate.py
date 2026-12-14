import json, os, sys, time
import pandas as pd, torch
from PIL import Image
from datasets import load_dataset
from transformers import DonutProcessor, VisionEncoderDecoderModel

sys.path.insert(0, "src")
from corruptions import TYPES
from metrics import score_one
from infer import predict

LEVELS = ["mild", "severe"]
CONDS = [("clean", "data/test_clean")]
CONDS += [(f"{k}_{l}", f"data/test_corrupted/{k}_{l}") for k in TYPES for l in LEVELS]
CONDS += [("mixed", "data/test_corrupted/mixed")]

test = load_dataset("naver-clova-ix/cord-v2", split="test")
gts = [json.loads(g)["gt_parse"] for g in test["ground_truth"]]   # column access: no image decoding


def load_pv(proc, d):
    files = sorted(os.listdir(d))
    assert len(files) == 100, (d, len(files))
    return torch.stack([proc(Image.open(f"{d}/{f}").convert("RGB"), return_tensors="pt")
                        .pixel_values.squeeze(0) for f in files])


rows, raw_out = [], {}
for name in (sys.argv[1:] or ["modelA", "modelB"]):
    path = f"checkpoints/{name}/best"
    proc = DonutProcessor.from_pretrained(path)
    model = VisionEncoderDecoderModel.from_pretrained(path).to("cuda").eval()
    print(f"[{name}] image size {model.config.encoder.image_size} | processor {proc.image_processor.size} "
          f"| align_long_axis {proc.image_processor.do_align_long_axis} | vocab {len(proc.tokenizer)}", flush=True)
    raw_out[name] = {}
    for cond, d in CONDS:
        t = time.time()
        pv = load_pv(proc, d)
        preds, raws = predict(model, proc, pv, batch_size=16)
        raw_out[name][cond] = raws
        for i, (p, g) in enumerate(zip(preds, gts)):
            rows.append({"model": name, "condition": cond, "idx": i, **score_one(p, g)})
        f1 = sum(r["f1"] for r in rows if r["model"] == name and r["condition"] == cond) / 100
        print(f"[{name}] {cond:18s} mean F1 {100*f1:5.1f}  ({time.time()-t:.0f}s)", flush=True)
    del model; torch.cuda.empty_cache()

os.makedirs("results", exist_ok=True)
pd.DataFrame(rows).to_csv("results/per_sample.csv", index=False)
json.dump(raw_out, open("results/raw_predictions.json", "w"))
print("saved results/per_sample.csv and results/raw_predictions.json")
