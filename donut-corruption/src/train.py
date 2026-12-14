import argparse, json, os, random, time
import numpy as np
import torch
from torch.utils.data import DataLoader
from datasets import load_dataset
from transformers import get_cosine_schedule_with_warmup

from donut_utils import *
from corruptions import to_model_res, CorruptionAugment, corrupt_once, TYPES
from metrics import score_one, aggregate
from infer import predict


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def collate(batch):
    return {"pixel_values": torch.stack([b["pixel_values"] for b in batch]),
            "labels": torch.stack([b["labels"] for b in batch])}


def build_val(split, processor):
    """Same for A and B: even index = clean, odd index = fixed-seed mixed corruption."""
    pvs, gts = [], []
    for i in range(len(split)):
        img = to_model_res(split[i]["image"])
        if i % 2 == 1:
            rng = random.Random(f"val-{i}")
            for kind in rng.sample(TYPES, rng.choice([1, 2])):
                img = corrupt_once(img, kind, rng.choice(["mild", "severe"]), rng)
        pvs.append(processor(img, return_tensors="pt").pixel_values.squeeze(0))
        gts.append(json.loads(split[i]["ground_truth"])["gt_parse"])
    return torch.stack(pvs), gts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--corrupt", action="store_true")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--n_train", type=int, default=0, help="0 = all (800)")
    ap.add_argument("--n_val", type=int, default=0, help="0 = all (100)")
    args = ap.parse_args()

    seed_all(args.seed)
    out = f"checkpoints/{args.name}"
    os.makedirs(out, exist_ok=True)

    ds = load_dataset("naver-clova-ix/cord-v2")
    new_tokens = collect_tokens(ds["train"], ds["validation"])     # always from the full splits
    processor, model = load_processor_and_model(new_tokens)
    device = model.device

    train_split, val_split = ds["train"], ds["validation"]
    if args.n_train: train_split = train_split.select(range(args.n_train))
    if args.n_val:   val_split = val_split.select(range(args.n_val))

    augment = CorruptionAugment(p_clean=0.5) if args.corrupt else to_model_res
    train_ds = DonutDataset(train_split, processor, augment=augment)
    g = torch.Generator(); g.manual_seed(args.seed)
    loader = DataLoader(train_ds, batch_size=args.bs, shuffle=True, drop_last=True,
                        num_workers=args.workers, collate_fn=collate, generator=g,
                        persistent_workers=args.workers > 0, pin_memory=True)

    print("building validation set ...")
    val_pv, val_gts = build_val(val_split, processor)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = args.epochs * len(loader)
    sched = get_cosine_schedule_with_warmup(opt, int(0.1 * total_steps), total_steps)
    print(f"run={args.name} corrupt={args.corrupt} train={len(train_ds)} val={len(val_pv)} "
          f"steps/epoch={len(loader)} total_steps={total_steps}")

    hist = {"args": vars(args), "steps": [], "epochs": []}
    best_f1, best_epoch = -1.0, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, ep_losses = time.time(), []
        for batch in loader:
            pv = batch["pixel_values"].to(device, non_blocking=True)
            lb = batch["labels"].to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(pixel_values=pv, labels=lb).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            ep_losses.append(loss.item())
        train_s = time.time() - t0

        t1 = time.time()
        preds, _ = predict(model, processor, val_pv, batch_size=16)
        agg = aggregate([score_one(p, gt) for p, gt in zip(preds, val_gts)])
        eval_s = time.time() - t1

        rec = {"epoch": epoch, "train_loss": float(np.mean(ep_losses)), "train_s": round(train_s, 1),
               "eval_s": round(eval_s, 1), **{k: round(v, 2) for k, v in agg.items()}}
        hist["steps"] += ep_losses
        hist["epochs"].append(rec)
        print(rec, flush=True)

        if agg["micro_f1"] > best_f1:
            best_f1, best_epoch = agg["micro_f1"], epoch
            model.save_pretrained(f"{out}/best")
            processor.save_pretrained(f"{out}/best")
        hist["best_epoch"], hist["best_val_f1"] = best_epoch, best_f1
        hist["peak_mem_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 1)
        json.dump(hist, open(f"{out}/history.json", "w"), indent=1)

    print(f"done. best epoch {best_epoch}, val micro-F1 {best_f1:.2f}, peak GPU mem {hist['peak_mem_gb']} GB")
    if args.n_train:
        per_epoch = hist["epochs"][-1]["train_s"] * 800 / args.n_train
        print(f"projected full-data train time per epoch: {per_epoch/60:.1f} min "
              f"-> {args.epochs and 30 * per_epoch / 3600:.1f} h for 30 epochs (training only)")


if __name__ == "__main__":
    main()
