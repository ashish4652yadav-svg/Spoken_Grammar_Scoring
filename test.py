"""Inference: load the checkpoint, print Pearson and RMSE, write preds.csv in original file order.

Usage: python test.py --split val     (held-out labelled clips, same metrics as train.py)
       python test.py --split test    (unlabelled clips: predictions only)
"""
import argparse

import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from train import Collate, GrammarDataset, GrammarScorer, add_transcripts, compute_metrics, predict, read_split


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="checkpoint.pt")
    p.add_argument("--data_dir", default="dataset")
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--out", default="preds.csv")
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    cli = p.parse_args()

    ckpt = torch.load(cli.ckpt, map_location="cpu", weights_only=True)
    args = argparse.Namespace(**{**ckpt["args"], "data_dir": cli.data_dir, "device": cli.device})

    df = read_split(cli.data_dir, "train" if cli.split == "val" else "test")
    if cli.split == "val":
        df = df[df["id"].isin(ckpt["val_ids"])]
    df = add_transcripts(df, args)

    model = GrammarScorer(args.audio_model, args.text_model, args.d_model, args.dropout)
    missing, unexpected = model.load_state_dict(ckpt["model"], strict=False)
    # only the frozen encoders, which come from the pretrained weights, may be missing
    assert not unexpected and all(k.startswith(("audio_enc.", "text_enc.")) for k in missing)
    model.to(cli.device)

    loader = DataLoader(GrammarDataset(df, args.max_audio_sec), cli.batch_size, shuffle=False,
                        num_workers=cli.num_workers, collate_fn=Collate(AutoTokenizer.from_pretrained(args.text_model)))
    ids, y, pred = predict(model, loader, cli.device)
    assert ids == df["id"].tolist()

    print(f"checkpoint epoch={ckpt['epoch']}  split={cli.split}  clips={len(ids)}")
    if df["label"].notna().all():
        r, rmse = compute_metrics(y, pred)
        print(f"pearson={r:.4f}  rmse={rmse:.4f}")
    else:
        print("no labels in this split, so no metrics")
    pd.DataFrame({"id": ids, "true_score": y, "pred_score": pred}).to_csv(cli.out, index=False)
    print(f"wrote {cli.out}")


if __name__ == "__main__":
    main()
