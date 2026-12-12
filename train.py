"""Spoken grammar scoring: frozen wav2vec 2.0 + frozen BERT, cross-modal attention, gated fusion.

Usage: python train.py --data_dir dataset --epochs 5 --num_workers 2
"""
import argparse
import math
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.signal import resample_poly
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence, pad_sequence
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer, Wav2Vec2ForCTC, Wav2Vec2Model, Wav2Vec2Processor
from transformers.utils import logging as hf_logging

hf_logging.set_verbosity_error()
SR = 16000


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default="dataset")
    p.add_argument("--ckpt", default="checkpoint.pt")
    p.add_argument("--audio_model", default="facebook/wav2vec2-base-960h")
    p.add_argument("--text_model", default="bert-base-uncased")
    p.add_argument("--max_audio_sec", type=float, default=30.0)
    p.add_argument("--d_model", type=int, default=256)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--num_workers", type=int, default=2)
    # MSE is the main term because RMSE is a reported metric. L1 is a smaller robust term:
    # it limits the pull of the few extreme scores and noisy half-point labels.
    p.add_argument("--w_l1", type=float, default=0.5)
    p.add_argument("--w_mse", type=float, default=1.0)
    # These layers start from random weights and get only 14 steps per epoch, so 1e-5 learns slowly.
    # Same seed, 5 epochs on CPU: val RMSE 0.893 with 1e-4, 0.908 with 1e-5.
    p.add_argument("--lr_seq", type=float, default=1e-4)
    p.add_argument("--lr_head", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--warmup_frac", type=float, default=0.1)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ---------------------------------------------------------------- data
def load_audio(path, max_sec):
    """First max_sec seconds as mono 16 kHz float32.

    Many clips are not 16 kHz, some are stereo, and some '.wav' files are really MP4/AAC,
    which libsndfile cannot read, so those go through ffmpeg.
    """
    try:
        with sf.SoundFile(str(path)) as f:
            sr = f.samplerate
            x = f.read(frames=int(max_sec * sr), dtype="float32", always_2d=True).mean(axis=1)
        if sr != SR:
            g = math.gcd(sr, SR)
            x = resample_poly(x, SR // g, sr // g)
    except sf.LibsndfileError:
        cmd = ["ffmpeg", "-v", "error", "-i", str(path), "-t", str(max_sec),
               "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"]
        x = np.frombuffer(subprocess.run(cmd, capture_output=True, check=True).stdout, dtype=np.float32)
    x = np.array(x[: int(max_sec * SR)], dtype=np.float32)
    if len(x) < SR // 10:
        raise ValueError(f"{path}: no usable audio")
    return x


def augment(x, rng):
    """Random gain in [-6, 6] dB, then Gaussian noise at a random SNR in [15, 30] dB."""
    x = x * 10 ** (rng.uniform(-6, 6) / 20)
    snr_db = rng.uniform(15, 30)
    noise_power = np.mean(x ** 2) / 10 ** (snr_db / 10)
    return (x + rng.normal(0, math.sqrt(noise_power), len(x))).astype(np.float32)


def normalize(x):
    """Zero mean, unit variance: the input scaling this wav2vec 2.0 checkpoint was trained with."""
    return (x - x.mean()) / math.sqrt(x.var() + 1e-7)


class GrammarDataset(Dataset):
    """df needs columns: id, path, transcript, label (NaN if unknown)."""

    def __init__(self, df, max_audio_sec, train=False, seed=0):
        self.df = df.reset_index(drop=True)
        self.max_audio_sec, self.train, self.seed = max_audio_sec, train, seed
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        x = load_audio(row.path, self.max_audio_sec)
        if self.train:
            # Seeded by (seed, epoch, sample): workers cannot repeat each other's draws, and the
            # result is the same for any number of workers.
            x = augment(x, np.random.default_rng([self.seed, self.epoch, i]))
        return {"id": row.id, "wav": torch.from_numpy(normalize(x)),
                "text": row.transcript, "label": float(row.label)}


class Collate:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, batch):
        tok = self.tokenizer([b["text"] for b in batch], padding=True, truncation=True,
                             max_length=512, return_tensors="pt")
        return {"ids": [b["id"] for b in batch],
                "wav": pad_sequence([b["wav"] for b in batch], batch_first=True),
                "wav_len": torch.tensor([len(b["wav"]) for b in batch]),
                "input_ids": tok["input_ids"], "text_mask": tok["attention_mask"].bool(),
                "label": torch.tensor([b["label"] for b in batch], dtype=torch.float32)}


def read_split(data_dir, split):
    """Rows in original CSV order. Labels are NaN when the CSV has none."""
    root = Path(data_dir)
    df = pd.read_csv(root / "csvs" / f"{split}.csv").rename(columns={"filename": "id"})
    if "label" not in df:
        df["label"] = np.nan
    df["path"] = [str(root / "audios" / split / f"{i}.wav") for i in df["id"]]
    return df


@torch.no_grad()
def add_transcripts(df, args):
    """The dataset has no transcripts, so make them with the CTC version of the audio encoder.

    CTC writes what it hears. Whisper-style models tend to fix grammar, which would hide the
    errors being scored. Results are cached on disk.
    """
    if "transcript" in df:
        return df.assign(transcript=df["transcript"].fillna(""))
    name = f"transcripts_{args.audio_model.split('/')[-1]}_{args.max_audio_sec:g}s.csv"
    cache_path = Path(args.data_dir) / name
    cache = {}
    if cache_path.exists():
        cache = dict(pd.read_csv(cache_path, keep_default_na=False).values)
    # Key by split/id: audio_160 is in both train and test, as two different recordings.
    df = df.assign(key=[f"{Path(p).parent.name}/{i}" for p, i in zip(df["path"], df["id"])])
    todo = df[~df["key"].isin(cache)]
    if len(todo):
        print(f"Transcribing {len(todo)} clips (once, cached in {cache_path})", flush=True)
        proc = Wav2Vec2Processor.from_pretrained(args.audio_model)
        asr = Wav2Vec2ForCTC.from_pretrained(args.audio_model).to(args.device).eval()
        for n, row in enumerate(todo.itertuples(), 1):
            x = torch.from_numpy(normalize(load_audio(row.path, args.max_audio_sec)))
            pred = asr(x[None].to(args.device)).logits.argmax(-1)
            cache[row.key] = proc.batch_decode(pred)[0].lower()
            if n % 10 == 0 or n == len(todo):
                print(f"  {n}/{len(todo)}", flush=True)
        pd.DataFrame(list(cache.items()), columns=["key", "transcript"]).to_csv(cache_path, index=False)
    return df.assign(transcript=df["key"].map(cache))


def stratified_split(df, seed, k=5):
    """One random clip of every k in label order goes to validation, so both sides cover the score range."""
    rng = np.random.default_rng(seed)
    order = df["label"].to_numpy().argsort(kind="stable")
    val = sorted(int(rng.choice(order[i:i + k])) for i in range(0, len(order), k))
    return df.drop(index=df.index[val]), df.iloc[val]


# ---------------------------------------------------------------- model
# Masks are True for real positions. PyTorch's key_padding_mask is True for padding, hence ~mask.
def length_mask(lengths, max_len):
    return torch.arange(max_len, device=lengths.device)[None] < lengths[:, None]


def masked_mean(x, mask):
    m = mask.unsqueeze(-1).to(x.dtype)
    return (x * m).sum(1) / m.sum(1).clamp(min=1)


def masked_max(x, mask):
    return x.masked_fill(~mask.unsqueeze(-1), float("-inf")).max(1).values


class LayerMix(nn.Module):
    """Softmax-weighted sum of hidden layers, one scalar per layer. Input (B, L, T, D)."""

    def __init__(self, n_layers):
        super().__init__()
        self.scalars = nn.Parameter(torch.zeros(n_layers))

    def forward(self, h):
        return torch.einsum("l,bltd->btd", self.scalars.softmax(0), h)


class AttentionPool(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.score = nn.Linear(d, 1)

    def forward(self, x, mask):
        s = self.score(x).squeeze(-1).masked_fill(~mask, float("-inf"))
        return (s.softmax(1).unsqueeze(-1) * x).sum(1)


class GatedFusion(nn.Module):
    """One gate logit per source and per dimension, softmax across the sources."""

    def __init__(self, d, n_sources=3):
        super().__init__()
        self.n, self.d = n_sources, d
        self.gate = nn.Linear(n_sources * d, n_sources * d)

    def forward(self, *sources):
        weights = self.gate(torch.cat(sources, -1)).view(-1, self.n, self.d).softmax(1)
        return (weights * torch.stack(sources, 1)).sum(1), weights


class GrammarScorer(nn.Module):
    def __init__(self, audio_model, text_model, d=256, dropout=0.1, init_score=3.0):
        super().__init__()
        self.audio_enc = Wav2Vec2Model.from_pretrained(audio_model)
        self.text_enc = AutoModel.from_pretrained(text_model)
        for enc in (self.audio_enc, self.text_enc):
            enc.requires_grad_(False)
        ac, tc = self.audio_enc.config, self.text_enc.config

        # 1. audio stream
        self.audio_mix = LayerMix(ac.num_hidden_layers + 1)
        self.audio_proj = nn.Linear(ac.hidden_size, d)
        self.audio_layer = nn.TransformerEncoderLayer(d, 4, 4 * d, dropout, batch_first=True)
        self.audio_pool = AttentionPool(d)
        # 2. text stream
        self.text_mix = LayerMix(tc.num_hidden_layers + 1)
        self.text_proj = nn.Linear(tc.hidden_size, d)
        self.gru = nn.GRU(d, d // 2, batch_first=True, bidirectional=True)
        self.text_out = nn.Linear(2 * d, d)
        # 3. cross-modal attention
        self.cross = nn.MultiheadAttention(d, 4, dropout=dropout, batch_first=True)
        self.cross_norm = nn.LayerNorm(d)
        # 4. fusion and 5. head
        self.fusion = GatedFusion(d)
        self.head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Dropout(dropout), nn.Linear(d, 1))
        # Start predictions near the mean training score.
        p = (init_score - 1) / 4
        nn.init.constant_(self.head[-1].bias, math.log(p / (1 - p)))

    def train(self, mode=True):
        """Keep frozen encoders in eval mode, else their dropout, LayerDrop and SpecAugment turn on."""
        super().train(mode)
        self.audio_enc.eval()
        self.text_enc.eval()
        return self

    @torch.no_grad()
    def encode_audio(self, wav, wav_len):
        """One clip at a time. This checkpoint uses group norm over time and takes no attention mask,
        so padding inside a batch would change the features of shorter clips."""
        feats = []
        for x, n in zip(wav, wav_len.tolist()):
            hs = self.audio_enc(x[None, :n], output_hidden_states=True).hidden_states
            feats.append(torch.cat(hs).transpose(0, 1))  # (T, L, D)
        lengths = torch.tensor([len(f) for f in feats], device=wav.device)
        return pad_sequence(feats, batch_first=True).transpose(1, 2), lengths  # (B, L, T, D)

    @torch.no_grad()
    def encode_text(self, input_ids, mask):
        hs = self.text_enc(input_ids=input_ids, attention_mask=mask.long(),
                           output_hidden_states=True).hidden_states
        return torch.stack(hs, 1)

    def forward(self, wav, wav_len, input_ids, text_mask, return_gates=False):
        # 1. audio: layer mix -> project -> Transformer layer -> attention pooling
        h, frame_len = self.encode_audio(wav, wav_len)
        audio_mask = length_mask(frame_len, h.size(2))
        audio_seq = self.audio_layer(self.audio_proj(self.audio_mix(h)), src_key_padding_mask=~audio_mask)
        a = self.audio_pool(audio_seq, audio_mask)

        # 2. text: layer mix -> project -> packed BiGRU -> mean and max pooling
        x = self.text_proj(self.text_mix(self.encode_text(input_ids, text_mask)))
        packed = pack_padded_sequence(x, text_mask.sum(1).cpu(), batch_first=True, enforce_sorted=False)
        text_seq, _ = pad_packed_sequence(self.gru(packed)[0], batch_first=True, total_length=x.size(1))
        t = self.text_out(torch.cat([masked_mean(text_seq, text_mask), masked_max(text_seq, text_mask)], -1))

        # 3. cross-modal attention: text queries, audio keys and values
        att, _ = self.cross(text_seq, audio_seq, audio_seq, key_padding_mask=~audio_mask, need_weights=False)
        c = masked_mean(self.cross_norm(text_seq + att), text_mask)

        # 4. and 5. Scaled sigmoid keeps scores inside 1-5 and, unlike clamping, always has a gradient.
        fused, gates = self.fusion(a, t, c)
        score = 1 + 4 * torch.sigmoid(self.head(fused).squeeze(-1))
        return (score, gates) if return_gates else score


# ---------------------------------------------------------------- optimisation and metrics
HIGH_LR = ("audio_mix.", "text_mix.", "fusion.", "head.")


def build_param_groups(model, args):
    norm_params = {id(p) for m in model.modules() if isinstance(m, nn.LayerNorm) for p in m.parameters()}
    groups = {(part, wd): [] for part in ("sequence", "scalars+gate+head") for wd in (True, False)}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        leaf = name.split(".")[-1]
        # "bias" in leaf also catches GRU names such as bias_l0_reverse
        no_decay = "bias" in leaf or leaf == "scalars" or id(p) in norm_params
        part = "scalars+gate+head" if name.startswith(HIGH_LR) else "sequence"
        groups[(part, not no_decay)].append(p)
    return [{"name": f"{part} / {'decay' if wd else 'no decay'}", "params": ps,
             "lr": args.lr_seq if part == "sequence" else args.lr_head,
             "weight_decay": args.weight_decay if wd else 0.0}
            for (part, wd), ps in groups.items()]


def warmup_cosine(step, warmup, total):
    if step < warmup:
        return (step + 1) / warmup
    return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))


def compute_metrics(y, p):
    """Pearson and RMSE over the full set of predictions (not an average of batch values)."""
    y, p = np.asarray(y, dtype=np.float64), np.asarray(p, dtype=np.float64)
    r = float(np.corrcoef(y, p)[0, 1]) if y.std() > 0 and p.std() > 0 else float("nan")
    return r, float(np.sqrt(np.mean((y - p) ** 2)))


def forward_batch(model, b, device):
    return model(b["wav"].to(device), b["wav_len"], b["input_ids"].to(device), b["text_mask"].to(device))


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    ids, y, p = [], [], []
    for b in loader:
        p += forward_batch(model, b, device).cpu().tolist()
        y += b["label"].tolist()
        ids += b["ids"]
    return ids, y, p


def main():
    args = get_args()
    set_seed(args.seed)
    print(f"device={args.device}")

    df = add_transcripts(read_split(args.data_dir, "train"), args)
    train_df, val_df = stratified_split(df, args.seed)
    print(f"train clips={len(train_df)}  val clips={len(val_df)}")
    _, base_rmse = compute_metrics(val_df.label, np.full(len(val_df), train_df.label.mean()))
    print(f"baseline (always predict the train mean): val RMSE={base_rmse:.4f}")

    collate = Collate(AutoTokenizer.from_pretrained(args.text_model))
    train_ds = GrammarDataset(train_df, args.max_audio_sec, train=True, seed=args.seed)
    val_ds = GrammarDataset(val_df, args.max_audio_sec)
    train_dl = DataLoader(train_ds, args.batch_size, shuffle=True, num_workers=args.num_workers,
                          collate_fn=collate, generator=torch.Generator().manual_seed(args.seed))
    val_dl = DataLoader(val_ds, args.batch_size, num_workers=args.num_workers, collate_fn=collate)

    set_seed(args.seed)  # same initial weights whether or not transcripts were cached
    model = GrammarScorer(args.audio_model, args.text_model, args.d_model, args.dropout,
                          init_score=float(train_df.label.mean())).to(args.device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_all, n_train = sum(p.numel() for p in model.parameters()), sum(p.numel() for p in trainable)
    print(f"frozen params={n_all - n_train:,}  trainable params={n_train:,}")

    groups = build_param_groups(model, args)
    print("parameter groups:")
    for g in groups:
        print(f"  {g['name']:<30} lr={g['lr']:.0e}  weight_decay={g['weight_decay']}  "
              f"params={sum(p.numel() for p in g['params']):,}")
    opt = torch.optim.AdamW(groups)
    total = args.epochs * len(train_dl)
    warmup = max(1, int(args.warmup_frac * total))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: warmup_cosine(s, warmup, total))

    best = float("inf")
    for epoch in range(1, args.epochs + 1):
        train_ds.set_epoch(epoch)  # workers are recreated each epoch, so they see this value
        model.train()
        t0, seen, sums, norms = time.time(), 0, np.zeros(3), []
        for step, b in enumerate(train_dl, 1):
            y = b["label"].to(args.device)
            pred = forward_batch(model, b, args.device)
            l1, mse = F.l1_loss(pred, y), F.mse_loss(pred, y)
            loss = args.w_l1 * l1 + args.w_mse * mse
            opt.zero_grad()
            loss.backward()
            norms.append(nn.utils.clip_grad_norm_(trainable, args.max_grad_norm).item())  # norm before clipping
            opt.step()
            sched.step()
            sums += np.array([loss.item(), l1.item(), mse.item()]) * len(y)
            seen += len(y)
            print(f"  epoch {epoch} step {step}/{len(train_dl)} loss={loss.item():.4f}", flush=True)
        _, y_val, p_val = predict(model, val_dl, args.device)
        r, rmse = compute_metrics(y_val, p_val)
        tot, l1, mse = sums / seen
        print(f"epoch {epoch}/{args.epochs}  total={tot:.4f}  l1={l1:.4f}  mse={mse:.4f}  "
              f"grad_norm={np.mean(norms):.3f}  val_pearson={r:.4f}  val_rmse={rmse:.4f}  "
              f"({time.time() - t0:.0f}s)", flush=True)
        if rmse < best:
            best = rmse
            frozen = ("audio_enc.", "text_enc.")
            state = {k: v.cpu() for k, v in model.state_dict().items() if not k.startswith(frozen)}
            torch.save({"model": state, "args": vars(args), "val_ids": val_df["id"].tolist(),
                        "epoch": epoch, "val_pearson": r, "val_rmse": rmse}, args.ckpt)
            print(f"  saved {args.ckpt}")


if __name__ == "__main__":
    main()
