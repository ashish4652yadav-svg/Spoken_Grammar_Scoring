"""Checks that the pipeline does what the assignment asks. Usage: python verify.py --data_dir dataset"""
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

import train as T


def ok(msg):
    print("PASS ", msg, flush=True)


def main():
    args = T.get_args()
    args.max_audio_sec, args.device = 6.0, "cpu"  # short clips keep this quick
    df = T.read_split(args.data_dir, "train")

    # 1. every file decodes, including the MP4 files named .wav
    for path in list(df.path) + list(T.read_split(args.data_dir, "test").path):
        x = T.load_audio(path, 2.0)
        assert len(x) == 2 * T.SR and np.isfinite(x).all() and x.dtype == np.float32, path
    ok("all 100 files decode to mono 16 kHz and are truncated to max_audio_sec")

    # 2. split
    tr, va = T.stratified_split(df, args.seed)
    assert not set(tr.id) & set(va.id) and len(tr) + len(va) == len(df)
    assert va.index.is_monotonic_increasing
    ok(f"train/val do not overlap ({len(tr)}/{len(va)}) and val keeps file order")

    # an id can be in both splits with different audio, so transcripts must not be shared by id
    te = T.read_split(args.data_dir, "test")
    shared = sorted(set(df.id) & set(te.id))
    for i in shared:
        pair = pd.concat([df[df.id == i], te[te.id == i]])
        assert not np.array_equal(*[T.load_audio(p, 5.0) for p in pair.path])
        texts = T.add_transcripts(pair, args).transcript.tolist()
        assert texts[0] != texts[1], i
    ok(f"ids in both train and test get separate transcripts: {shared}")

    # 3. augmentation ranges, measured from the output
    x = T.load_audio(df.path[0], 6.0)
    for s in range(200):
        y = T.augment(x, np.random.default_rng(s))
        gain = np.dot(x, y) / np.dot(x, x)
        snr = 10 * np.log10(np.mean((gain * x) ** 2) / np.mean((y - gain * x) ** 2))
        assert -6.1 < 20 * np.log10(gain) < 6.1 and 14.8 < snr < 30.2, (gain, snr)
    ok("gain stays within 6 dB and SNR within 15-30 dB")

    # 4. augmentation randomness: no repeats across workers, reproducible, off for validation
    small = df.iloc[[0, 0, 0, 0]].assign(transcript="he go to school yesterday")  # same clip four times
    tok = AutoTokenizer.from_pretrained(args.text_model)


    def draw(train, workers, epoch=1, seed=0):
        ds = T.GrammarDataset(small, 2.0, train=train, seed=seed)
        ds.set_epoch(epoch)
        return torch.cat([b["wav"] for b in DataLoader(ds, 1, num_workers=workers, collate_fn=T.Collate(tok))])


    w = draw(True, 2)
    assert all(not torch.equal(w[i], w[j]) for i in range(4) for j in range(i))
    assert torch.equal(w, draw(True, 2)) and torch.equal(w, draw(True, 0))
    assert not torch.equal(w, draw(True, 2, epoch=2)) and not torch.equal(w, draw(True, 2, seed=1))
    v = draw(False, 2)
    assert all(torch.equal(v[0], v[i]) for i in range(4))
    ok("2 workers give different draws, same seed repeats exactly, validation has no augmentation")

    # 5. model: freezing, range, gates
    T.set_seed(0)
    model = T.GrammarScorer(args.audio_model, args.text_model, args.d_model, args.dropout)
    model.train()
    assert not any(m.training for e in (model.audio_enc, model.text_enc) for m in e.modules())
    pick = df.iloc[[0, 5, 40]].assign(transcript=["he go", "she have went to the market and buy many thing", "i am"])
    items = [T.GrammarDataset(pick, 6.0)[i] for i in range(3)]
    items[0]["wav"], items[2]["wav"] = items[0]["wav"][:40000], items[2]["wav"][:60000]  # force padding
    collate = T.Collate(tok)
    model.eval()
    with torch.no_grad():
        b = collate(items)
        batch, gates = model(b["wav"], b["wav_len"], b["input_ids"], b["text_mask"], return_gates=True)
        alone = torch.cat([T.forward_batch(model, collate([it]), "cpu") for it in items])
    assert torch.allclose(gates.sum(1), torch.ones(3, args.d_model), atol=1e-5) and gates.shape[1] == 3
    ok("gate weights sum to 1 over the three sources for every dimension")
    assert torch.allclose(batch, alone, atol=1e-3), (batch, alone)
    ok(f"padding has no effect: batched and single scores differ by at most {(batch - alone).abs().max():.1e}")
    assert ((batch > 1) & (batch < 5)).all()
    ok("scores are inside 1-5")

    # 6. four parameter groups
    groups = T.build_param_groups(model, args)
    names = {id(p): n for n, p in model.named_parameters()}
    got = [id(p) for g in groups for p in g["params"]]
    assert len(groups) == 4 and len(got) == len(set(got)) and set(got) == {id(p) for p in model.parameters() if p.requires_grad}
    for g in groups:
        for p in g["params"]:
            n = names[id(p)]
            exempt = "bias" in n or "norm" in n or "scalars" in n
            assert (g["weight_decay"] == 0) == exempt, n
    ok("4 groups, each trainable parameter in exactly one; no decay on biases, LayerNorm or layer scalars")

    # 7. one step changes every trainable tensor and no frozen one; loss falls on a single batch
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    model.train()
    opt = torch.optim.AdamW(groups)
    target, losses = torch.tensor([2.0, 3.0, 4.5]), []
    for step in range(40):
        loss = torch.nn.functional.mse_loss(T.forward_batch(model, b, "cpu"), target)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
        if step == 0:
            for n, p in model.named_parameters():
                assert torch.equal(p, before[n]) != p.requires_grad, n
            ok("after one step all trainable tensors changed and all frozen tensors did not")
    assert losses[-1] < 0.1 * losses[0], losses
    ok(f"can overfit one batch: MSE {losses[0]:.3f} -> {losses[-1]:.3f}")

    # 8. schedule and metrics
    lrs = [T.warmup_cosine(s, 5, 50) for s in range(50)]
    assert lrs[0] > 0 and lrs[4] == 1 and lrs[:5] == sorted(lrs[:5]) and lrs[5:] == sorted(lrs[5:], reverse=True) and lrs[-1] < 0.01
    r, rmse = T.compute_metrics([1, 2, 3, 4], [1, 2, 3, 2])
    assert abs(r - 0.6324555) < 1e-6 and abs(rmse - 1.0) < 1e-9
    ok("warmup then cosine decay; Pearson and RMSE match hand-computed values")
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
