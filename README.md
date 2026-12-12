# Spoken grammar scoring

Scores spoken English grammar from 1 to 5 using frozen wav2vec 2.0 and BERT encoders, cross-modal attention and three-way gated fusion.

## Run

```
pip install torch transformers soundfile scipy pandas
python verify.py --data_dir dataset
python train.py --data_dir dataset --epochs 5 --num_workers 2
python test.py --split val
python test.py --split test --out preds_test.csv
```

`ffmpeg` must be installed. Everything runs on CPU; a GPU is used if present (`--device cpu` forces CPU).

## Data findings

- 25 of the 100 `.wav` files are MP4/AAC and need ffmpeg to decode.
- The WAV files use sample rates from 8 to 48 kHz and some are stereo. All clips are converted to mono 16 kHz.
- There are no transcripts. They are generated with the wav2vec 2.0 CTC model and cached. CTC was chosen because it does not correct grammar, but it does make spelling mistakes.
- `audio_160` is in both train and test as two different recordings, so transcripts are cached by split and id.
- Labels include half points, and `test.csv` has no labels. `test.py` therefore reports metrics on the validation split and only writes predictions for the test split.

## Choices

- **Score range:** `1 + 4 * sigmoid(x)`, which stays inside 1-5 and always has a gradient.
- **Loss:** `0.5 * L1 + 1.0 * MSE`. MSE matches the RMSE metric; L1 limits the pull of rare extreme scores.
- **Learning rates:** 1e-4 for sequence layers and 1e-3 for layer scalars, gate and head. All of these start from random weights and there are only 14 steps per epoch. With the same seed and 5 epochs on CPU, val RMSE was 0.893 with 1e-4 and 0.908 with 1e-5 for the sequence layers. That is a small gap on 14 clips.
- **Padding:** wav2vec2-base uses group norm over time and no attention mask, so each clip is encoded separately and the features are padded afterwards.
- **Augmentation seed:** (seed, epoch, sample index), so workers never repeat each other and runs are reproducible.

## Limitations

The validation set has 14 clips, so metrics are noisy. The checkpoint is selected on that same set, which makes its score slightly optimistic.

## AI usage

Code written with Claude. Session link or export: ADD LINK HERE
