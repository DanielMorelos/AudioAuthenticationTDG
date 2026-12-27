"""Splice localization for a single audio file with the pretrained Siamese CNN.

Usage:
    python src/inference.py --audio file.wav --weights weights/siamese_model.pth
"""
import argparse

import librosa
import matplotlib
import numpy as np

SR = 44100
N_FFT = 2048
HOP_LENGTH_FFT = 2048
STFT_WINDOW_TYPE = "hann"
LOG_POWER_EPSILON = 1e-10
FEATURE_DTYPE = np.float32
WIN_LENGTH_SEC = 1.0
HOP_LENGTH_SEC_EVAL = 0.25
THRESHOLD = 1.1323  # audio-level threshold calibrated on validation data
OUT_DIM = 64


def window_feature(window):
    """Power spectrogram in decibels, z-score normalized per window."""
    stft = librosa.stft(window, n_fft=N_FFT, hop_length=HOP_LENGTH_FFT, window=STFT_WINDOW_TYPE)
    db = (10 * np.log10(np.abs(stft) ** 2 + LOG_POWER_EPSILON)).astype(FEATURE_DTYPE)
    return (db - db.mean()) / (db.std() + 1e-8)


def split_windows(audio):
    win, hop = int(WIN_LENGTH_SEC * SR), int(HOP_LENGTH_SEC_EVAL * SR)
    starts = range(0, len(audio) - win, hop)
    feats = np.stack([window_feature(audio[s:s + win]) for s in starts])
    return feats, np.array(starts) / SR


def load_model(weights_path):
    import torch
    from torch import nn

    class EmbeddingNet(nn.Module):
        def __init__(self, out_dim=OUT_DIM):
            super().__init__()
            self.backbone = nn.Sequential(
                nn.Conv2d(1, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
                nn.MaxPool2d(2, ceil_mode=True), nn.Dropout2d(0.1),
                nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
                nn.MaxPool2d(2, ceil_mode=True), nn.Dropout2d(0.1),
                nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(),
                nn.Dropout2d(0.1),
            )
            self.neck = nn.Sequential(
                nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                nn.Linear(256, 1024), nn.ReLU(), nn.Dropout(0.1),
                nn.Linear(1024, 256), nn.ReLU(), nn.Dropout(0.1),
                nn.Linear(256, out_dim),
            )

        def forward(self, x):
            return nn.functional.normalize(self.neck(self.backbone(x)), p=2, dim=1)

    model = EmbeddingNet()
    checkpoint = torch.load(weights_path, map_location="cpu")
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.eval()


def distance_curve(audio, model, batch_size=32):
    """Euclidean distance between the embeddings of consecutive windows."""
    import torch

    feats, times = split_windows(audio)
    with torch.no_grad():
        embs = torch.cat([model(torch.from_numpy(feats[i:i + batch_size]).unsqueeze(1))
                          for i in range(0, len(feats), batch_size)]).numpy()
    return np.linalg.norm(np.diff(embs, axis=0), axis=1), times[1:]


def plot_result(audio, times, distances, out_path, true_cut=None):
    import matplotlib.pyplot as plt

    peak = int(np.argmax(distances))
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    top.plot(np.arange(len(audio)) / SR, audio, color="black", linewidth=0.4)
    top.set_ylabel("Amplitude")
    bottom.plot(times, distances, color="darkorange", label="Distance between consecutive windows")
    bottom.axhline(THRESHOLD, color="gray", linestyle=":", label=f"Threshold = {THRESHOLD}")
    bottom.scatter(times[peak], distances[peak], color="red", zorder=5,
                   label=f"Highest peak: {times[peak]:.2f} s")
    bottom.set_xlabel("Time (s)")
    bottom.set_ylabel("Distance")
    if true_cut is not None:
        for ax in (top, bottom):
            ax.axvline(true_cut, color="green", linestyle="--", label=f"True cut: {true_cut:.2f} s")
    bottom.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--audio", required=True)
    parser.add_argument("--weights", default="weights/siamese_model.pth")
    parser.add_argument("--out", default="result.png")
    args = parser.parse_args()
    matplotlib.use("Agg")

    audio, _ = librosa.load(args.audio, sr=SR)
    if len(audio) <= int((WIN_LENGTH_SEC + HOP_LENGTH_SEC_EVAL) * SR):
        parser.error("the audio must be longer than 1.25 s")
    distances, times = distance_curve(audio, load_model(args.weights))
    peak = int(np.argmax(distances))
    verdict = "above" if distances[peak] > THRESHOLD else "below"
    print(f"Highest peak at {times[peak]:.2f} s: distance {distances[peak]:.3f}, "
          f"{verdict} the threshold ({THRESHOLD}).")
    plot_result(audio, times, distances, args.out)
    print(f"Figure saved to {args.out}")


if __name__ == "__main__":
    main()
