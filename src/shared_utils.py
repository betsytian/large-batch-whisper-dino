import os

import numpy as np
import resource
import torch
import torch.nn as nn
import torchaudio
from torch.utils.data import Dataset, DataLoader
from torchaudio.functional import resample
from tqdm import tqdm
from glob import glob
import pandas as pd
import os

def random_roll(waveform):
    tensor_length = waveform.size(0)
    shift_amount = torch.randint(0, tensor_length, (1,)).item()
    return torch.roll(waveform, shifts=shift_amount, dims=0)


def prep_waveform(waveform,
                  obs_sr,
                  target_length,
                  spec_mel_bins,
                  spec_mean,
                  spec_std,
                  sample_rate,
                  audio_aug,
                  spec_type,
                  use_random_roll=True
                  ):
    if obs_sr != sample_rate:
        waveform = resample(waveform, obs_sr, sample_rate)

    waveform = waveform[0]

    original_length = waveform.shape[0]
    target_samples = int(target_length * sample_rate)

    padding = target_samples - original_length

    if padding > 0:
        p = torch.nn.ZeroPad2d((0, padding))
        waveform = p(waveform)
    else:
        start = 0
        end = start + target_samples
        waveform = waveform[start:end]

    if audio_aug:
        import torchaudio_augmentations as AA
        from torchvision.transforms import RandomApply, Compose

        transform = Compose([
            random_roll if use_random_roll else lambda x:x,
            RandomApply([AA.PolarityInversion()], p=0.5),
            RandomApply([AA.Noise(min_snr=0.001, max_snr=0.005)], p=0.2),
            RandomApply([AA.Gain()], p=0.2),
            RandomApply([AA.HighLowPass(sample_rate=sample_rate)], p=0.2),
            # RandomApply([AA.PitchShift(n_samples=waveform.shape[-1], sample_rate=sample_rate)], p=0.2),
            RandomApply([AA.Reverb(sample_rate=sample_rate)], p=0.2)
        ])
        waveform = transform(waveform.unsqueeze(0)).squeeze(0)
        pitch_shift = int(torch.randint(low=-15, high=15, size=()))
    else:
        pitch_shift = 0

    if spec_type == "mel":
        spectrogram = torchaudio.compliance.kaldi.fbank(
            waveform.unsqueeze(0) - waveform.mean(),
            htk_compat=True,
            sample_frequency=sample_rate,
            use_energy=False,
            window_type='hanning',
            num_mel_bins=spec_mel_bins,
            dither=0.0,
            frame_shift=10)
        spectrogram = ((spectrogram - spec_mean) / spec_std).unsqueeze(0)
        return spectrogram
    elif spec_type == "tf":
        spectrogram = torch.stft(
            waveform,
            n_fft=1024,
            hop_length=512,
            win_length=1024,
            return_complex=True,
            window=torch.hann_window(1024))
        spectrogram = torch.abs(spectrogram)
        spectrogram = torch.log(spectrogram + 1e-9).permute(1, 0)
        spectrogram = spectrogram[:, (50 + pitch_shift):(250 + pitch_shift)]
        spectrogram = spectrogram - (-4)
        spectrogram /= 4
        return spectrogram.unsqueeze(0)
    else:
        raise ValueError(f"Unknown spec type {spec_type}")



class LinearAdapter(nn.Module):
    def __init__(self, input_dim, output_dim, dropout):
        super().__init__()
        self.model = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Dropout(p=dropout),
            nn.Linear(input_dim, output_dim),
        )

    def forward(self, x):
        return self.model(x)


class MLPAdapter(nn.Module):
    def __init__(self, input_dim, output_dim, dropout):
        super().__init__()
        self.model = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Dropout(dropout),
            nn.Linear(input_dim, output_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(output_dim, output_dim),
        )

    def forward(self, x):
        return self.model(x)


class SelfAttentionAdapter(nn.Module):
    def __init__(self, input_dim, output_dim, dropout, num_heads=8, use_cls_token=True):
        super().__init__()
        assert input_dim == output_dim, f"Input dim ({input_dim}) must equal output dim ({output_dim}) for SelfAttentionAdapter"
        self.use_cls_token = use_cls_token
        self.norm = nn.LayerNorm(input_dim)
        self.dropout = nn.Dropout(dropout)
        self.self_attention = nn.MultiheadAttention(
            embed_dim=input_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        
        # Small MLP after self-attention
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, input_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        
        # CLS token parameter
        if self.use_cls_token:
            self.cls_token = nn.Parameter(torch.randn(1, 1, input_dim))

    def forward(self, x):
        assert x.dim() == 3       
        x = self.norm(x)
        x = self.dropout(x)
        
        if self.use_cls_token:
            # Expand CLS token to match batch size
            batch_size = x.shape[0]
            cls_tokens = self.cls_token.expand(batch_size, -1, -1)
            # Prepend CLS token to sequence
            x = torch.cat([cls_tokens, x], dim=1)
        
        attn_output, _ = self.self_attention(x, x, x)
        x = attn_output
        
        if self.use_cls_token:
            # Return only the CLS token (first token)
            return  self.mlp(x[:, :1, :])  # Shape: (batch_size, 1, dim)
        else:
            return  self.mlp(x)


def get_adapter(encoder_type, input_dim, output_dim, dropout):
    if encoder_type == "linear":
        return LinearAdapter(input_dim, output_dim, dropout)
    elif encoder_type == "mlp":
        return MLPAdapter(input_dim, output_dim, dropout)
    elif encoder_type == "sa":
        return SelfAttentionAdapter(input_dim, output_dim, dropout)
    else:
        raise ValueError(f"Unknown encoder type: {encoder_type}")



class TorchPCA(object):
    def __init__(self, n_components):
        self.n_components = n_components

    def fit(self, X):
        self.mean_ = X.mean(dim=0)
        unbiased = X - self.mean_.unsqueeze(0)
        U, S, V = torch.pca_lowrank(unbiased, q=self.n_components, center=False, niter=4)
        self.components_ = V.T
        self.singular_values_ = S
        return self

    def transform(self, X):
        t0 = X - self.mean_.unsqueeze(0)
        projected = t0 @ self.components_.T
        return projected


class RepeatDataset(Dataset):
    def __init__(self, dataset, k):
        self.dataset = dataset
        self.k = k
        self.total_len = len(dataset) * k

    def __len__(self):
        return self.total_len

    def __getitem__(self, index):
        original_index = index % len(self.dataset)
        return self.dataset[original_index]



def _save_annotation(annotation, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if isinstance(annotation, torch.Tensor) or isinstance(annotation, np.ndarray):
        np.savez_compressed(path, annotation=annotation)
    elif isinstance(annotation, dict):
        np.savez_compressed(path, **annotation)
    else:
        print(f"Cannot save type {type(annotation)} to {path}")

def save_annotations(df, path_col, data_col):
    df.p_apply(lambda row: _save_annotation(row[data_col], row[path_col]), axis=1)

def init_parallel_pandas():
    from parallel_pandas import ParallelPandas
    ParallelPandas.initialize(n_cpu=96, split_factor=2, disable_pr_bar=False)