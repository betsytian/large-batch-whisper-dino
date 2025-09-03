import os

import torch
from torch import nn
from torchaudio.functional import resample
from transformers import WhisperModel, WhisperFeatureExtractor

os.environ['HF_HOME'] = '/pytorch-data/hf-transformers'


class WhisperFeaturizer(nn.Module):
    """Wraps WhisperModel encoder and applies temporal pooling.

    Adds a named Identity module (pre_pool_tap) immediately before pooling so
    that attribution methods (e.g., Grad-CAM) can reliably register hooks
    without scanning internal transformer blocks.
    """

    def __init__(self, model_name, seconds_to_keep=5):
        super().__init__()
        self.model_name = model_name
        self.seconds_to_keep = seconds_to_keep
        self.model = WhisperModel.from_pretrained(f"openai/{model_name}")
        self.pre_pool_tap = nn.Identity()

    def forward(self, audio):
        assert 2 * self.seconds_to_keep < 30, "seconds_to_keep must be < 15"
        first_entries = int(((2 * self.seconds_to_keep) / 30) * 1500)

        # Encode
        enc_out = self.model.encoder(audio).last_hidden_state  # (B, T, D)
        enc_out = enc_out[:, :first_entries]

        # Exposed no-op for hooking
        pre_pool = self.pre_pool_tap(enc_out)  # (B, T_sel, D)

        # Adaptive average pool to fixed seconds_to_keep time steps
        pooled = torch.nn.AdaptiveAvgPool1d(self.seconds_to_keep)(pre_pool.permute(0, 2, 1)).permute(0, 2, 1)
        return pooled


class WhisperPreprocessor(nn.Module):

    def __init__(self, model_name):
        super(WhisperPreprocessor, self).__init__()
        self.preprocessor = WhisperFeatureExtractor.from_pretrained(f"openai/{model_name}")

    def forward(self, waveform, sr):
        target_sr = 32000
        if sr != target_sr:
            waveform = resample(waveform, sr, target_sr)

        # If multi-channel, take the first channel.
        if len(waveform.shape) == 2:
            waveform = waveform[0]

        return self.preprocessor(
            waveform,
            return_tensors="pt",
            sampling_rate=16000  # pretend sampling rate for feature extraction
        ).input_features.squeeze(0)



def get_model(model_name):
    if model_name == "whisper-base":
        return WhisperFeaturizer(model_name)
    else:
        raise ValueError(f"{model_name} is not a valid model name")


def get_preprocessor(model_name):
    if model_name == "whisper-base":
        return WhisperPreprocessor(model_name)
    else:
        raise ValueError(f"{model_name} is not a valid model name")