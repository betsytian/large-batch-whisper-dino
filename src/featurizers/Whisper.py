import os

import torch
from torch import nn
from torchaudio.functional import resample
from transformers import WhisperModel, WhisperFeatureExtractor

os.environ['HF_HOME'] = '/datadrive/betsy/pytorch-data/hf-transformers'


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

    def forward(self, audio, include_cls):
        assert self.seconds_to_keep < 30, "seconds_to_keep must be < 30"
        first_entries = int(((self.seconds_to_keep) / 30) * 1500)

        # Encode
        #print(f"audio shape: {audio.shape}")
        enc_out = self.model.encoder(audio).last_hidden_state  # (B, T, D)
        #print(f"enc_out shape: {enc_out.shape}")

        enc_out = enc_out[:, :first_entries]
        
        # Keep the temporal dimension and add frequency dim (1) for compatibility with aligners
        # (B, T, D) -> (B, D, T) -> (B, D, 1, T) to match expected 4D format
        patch_tokens = enc_out.permute(0, 2, 1).unsqueeze(2)  # (B, T, D) -> (B, D, T) -> (B, D, 1, T)

        if include_cls:
            return patch_tokens, None
        else:
            return patch_tokens

        # Adaptive average pool to fixed seconds_to_keep time steps
        # pooled = torch.nn.AdaptiveAvgPool1d(self.seconds_to_keep)(pre_pool.permute(0, 2, 1)).permute(0, 2, 1)

        # if include_cls:
        #     return pooled, None
        # else:
        #     return pooled

class WhisperPreprocessor(nn.Module):

    def __init__(self, model_name):
        super(WhisperPreprocessor, self).__init__()
        self.preprocessor = WhisperFeatureExtractor.from_pretrained(f"openai/{model_name}")

    def forward(self, waveform, sr):
        assert waveform != None, "waveform cannot be None"

        # If multi-channel, take the first channel.
        if len(waveform.shape) == 2:
            waveform = waveform[0]
        
        # Resample to 16kHz if needed (Whisper expects 16kHz)
        target_sr = 16000
        if sr != target_sr:
            waveform = resample(waveform, sr, target_sr)

        return self.preprocessor(
            waveform,
            return_tensors="pt",
            sampling_rate=target_sr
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