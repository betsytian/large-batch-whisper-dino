from torch import nn

class MLP(nn.Module):
    def __init__(self, input_dim, dropout):
        super().__init__()
        self.input_dim = input_dim

        self.image_mlp = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, input_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(input_dim, input_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(input_dim, input_dim)
        )
        self.audio_mlp = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, input_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(input_dim, input_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(input_dim, input_dim)
        )

    def forward(self, batch):
        orig_audio, orig_image = batch["audio_cls"], batch["image_cls"]
        audio_delta = self.audio_mlp(orig_audio)
        image_delta = self.image_mlp(orig_image)
        return {
            "audio_cls": orig_audio + audio_delta,
            "image_cls": orig_image + image_delta,
            'audio_delta': audio_delta,
            'image_delta': image_delta
        }


