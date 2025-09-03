import os
from os.path import join

import pytorch_lightning as pl
import torch
import torch.nn.functional as F
from peft import get_peft_model, LoraConfig
from pytorch_lightning.callbacks import BasePredictionWriter # added BasePredictionWriter

from aggregators import get_aggregator
from aligners import get_aligner
from constants import *
from shared import get_image_featurizer, get_audio_featurizer
from torch import nn
from shared_utils import get_adapter

torch.multiprocessing.set_sharing_strategy('file_system')

class LitAVAligner(nn.Module):
    def __init__(self,
                 code_dim,
                 image_model_type,
                 image_model_token_type,
                 image_aligner_type,
                 image_pool_width,
                 audio_model_type,
                 audio_aligner_type,
                 audio_pool_width,
                 audio_lora,
                 audio_lora_rank,
                 image_lora,
                 image_lora_rank,
                 loss_type,
                 finetune_image_model,
                 finetune_audio_model,
                 output_root
                 ):
        super().__init__()
        self.code_dim = code_dim
        self.image_model_type = image_model_type
        self.image_model_token_type = image_model_token_type
        self.image_aligner_type = image_aligner_type
        self.image_pool_width = image_pool_width
        self.audio_model_type = audio_model_type
        self.audio_aligner_type = audio_aligner_type
        self.audio_pool_width = audio_pool_width
        self.loss_type = loss_type
        self.finetune_image_model = finetune_image_model
        self.finetune_audio_model = finetune_audio_model
        self.output_root = output_root
        self.audio_lora = audio_lora
        self.audio_lora_rank = audio_lora_rank
        self.image_lora = image_lora
        self.image_lora_rank = image_lora_rank

        if self.audio_model_type in {"audiomae", "audiomae-finetuned", "cavmae", "cavmae-mixed", "imagebind"}:
            self.audio_input = "spec"
        elif self.audio_model_type == "davenet":
            self.audio_input = "davenet_spec"
        elif self.audio_model_type == "fnac":
            self.audio_input = "fnac_spec"
        else:
            self.audio_input = "audio"

        extra_model_args = dict(output_root=output_root)

        self.image_model, _, self.image_feat_dim = get_image_featurizer(
            image_model_type, token_type=self.image_model_token_type, **extra_model_args)

        self.image_model.eval()
        if not self.finetune_image_model:
            for param in self.image_model.parameters():
                param.requires_grad = False

        if image_model_type in {"cavmae", "cavmae-mixed", "imagebind", "fnac"}:
            extra_model_args["model"] = self.image_model.model

        self.audio_model, self.audio_feat_dim = get_audio_featurizer(audio_model_type, **extra_model_args)
        self.audio_model.eval()
        if not self.finetune_audio_model:
            for param in self.audio_model.parameters():
                param.requires_grad = False

        if self.image_lora:
            if self.image_model_type in {"sam", "dino8", "dinov2", "cavmae", "cavmae-mixed"}:
                target_modules = ["qkv"]
            elif self.image_model_type == "clip":
                target_modules = ["out_proj"]
            elif self.image_model_type == "imagebind":
                target_modules = ["out_proj", "fc1", "fc2"]
            else:
                target_modules = ["q", "k", "v"]

            peft_config = LoraConfig(
                target_modules=target_modules,
                inference_mode=False,
                r=image_lora_rank,
                lora_alpha=32,
                lora_dropout=0.1
            )
            self.image_model = get_peft_model(self.image_model, peft_config)
            self.image_model.print_trainable_parameters()

        if self.audio_lora:
            if self.audio_model_type == "hubert" or self.audio_model_type == "whisper":
                target_modules = ["q_proj", "k_proj", "v_proj"]
            else:
                target_modules = ["q", "k", "v"]

            peft_config = LoraConfig(
                inference_mode=False,
                target_modules=target_modules,
                r=audio_lora_rank,
                lora_alpha=32,
                lora_dropout=0.1
            )
            self.audio_model = get_peft_model(self.audio_model, peft_config)
            if self.audio_model_type == "whisper":
                for param in self.audio_model.model.parameters():
                    param.requires_grad = False 
            self.audio_model.print_trainable_parameters()

        shared_aligner_args = dict(out_dim=self.code_dim)

        self.audio_aligner = get_aligner(
            self.audio_aligner_type, self.audio_feat_dim, **shared_aligner_args)
        self.image_aligner = get_aligner(
            self.image_aligner_type, self.image_feat_dim, **shared_aligner_args)

        self.audio_cls = torch.nn.Parameter(torch.randn(self.audio_feat_dim))

    def set_full_train(self, full_train):
        self.full_train = full_train

    def prep_feats(self, feats, is_audio):
        if not is_audio and self.training and self.image_pool_width > 1:
            feats = torch.nn.AvgPool2d(self.image_pool_width)(feats)

        if is_audio and self.training and self.audio_pool_width > 1:
            feats = torch.nn.AvgPool2d((1, self.audio_pool_width))(feats)

        return feats

    def forward_audio(self, batch):
        audio = batch[self.audio_input]

        if self.full_train:
            audio_feats, audio_cls = self.audio_model(audio, include_cls=True)
        else:
            with torch.no_grad():
                audio_feats, audio_cls = self.audio_model(audio, include_cls=True)

        assert audio_cls is None
        audio_cls = torch.broadcast_to(self.audio_cls.unsqueeze(0), (audio_feats.shape[0], audio_feats.shape[1]))

        aligned_audio_feats, aligned_audio_cls = self.audio_aligner(audio_feats, audio_cls)

        aligned_audio_feats = self.prep_feats(aligned_audio_feats, is_audio=True)

        ret = {AUDIO_FEATS: aligned_audio_feats,}

        if aligned_audio_cls is not None:
            ret[AUDIO_CLS] = aligned_audio_cls

        return ret

    def forward_image(self, batch):
        with torch.no_grad():
            image = batch[IMAGE_INPUT]
            b, nf, c, h, w = image.shape
            image = image.reshape(b * nf, c, h, w)

            chunks = [image[i:i + image.shape[0]] for i in range(0, image.shape[0], image.shape[0])]

            all_image_feats = []
            all_image_cls = []

            for chunk in chunks:
                if self.full_train:
                    image_feats, image_cls = self.image_model(chunk, include_cls=True)
                else:
                    with torch.no_grad():
                        image_feats, image_cls = self.image_model(chunk, include_cls=True)

                aligned_image_feats, aligned_image_cls = self.image_aligner(image_feats, image_cls)

                all_image_feats.append(aligned_image_feats)
                all_image_cls.append(aligned_image_cls)

            # Stitch the chunks back together
            aligned_image_feats = torch.cat(all_image_feats, dim=0)
            aligned_image_cls = torch.cat(all_image_cls, dim=0)

            aligned_image_feats = self.prep_feats(aligned_image_feats, is_audio=False)
            ret = {IMAGE_FEATS: aligned_image_feats}

            if aligned_image_cls is not None:
                ret[IMAGE_CLS] = aligned_image_cls

            return ret

    def forward(self, batch):
        audio_feat_dict = self.forward_audio(batch)
        image_feat_dict = self.forward_image(batch)
        return {**image_feat_dict, **audio_feat_dict}

class CustomWriter(BasePredictionWriter):
    def __init__(self, output_dir, write_interval):
        super().__init__(write_interval)
        self.output_dir = output_dir

    def write_on_batch_end(
        self, trainer, pl_module, prediction, batch_indices, batch, batch_idx, dataloader_idx
    ):
        save_path = os.path.join(self.output_dir, f"dataloader_idx_str{dataloader_idx}", f"batch_idx_{batch_idx}.pt")
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        torch.save(prediction, save_path)