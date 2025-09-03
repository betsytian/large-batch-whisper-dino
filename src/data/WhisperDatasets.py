import numpy as np
import pytorch_lightning as pl
import torch
import torchaudio
from torch.utils.data import Dataset, DataLoader, default_collate
from featurizers.Whisper import get_preprocessor
from shared_utils import RepeatDataset
import pandas as pd
import random
from tqdm import tqdm
from tqdm import tqdm
import glob
import os
from glob import glob
from pathlib import Path
from os.path import join
import audioread
from PIL import Image
import torchvision.transforms as T

EMBEDDINGS_DIR = "/datadrive/betsy/large-batch-contrastive/src/embeddings"
AUDIOSET_EXPECTED_NUM_FRAMES = 10
AUDIOSET_ROOT = "/datadrive/betsy/pytorch-data/audioset-raw"

class MultimodalDataset(Dataset):

    def _frame_root(self):
        return join(AUDIOSET_ROOT, "frames")

    def _audio_root(self):
        return join(AUDIOSET_ROOT, "audio")

    def _missing_threshold(self):
        if self.split == "val" or self.split == "test":
            return 0.02
        else:
            return 0.17

    def train_seg_file(self):
        return "unbalanced_train_segments.csv"

    def _get_frame_files(self, row):
        return [f"{self._frame_root()}/frame_{fn}/{row['id']}.jpg" for fn in range(10)]

    def _get_audio_file(self, row):
        return f"{self._audio_root()}/{row['id']}.mp3"

    def _add_files_to_metadata(self, df) -> pd.DataFrame:
        tqdm.pandas()

        if self.load_audio:
            df["audio_file"] = df.progress_apply(self._get_audio_file, axis=1)

        if self.load_frames:
            df["frame_files"] = df.progress_apply(self._get_frame_files, axis=1)

        print(f"metadata rows before filtering: {len(df)}")
        df = self._filter_valid_metadata(df)
        print(f"metadata rows after filtering: {len(df)}")

        return df    
    
    def _filter_valid_metadata(self, df: pd.DataFrame) -> pd.DataFrame:
        print("MY_DIR ", list(glob(join(AUDIOSET_ROOT, "*"))))
        if self.load_audio:
            missing_audio_files = set(df['audio_file']) - self.all_audio_files
            valid_audio = ~df['audio_file'].isin(missing_audio_files)
            print("ALL AUDIO ", len(self.all_audio_files))
        else:
            valid_audio = pd.Series([True] * len(df))

        if self.load_frames:
            missing_frame_files = set(
                item for sublist in df['frame_files'].tolist() for item in sublist) - self.all_frame_files
            valid_frames = df['frame_files'].apply(lambda x: not any(file in missing_frame_files for file in x))
            print("ALL FRAMES ", len(self.all_frame_files))
            df["is_valid"] = valid_audio & valid_frames
        else:
            df["is_valid"] = valid_audio

        percent_missing = (1 - (df["is_valid"].sum() / len(df)))

        assert percent_missing <= self._missing_threshold(), \
            f"Too many missing files: %{round(percent_missing * 100.0, 2)}"
        assert len(df) > 0, "No files found"
        return df[df["is_valid"]]

    def _load_info(self, split) -> pd.DataFrame:
        if split == "train":
            df = pd.read_csv(join(AUDIOSET_ROOT, "metadata", self.train_seg_file()))
        elif split == "val" or split == "test":
            df = pd.read_csv(join(AUDIOSET_ROOT, "metadata", "eval_segments_subset.csv"))
        else:
            raise ValueError(f"Unknown split {split}")

        labels = pd.read_csv(join(AUDIOSET_ROOT, "metadata", "class_labels_indices.csv"))
        mid_to_index = dict(zip(labels["mid"], labels["index"]))
        df["tags"] = df["positive_labels"].apply(lambda l: [mid_to_index[e] for e in l.strip('"').split(",")])

        self.num_tags = max(*[i for k, i in mid_to_index.items()]) + 1
        df["id"] = df.apply(lambda r: f"{r.YTID}_{r.start_seconds}_{r.end_seconds}", axis=1)
        return df
        
    def __init__(self,
                 split,
                 load_audio=False,
                 audio_transform=None,
                 load_frames=True,
                 frame_transform=None,
                 load_audio_embs=False,
                 load_frame_embs=False,
                 embs_suffix=None,
                 n_frames=1):
        self.split = split
        self.load_audio = load_audio
        self.audio_transform = audio_transform
        self.load_frames = load_frames
        self.frame_transform = frame_transform
        self.load_audio_embs = load_audio_embs
        self.load_frame_embs = load_frame_embs
        self.embs_suffix = embs_suffix
        self.n_frames = n_frames

        if self.load_audio:
            self.all_audio_files = set(entry.path for entry in os.scandir(self._audio_root()) if entry.is_file())

        if self.load_frames:
            frame_files = set()
            frame_root = self._frame_root()
            for entry in os.scandir(frame_root):
                if entry.is_dir():
                    for subentry in os.scandir(entry.path):
                        if subentry.is_file():
                            frame_files.add(subentry.path)
            self.all_frame_files = frame_files

        self.metadata = self._add_files_to_metadata(self._load_info(self.split))

        assert len(self.metadata) > 0

        #metadata = pd.read_parquet(f"/pytorch-data/dolphin-windows-clean/annotations/metadata.parquet")
        # if self.split == "all":
        #     self.metadata = metadata
        # elif self.split in {"train", "test"}:
        #     self.metadata = metadata[(metadata["split"] == split) & (~metadata["excluded_from_training"])]
        # else:
        #     raise ValueError(f"Unknown split: {self.split}")

    def __len__(self):
        return len(self.metadata)

    def __getitem__(self, idx):
        try:
            data_dict = self._base_get_item(idx)
            return data_dict
        except (audioread.exceptions.NoBackendError, EOFError) as e:
            bad_path = self.metadata["audio_file"].iloc[idx]
            print(e)
            print(f"Removing bad audio file {bad_path}")
            return None
        except OSError as e:
            bad_paths = self.metadata["frame_files"].iloc[idx]
            for bad_path in bad_paths:
                print(e)
                print(f"Removing bad frame file {bad_path}")
            return None
        except RuntimeError as e:
            bad_path = self.metadata["audio_file"].iloc[idx]
            print(e)
            print(f"Removing bad audio file {bad_path}")
            os.remove(bad_path)
            print(f"Removed bad audio file {bad_path}")
            return None

    def _base_get_item(self, idx):
        id = self.metadata["id"].iloc[idx]
        data_dict = {"metadata": {"id": id, "index": idx}}

        if self.load_audio_embs:
            audio_path = Path(EMBEDDINGS_DIR).joinpath(self.split, self.embs_suffix, f"audio_{id}.npz")
            data_dict["audio_cls"] = np.load(audio_path)["feat"]

        if self.load_frame_embs:
            image_path = Path(EMBEDDINGS_DIR).joinpath(self.split, self.embs_suffix, f"image_{id}.npz")
            data_dict["image_cls"] = np.load(image_path)["feat"]        
        
        if self.load_audio:
            audio_file = self.metadata["audio_file"].iloc[idx]
            data_dict["metadata"]["audio_file"] = audio_file
            loaded_waveform, obs_sr = torchaudio.load(audio_file)
            loaded_waveform = loaded_waveform[0]
            waveform = self.audio_transform(loaded_waveform, obs_sr) if self.audio_transform else loaded_waveform
            data_dict['audio'] = waveform

        if self.load_frames:
            def get_frames(item):
                file_group = self.metadata["frame_files"].iloc[item]
                if self.n_frames is not None:
                    selected_frames = torch.randperm(len(file_group))[:self.n_frames]
                    file_group = [file_group[i] for i in selected_frames]
                data_dict["metadata"]["frame_files"] = file_group
                images = [Image.open(file).convert("RGB") for file in file_group]

                assert self.frame_transform is not None, "frame_transform must be provided when load_frames is True"
                images = torch.cat([self.frame_transform(img).unsqueeze(0) for img in images], dim=0)

                return images, file_group

            frames, file_group = get_frames(idx)
            data_dict['frames'] = frames

        return data_dict


class RawAudioAugment:
    def __init__(
            self,
            amp_jitter_std,
            shift_max_fraction,
            noise_max_fraction,  # max noise std as a fraction of signal std
            p_amp_jitter,
            p_shift,
            p_noise,
    ):
        self.amp_jitter_std = amp_jitter_std
        self.shift_max_fraction = shift_max_fraction
        self.noise_max_fraction = noise_max_fraction
        self.p_amp_jitter = p_amp_jitter
        self.p_shift = p_shift
        self.p_noise = p_noise

    def __call__(self, waveform, sr=None):
        x = waveform

        # Amplitude jitter
        if random.random() < self.p_amp_jitter:
            factor = 1.0 + random.gauss(0, self.amp_jitter_std)
            x = x * factor

        # Cyclic shift
        if random.random() < self.p_shift:
            n = x.shape[-1]
            max_shift = int(self.shift_max_fraction * n)
            if max_shift > 0:
                shift_amt = random.randint(-max_shift, max_shift)
                x = torch.roll(x, shifts=shift_amt, dims=-1)

        # Additive Gaussian noise (scaled as a random fraction of signal std)
        if random.random() < self.p_noise:
            sig_std = x.std().item()
            max_noise_std = self.noise_max_fraction * sig_std
            # Sample a noise level between 0 and max_noise_std
            noise_std = random.uniform(0, max_noise_std)
            noise = torch.randn_like(x) * noise_std
            x = x + noise

        return x


def maybe_replace(e, not_none):
    if e is not None:
        return e
    else:
        print("Warning found a None in the dataset indicitive of a loading failure, replacing it with another item")
        return not_none[0]


empty_caption = {
    "words": [],
    "start": [],
    "end": [],
}

def custom_collate(l):
    if l is None:
        return l

    not_none = [e for e in l if e is not None]
    assert len(not_none) > 0

    l = [maybe_replace(e, not_none) for e in l]

    to_merge = {}

    def pop_or_default(dict, k, default):
        if k in dict:
            return dict.pop(k)
        else:
            print(f"WARNING: Could not find {k}, using {default}")
            return default

    if "caption" in l[0]:
        to_merge["caption"] = [pop_or_default(l[i], "caption", empty_caption) for i in range(len(l))]

    if "text" in l[0]:
        to_merge["text"] = [pop_or_default(l[i], "text", "") for i in range(len(l))]

    result = default_collate(l)

    return {**result, **to_merge}


class MultimodalDataModule(pl.LightningDataModule):
    def __init__(self,
                 repeat_factor,
                 batch_size,
                 num_workers,
                 load_audio,
                 load_frames,
                 load_audio_embs,
                 load_frame_embs,
                 embs_suffix=None,
                 get_val_for_predict=False,
                 load_size=224):
        super().__init__()
        self.save_hyperparameters()
        self.repeat_factor = repeat_factor
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.load_audio = load_audio
        self.load_frames = load_frames
        self.load_audio_embs = load_audio_embs
        self.load_frame_embs = load_frame_embs
        self.embs_suffix = embs_suffix
        self.frame_emb_dim = None
        self.load_size=load_size

        # if stage is predict, set flag to True for retrieving validation embeddings
        # by default, flag is False for retrieving training embeddings
        self.get_val_for_predict = get_val_for_predict

    def setup(self, stage=None):
        shared_data_args = dict(
            load_audio=self.load_audio,
            load_audio_embs=self.load_audio_embs,
            load_frame_embs=self.load_frame_embs)

        # Prepare augmentation and transforms if needed
        if self.load_audio:
            raw_aug = RawAudioAugment(
                amp_jitter_std=0.15,
                shift_max_fraction=0.1,
                noise_max_fraction=0.2,
                p_amp_jitter=0.8,
                p_shift=0.8,
                p_noise=0.7,
            )

            existing_transform = get_preprocessor("whisper-base")
            train_data_args = {"audio_transform": lambda x, sr: existing_transform(raw_aug(x, sr), sr)}
            val_data_args = {"audio_transform": lambda x, sr: existing_transform(x, sr)}
        else:
            train_data_args = val_data_args = {}

        if self.load_frames:
            resize_op = T.Resize(self.load_size, Image.BILINEAR)
            norm = T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

            img_transform = T.Compose([
                resize_op,
                T.CenterCrop(self.load_size),
                T.ToTensor(),
                norm])

            train_img_transform = T.Compose([
                T.RandomResizedCrop(self.load_size),
                T.RandomHorizontalFlip(),
                T.ColorJitter(.2, .2, .2, .2),
                T.RandomGrayscale(),
                T.ToTensor(),
                norm])

            train_data_args["frame_transform"] = train_img_transform
            val_data_args["frame_transform"] = img_transform

        # Only create datasets needed for the current stage
        if stage == "fit" or stage is None:
            # For training, we need both train and val datasets
            train_dataset = MultimodalDataset(split="train", **shared_data_args, **train_data_args)
            val_dataset = MultimodalDataset(split="test", **shared_data_args, **val_data_args)       
            self.train_dataset = RepeatDataset(train_dataset, k=self.repeat_factor)
            self.val_dataset = val_dataset
            batch = train_dataset[0]
        elif stage == "validate" or stage == "test":
            # For validation/testing, we only need val dataset
            val_dataset = MultimodalDataset(split="test", **shared_data_args, **val_data_args)
            self.val_dataset = val_dataset
            batch = val_dataset[0]
        elif stage == "predict":
            # self.all_dataset = MultimodalDataset(split="all", **shared_data_args, **val_data_args)
            with torch.no_grad():
                train_dataset = MultimodalDataset(split="train", **shared_data_args, **train_data_args)
                val_dataset = MultimodalDataset(split="test", **shared_data_args, **val_data_args)       
                self.train_dataset = RepeatDataset(train_dataset, k=self.repeat_factor)
                self.val_dataset = val_dataset
            batch = self.all_dataset[0]
        else:
            raise ValueError(f"Unknown stage: {stage}")

        # if not self.load_audio:
        #     self.audio_emb_dim = batch["audio_feat"].shape[-1]
        # else:
        #     # TODO Fix this
        #     self.audio_emb_dim = 512

        # if self.load_frame_embs:
        #     self.frame_emb_dim = batch["frame_feat"].shape[-1]
        # else:
        #     # TODO Fix this
        #     self.frame_emb_dim = None

    def _shared_loader_args(self):
        return dict(num_workers=self.num_workers, persistent_workers=True, pin_memory=True, drop_last=True)    
    
    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            collate_fn=custom_collate,
            **self._shared_loader_args())
            
    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            collate_fn=custom_collate,
            **self._shared_loader_args())    
            
    def predict_dataloader(self):
        return DataLoader(
            self.all_dataset,
            batch_size=self.batch_size,
            collate_fn=custom_collate,
            **self._shared_loader_args())
    
    def all_dataloader(self):
        return DataLoader(
            self.all_dataset,
            batch_size=self.batch_size,
            collate_fn=custom_collate,
            **self._shared_loader_args())

class HybridAVDataModule(MultimodalDataModule):
    def __init__(
            self,
            batch_size,
            mlp_batch_size,
            ckpt_batch_size,
            **kwargs
    ):
        super().__init__(batch_size=batch_size, **kwargs)
        self.mlp_batch_size = mlp_batch_size
        self.ckpt_batch_size = ckpt_batch_size
        self.small_batch_size = batch_size

    def set_mlp_batch(self):
        self.batch_size = self.mlp_batch_size

    def set_ckpt_batch(self):
        self.batch_size = self.ckpt_batch_size

    def set_small_batch(self):
        self.batch_size = self.small_batch_size

    def set_adapter_embs(self, state=True):
        self.load_audio_embs = state
        self.load_frame_embs = state
        if hasattr(self, 'train_dataset'):
            self.train_dataset.load_audio_embs = state
            self.train_dataset.load_frame_embs = state
        if hasattr(self, 'val_dataset'):
            self.val_dataset.load_audio_embs = state
            self.val_dataset.load_frame_embs = state

    def val_dataloader(self):
        orig_batch_size = self.batch_size
        self.batch_size = self.small_batch_size
        dataloader = super().val_dataloader()
        self.batch_size = orig_batch_size
        return dataloader
