import gc
import copy
import os
import shutil
from os.path import join
from pathlib import Path
from jsonargparse import Namespace
import pdb
import math

import pytorch_lightning as pl
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts, SequentialLR, LambdaLR
from pytorch_lightning import Trainer
from pytorch_lightning import seed_everything
from torch.utils.checkpoint import checkpoint
from pytorch_lightning.cli import LightningCLI
from pytorch_lightning.callbacks import ModelCheckpoint

#from data.NewAVDatasets import HybridAVDataModule, save_tensor
from data.WhisperDatasets import HybridAVDataModule
from shared import RollingAvg
from train import LitAVAligner
from mlp import MLP

torch.multiprocessing.set_sharing_strategy('file_system')

class LargeBatchContrastive(pl.LightningModule):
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
                 lr,
                 lr_warmup,
                 freeze_adapter,
                 cal_init,
                 loss_type,
                 finetune_image_model,
                 finetune_audio_model,
                 output_root,
                 adaptive_clipping,
                 memory_buffer_size,
                 loss_leak,
                 dropout,
                 small_batch_size,
                 l2_reg_weight):
        super().__init__()
        self.aligner = LitAVAligner(
            code_dim=code_dim,
            image_model_type=image_model_type,
            image_model_token_type=image_model_token_type,
            image_aligner_type=image_aligner_type,
            image_pool_width=image_pool_width,
            audio_model_type=audio_model_type,
            audio_aligner_type=audio_aligner_type,
            audio_pool_width=audio_pool_width,
            audio_lora=audio_lora,
            audio_lora_rank=audio_lora_rank,
            image_lora=image_lora,
            image_lora_rank=image_lora_rank,
            loss_type=loss_type,
            finetune_image_model=finetune_image_model,
            finetune_audio_model=finetune_audio_model,
            output_root=output_root
        )
        self.aligner.set_full_train(True)
        self.aligner.train()

        self.mlp = MLP(
            input_dim=code_dim,
            dropout=dropout,
        )

        self.small_batch_size = small_batch_size
        self.training_phase = "standard"
        self.lr = lr
        self.l2_reg_weight = l2_reg_weight
        self.freeze_adapter = freeze_adapter

        self.validation_step_outputs = [[], [], [], []]
        self.rolling_avg = RollingAvg(50)

        self.save_hyperparameters()

    def forward(self, batch):
        return self.mlp(self.aligner(batch))

    def training_step(self, batch, batch_idx):
        if self.training_phase == "standard":
            return self.standard_training(batch)
        elif self.training_phase == "adapter":
            return self.adapter_training(batch, batch_idx)
        elif self.training_phase == "checkpointing":
            #return self.standard_training(batch)
            return self.checkpoint_training(batch)
        else:
            raise Exception("Training phase must be one of standard, adapter, or checkpointing")

    def on_train_start(self):
        metrics = {
            "hp/Places/total/A_r1": float('nan'),
            "hp/Places/total/A_r5": float('nan'),
            "hp/Places/total/A_r10": float('nan'),
            "hp/Places/total/I_r1": float('nan'),
            "hp/Places/total/I_r5": float('nan'),
            "hp/Places/total/I_r10": float('nan'),
            "loss/total": float('nan'),
            "loss/nce": float('nan'),
            "loss/reg": float('nan')
        }

        self.logger.log_hyperparams(self.hparams, metrics)

        if self.training_phase == "checkpointing":
            print("setting backbone to full train")
            self.aligner.train()
            self.aligner.set_full_train(True)
            self.rolling_avg = RollingAvg(50)

            # Freeze adapter to train backbone only
            print(f"IN ON_TRAIN_START: self.freeze_adapter {self.freeze_adapter}")
            if self.freeze_adapter:
                for param in self.mlp.parameters():
                    param.requires_grad = False
                self.mlp.eval()
            
        print(f"HPARAMS: {self.hparams}")

    def _move_to_device(self, batch):
        if isinstance(batch, dict):
            return {k: self._move_to_device(v) for k, v in batch.items()}
        elif isinstance(batch, list):
            return [self._move_to_device(v) for v in batch]
        elif isinstance(batch, tuple):
            return tuple(self._move_to_device(v) for v in batch)
        elif isinstance(batch, torch.Tensor):
            return batch.to(self.device)
        else:
            return batch

    def standard_training(self, batch):
        preds = self.forward(batch)
        loss = self.loss(preds)

        if self.trainer.is_global_zero and self.global_step % 50 == 1: 
            writer = self.logger.experiment
            self.rolling_avg.logall(lambda k, v: writer.add_scalar(k, v, global_step=self.global_step))

        return loss

    def adapter_training(self, batch, batch_idx):
        idx = None
        if self.trainer.datamodule.load_audio_embs and self.trainer.datamodule.load_frame_embs:
            intermediate_preds = batch
            idx = batch['metadata']['index']
        else:
            intermediate_image = []
            intermediate_audio = []

            large_batch_size = len(batch['total_length'])
            with torch.no_grad():
                for start_idx in range(0, large_batch_size, self.small_batch_size):
                    end_idx = min(start_idx + self.small_batch_size, large_batch_size)
                    
                    ckpt_bs = self.aligner(self._slice_batch(batch, start_idx, end_idx))

                    intermediate_image.append(torch.clone(ckpt_bs['image_cls'].detach()))
                    intermediate_audio.append(torch.clone(ckpt_bs['audio_cls'].detach()))

            intermediate_preds = {
                "audio_cls": torch.cat(intermediate_audio, dim=0),
                "image_cls": torch.cat(intermediate_image, dim=0)
            }

        preds = self.mlp(intermediate_preds)
        loss = self.loss(preds, idx=idx)

        if self.trainer.is_global_zero and self.global_step % 50 == 1:
            writer = self.logger.experiment
            self.rolling_avg.logall(lambda k, v: writer.add_scalar(k, v, global_step=self.global_step))

        return loss

    def checkpoint_training(self, batch):
        intermediate_image = []
        intermediate_audio = []

        large_batch_size = len(batch['total_length'])
        for start_idx in range(0, large_batch_size, self.small_batch_size):
            end_idx = min(start_idx + self.small_batch_size, large_batch_size)
            sliced_batch = self._slice_batch(batch, start_idx, end_idx)
            ckpt_bs = checkpoint(self.aligner, sliced_batch, use_reentrant=False)

            intermediate_image.append(ckpt_bs['image_cls']) # [48, 384]
            intermediate_audio.append(ckpt_bs['audio_cls'])

        intermediate_preds = {
            "audio_cls": torch.cat(intermediate_audio, dim=0),
            "image_cls": torch.cat(intermediate_image, dim=0)
        }

        preds = self.mlp(intermediate_preds)
        loss = self.loss(preds)
        #print(f"global step {self.global_step}: self.rolling_avg contains {self.rolling_avg.get_all()}")
        if self.trainer.is_global_zero and self.global_step % 30 == 1:
            writer = self.logger.experiment
            self.rolling_avg.logall(lambda k, v: writer.add_scalar(k, v, global_step=self.global_step))

        return loss

    def _slice_batch(self, var, start_idx, end_idx):
        if torch.is_tensor(var):
            return var[start_idx:end_idx, ...]
        elif isinstance(var, list) or isinstance(var, tuple):
            if len(var) == 1:
                return [self._slice_batch(var[0], start_idx, end_idx)]
            else:
                return var[start_idx:end_idx]
        else:
            assert isinstance(var, dict)
            return {k: self._slice_batch(v, start_idx, end_idx) for k, v in var.items()}

    def _auto_gather(self, t):
        if t.dtype == torch.bool:
            t = t.to(torch.float)

        if self.trainer.num_devices == 1:
            return t.cpu()

        t = torch.clone(t).contiguous()
        if self.trainer.is_global_zero:
            gather_list = [torch.zeros_like(t) for _ in range(dist.get_world_size())]
            dist.gather(t, gather_list)
            return torch.cat(gather_list, dim=0).cpu()
        else:
            dist.gather(t)

    def validation_step(self, batch, batch_idx, dataloader_idx=0):
        with torch.no_grad():
            # phase_2_preds = self.aligner(batch)
            # phase_2_image, phase_2_audio = phase_2_preds['image_cls'], phase_2_preds['audio_cls']
            # phase_3_preds = phase_3_model(batch)
            # phase_3_image, phase_3_audio = phase_3_preds['image_cls'], phase_3_preds['audio_cls']

            # sanity_check = F.cosine_similarity(phase_2_image, phase_2_image, dim=1)
            # audio_cos = F.cosine_similarity(phase_2_audio, phase_3_audio, dim=1)
            # image_cos = F.cosine_similarity(phase_2_image, phase_3_image, dim=1)
            # print(f"sanity_check should be 1 {sanity_check}")
            # print(f"audio_cos {audio_cos}")
            # print(f"image_cos {image_cos}")

            if self.trainer.datamodule.load_audio_embs and self.trainer.datamodule.load_frame_embs:
                preds = self.mlp(batch)
            else:
                preds = self.forward(batch)

            ret = {}
            for k, v in preds.items():
                if k in ['image_cls', 'audio_cls']:
                    ret[k] = self._auto_gather(v)

            self.validation_step_outputs[dataloader_idx].append(ret)
            return ret

    def on_validation_epoch_end(self) -> None:
        with torch.no_grad():
            self.retrieval_validation(self.validation_step_outputs, "Places")

        writer = self.logger.experiment
        writer.flush()
        for i in range(len(self.validation_step_outputs)):
            self.validation_step_outputs[i].clear()

        torch.cuda.empty_cache()
        gc.collect()

    def _calc_recalls(self, sim):
        if sim.shape[0] < 10:
            return {
                'A_r1': None,
                'A_r5': None,
                'A_r10': None,
                'I_r1': None,
                'I_r5': None,
                'I_r10': None
            }

        top_10_a = sim.topk(10, 0).indices == torch.arange(sim.shape[0]).unsqueeze(0)
        top_10_i = (sim.topk(10, 1).indices == torch.arange(sim.shape[0]).unsqueeze(1)).permute(1, 0)
        a_recall = lambda p: top_10_a[:p].any(0).float().mean()
        i_recall = lambda p: top_10_i[:p].any(0).float().mean()
        return {
            'A_r1': a_recall(1),
            'A_r5': a_recall(5),
            'A_r10': a_recall(10),
            'I_r1': i_recall(1),
            'I_r5': i_recall(5),
            'I_r10': i_recall(10)
        }

    def calc_recalls(self, preds, dataset):
        if isinstance(preds, dict):
            audio_feats = preds['audio_cls']
            image_feats = preds['image_cls']
        else:
            audio_feats = torch.cat([p['audio_cls'] for p in preds])
            image_feats = torch.cat([p['image_cls'] for p in preds])

        sim = torch.matmul(audio_feats, image_feats.t())

        all_metrics = {}
        for k, v in self._calc_recalls(sim).items():
            if v:
                all_metrics[f"hp/{dataset}/total/{k}"] = v

        return all_metrics

    def retrieval_validation(self, outputs, dataset_name):
        if len(outputs) == 0:
            return

        if self.trainer.is_global_zero:
            results = self._flatten_preds(outputs)
            recalls = self.calc_recalls(results, dataset_name)

            writer = self.logger.experiment
            for name, v in recalls.items():
                #print(f"{name} with value {v} at step {self.global_step}") # COMMENT OUT THIS
                writer.add_scalar(f"{name}", v, self.global_step)

    def _flatten_preds(self, outputs):
        outputs = [val for sublist in outputs for val in sublist]
        return {key: torch.cat([ret[key] for ret in outputs], dim=0) for key in outputs[0].keys()}

    def _gather_ids(self, local_ids):
        if self.trainer.num_devices == 1:
            return local_ids

        world_size = dist.get_world_size()
        device = self.device
        local_len = torch.tensor([len(local_ids)], device=device)
        dist.all_reduce(local_len, op=dist.ReduceOp.MAX)
        max_len = local_len.item()

        pad_val = None
        padded = list(local_ids) + [pad_val] * (max_len - len(local_ids))

        gathered = [None for _ in range(world_size)]
        dist.all_gather_object(gathered, padded)
        flat_ids = [id for sublist in gathered for id in sublist]

        if self.trainer.is_global_zero:
            return flat_ids
        else:
            return []

    def _recursive_detach(self, obj, gather=True):
        if isinstance(obj, torch.Tensor):
            if gather:
                return self._auto_gather(obj).detach()
            else:
                return obj.detach()
        elif isinstance(obj, dict):
            return {k: self._recursive_detach(v, gather) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self._recursive_detach(v, gather) for v in obj]
        else:
            return obj

    def predict_step(self, batch, batch_idx: int, dataloader_idx: int = 0):
        with torch.no_grad():
            predictions = {}
            for k, v in self.aligner.forward(batch).items():
                if k == "image_cls" or k == "audio_cls":
                # only grab class tokens from the forward items
                # add field in model to return only class tokens
                    predictions[k] = self._auto_gather(v)
                    predictions[k] = self._recursive_detach(predictions[k], gather=False)
                    #print(f"tensor size: {predictions[k].element_size() * predictions[k].nelement()}")
            local_ids = batch['metadata']['id']
            predictions['id'] = self._gather_ids(local_ids)

            if self.trainer.is_global_zero:
                try:
                    assert len(predictions['id']) == predictions['image_cls'].shape[0]
                    assert predictions['image_cls'].shape[0] == predictions['audio_cls'].shape[0]
                except:
                    print(f"MISMATCH: len(predictions['id']) = {len(predictions['id'])}; \
                        predictions['image_cls'].shape[0] = {predictions['image_cls'].shape[0]}; \
                        predictions['audio_cls'].shape[0] = {predictions['audio_cls'].shape[0]}")
                    print("skipping this batch")
                    return None

            return predictions

    def loss(self, preds, idx=None):
        audio_feats, image_feats = preds['audio_cls'], preds['image_cls']
        sims = torch.einsum("bc,dc->bd", audio_feats, image_feats)

        sims_1 = sims
        sims_2 = sims.permute(1, 0)
        if idx is None:
            label_mask = torch.eye(sims_1.shape[0], sims_1.shape[1], device=sims.device, dtype=sims.dtype)
            labels = torch.arange(sims.shape[0], device=sims.device)
            acc_1 = (sims.argmax(dim=1) == labels).to(sims).mean()
            acc_2 = (sims.argmax(dim=0) == labels).to(sims).mean()
        else:
            idx_row = idx.view(-1, 1)
            idx_col = idx.view(1, -1)
            label_mask = (idx_row == idx_col).float().to(sims.device)

            # num_ones = int(label_mask.sum().item())
            # num_total = label_mask.numel()
            # num_zeros = num_total - num_ones
            # print(f"num_ones: {num_ones}, num_zeros: {num_zeros}")

            acc_1 = (idx[sims.argmax(dim=1)] == idx).to(sims).mean()
            acc_2 = (idx[sims.argmax(dim=0)] == idx).to(sims).mean()

        self.rolling_avg.add(f"acc/1", acc_1)
        self.rolling_avg.add(f"acc/2", acc_2)

        nce_loss = 1 / 2 * (-F.log_softmax(sims_1, dim=-1) * label_mask).sum(1).mean() + \
                   1 / 2 * (-F.log_softmax(sims_2, dim=-1) * label_mask).sum(1).mean()

        audio_delta_mag = preds['audio_delta'].norm(dim=1).mean()
        image_delta_mag = preds['image_delta'].norm(dim=1).mean()

        self.rolling_avg.add("magnitudes/mlp_audio_norm", audio_delta_mag)
        self.rolling_avg.add("magnitudes/mlp_image_norm", image_delta_mag)
        reg_loss = self.l2_reg_weight * (audio_delta_mag + image_delta_mag)

        total_loss = nce_loss + reg_loss

        self.rolling_avg.add(f"loss/nce", nce_loss)
        self.rolling_avg.add(f"loss/reg", reg_loss)
        self.rolling_avg.add(f"loss/total", total_loss)
        return total_loss

    def configure_optimizers(self):
        print(f"IN CONFIGURE_OPTIMIZERS: self.freeze_adapter is {self.freeze_adapter}")
        if self.training_phase == "checkpointing" and self.freeze_adapter:
            print("IN CONFIGURE OPTIMIZERS FOR CHECKPOINTING: constructing optimizer for backbone parameters only")
            params = [
                *self.aligner.parameters()
            ]
        else:
            params = [
                *self.aligner.parameters(),
                *self.mlp.parameters()
            ]
        return torch.optim.Adam(params, lr=self.lr)

    # def configure_optimizers(self):
    #     params = [
    #         {"params": self.aligner.parameters(), "lr": self.lr},
    #         {"params": self.mlp.parameters(),    "lr": self.lr / 50},
    #     ]
    #     optimizer = torch.optim.Adam(params)

    #     if self.training_phase == "checkpointing" and self.aligner.lr_warmup > 0:
    #         warmup_steps = self.aligner.lr_warmup
    #         total_steps  = 236000
    #         # def lr_lambda(current_step):
    #         #     if current_step < warmup_steps:
    #         #         ratio = (current_step + 1) / warmup_steps
    #         #         print(f"in lr_lambda with current_step {current_step}, ratio {ratio}")
    #         #         return ratio
    #         #     return 1.0

    #         # cosine schedule for group 0, identity for group 1
    #         def cosine_lambda(step):
    #             ratio = None
    #             if step < warmup_steps:
    #                 # linear warmup
    #                 ratio = float(step) / float(max(1, warmup_steps))
    #             # cosine decay from 1.0 down to 0.0
    #             else: 
    #                 progress = float(step - warmup_steps) / float(total_steps - warmup_steps)
    #                 ratio = 0.5 * (1.0 + math.cos(math.pi * progress))
    #             print(f"cosine_lambda ratio is {ratio} at step {step}")
    #             return ratio

    #         identity_lambda = lambda step: 1.0

    #         scheduler = torch.optim.lr_scheduler.LambdaLR(
    #             optimizer,
    #             lr_lambda=[cosine_lambda, identity_lambda]
    #         )

    #         return {
    #             "optimizer": optimizer,
    #             "lr_scheduler": {
    #                 "scheduler": scheduler,
    #                 "interval": "step",
    #                 "frequency": 1
    #             }
    #         }

    #     else:
    #         return optimizer

    def on_load_checkpoint(self, checkpoint):
        # remove optimizer states to reconfigure optimizer every time
        # this is for custom lr schedules
        pass
        # if self.training_phase == "checkpointing":
        #     checkpoint.pop("optimizer_states", None)
        #     checkpoint.pop("lr_schedulers", None)
    
def generate_embeddings(cli, embs_suffix="", val=False):
    # TODO: this doesn't create embs_path correctly with logger version if embs_suffix is not specified
    split = "val" if val else "train"
    embs_path = Path("/datadrive/betsy/large-batch-contrastive/src/embeddings/").joinpath(split, embs_suffix)
    if embs_suffix and os.path.exists(embs_path):
        print(f"Embeddings already exist at {embs_path}.\nSkipping generate_embeddings")
        return
    print(f"embs path is {embs_path}")
    cli.model.aligner.eval()
    if val:
        cli.datamodule.get_val_for_predict = True
    embeddings = cli.trainer.predict(cli.model, cli.datamodule)
    if val:
        cli.datamodule.get_val_for_predict = False
    if cli.trainer.is_global_zero:
        image_cls_tensor = torch.cat([elt['image_cls'] for elt in embeddings if elt], dim=0)
        audio_cls_tensor = torch.cat([elt['audio_cls'] for elt in embeddings if elt], dim=0)
        print(image_cls_tensor.shape)
        print(audio_cls_tensor.shape)
        ids = [id for elt in embeddings if elt for id in elt['id']]  # eg. id = 299/utterance_92620
        print(len(ids))
        tensor = torch.cat((audio_cls_tensor, image_cls_tensor), dim=0)

        shutil.rmtree(embs_path, ignore_errors=True)
        os.makedirs(embs_path)
        audio_filepaths = [embs_path.joinpath(f"audio_{id}.npz") for id in ids]
        image_filepaths = [embs_path.joinpath(f"image_{id}.npz") for id in ids]
        filepaths = audio_filepaths + image_filepaths
        save_tensor(tensor, filepaths)
        print(f"Generated embeddings at {embs_path}")

class MyLightningCLI(LightningCLI):
    def add_arguments_to_parser(self, parser):
        parser.add_argument(
            "--fit_phases",
            default=None,
            type=dict,
            help="Phase-specific configs for trainer."
        )
        parser.add_argument(
            "--ckpt_path",
            default=None,
            type=str,
            help="Path to checkpoint to resume from."
        )
        parser.add_argument(
            "--adapter_repeat_factor",
            default=1,
            type=int,
            help="Repeat factor for huge batches during adapter-only phase."
        )

    def before_instantiate_classes(self):
        dm_config = self.config.get("data", {}).init_args
        self.datamodule = self.datamodule_class(**dm_config)
        self.datamodule.setup(stage="fit")

        model_config = self.config.get("model", {})
        self.model = self.model_class(**model_config)

    def after_instantiate_classes(self):
        super().after_instantiate_classes()
        for cb in self.trainer.callbacks:
            if isinstance(cb, ModelCheckpoint):
                cb.filename = f"version-{self.trainer.logger.version}-epoch={{epoch:02d}}-step={{step:05d}}"

    def instantiate_trainer(self):
        phase = self.config["fit_phases"][self.model.training_phase]
        phase_cfg = Namespace(**phase.get("trainer", {}))
        self.config_init.trainer.update(phase_cfg)
        print(f"self.config_init.trainer after updating {self.config_init.trainer} for device {torch.cuda.current_device()}")
        self.config = self.config_init
        return super().instantiate_trainer()

def main():
    seed_everything(0, workers=True)

    default_config = "/datadrive/betsy/large-batch-contrastive/src_whisper/whisper_config.yaml"

    cli = MyLightningCLI(
        LargeBatchContrastive,
        HybridAVDataModule,
        args=["--config", default_config],
        subclass_mode_data=True, # figure out what this param is
        run=False,
        save_config_kwargs={"overwrite": True},
        save_config_callback=None
    )
    
    resume_ckpt_path = Path(cli.config.ckpt_path) if cli.config.ckpt_path else None

    phases = cli.config["fit_phases"]
    curr_step = int(cli.config.ckpt_path.split(".")[0].split("=")[4]) if resume_ckpt_path else 0
    print(f"CURR_STEP IS {curr_step}")

    # Phase 1:
    if curr_step < phases["standard"].get("trainer", {})["max_steps"]:
        cli.model.training_phase = "standard"
        print(f"TRAINING PHASE {cli.model.training_phase}")
        cli.trainer = cli.instantiate_trainer()
        cli.trainer.fit(cli.model, cli.datamodule)

    # Generate embeddings
    if curr_step < phases["adapter"].get("trainer", {})["max_steps"]:
        if resume_ckpt_path:
            cli.model = LargeBatchContrastive.load_from_checkpoint(
                str(resume_ckpt_path)
            )

        print("GENERATING EMBEDDINGS")

        with torch.no_grad():
            generate_embeddings(cli=cli, embs_suffix=cli.config.data.embs_suffix)
            generate_embeddings(cli=cli, embs_suffix=cli.config.data.embs_suffix, val=True)
        print(f"Generated all embeddings in device {torch.cuda.current_device()}")

        # val_metrics = cli.trainer.validate(cli.model, datamodule=cli.datamodule, verbose=False)
        # print(val_metrics)

        # Phase 2:
        cli.model.training_phase = "adapter"
        cli.datamodule.set_mlp_batch()
        cli.datamodule.load_audio_embs = True
        cli.datamodule.load_frame_embs = True
        cli.datamodule.repeat_factor = cli.config.adapter_repeat_factor

        cli.trainer = cli.instantiate_trainer()
        cli.model.aligner.set_full_train(False)
        cli.model.aligner.eval()
        cli.trainer.fit(cli.model, datamodule=cli.datamodule, ckpt_path=str(resume_ckpt_path))

    # Phase 3:
    if curr_step < 400000: #phases["checkpointing"].get("trainer", {})["max_steps"]:
        if resume_ckpt_path:
            cli.model = LargeBatchContrastive.load_from_checkpoint(
                str(resume_ckpt_path),
                freeze_adapter=False
            )
        
        # val_metrics = cli.trainer.validate(cli.model, datamodule=cli.datamodule, verbose=False)
        # print(val_metrics)

        cli.model.training_phase = "checkpointing"
        cli.datamodule.set_ckpt_batch()
        cli.datamodule.load_audio_embs = False
        cli.datamodule.load_frame_embs = False
        cli.datamodule.repeat_factor = cli.config.data.repeat_factor

        for p in cli.model.aligner.parameters():
            p.requires_grad = True

        print(f"TRAINING PHASE {cli.model.training_phase}")
        cli.trainer = cli.instantiate_trainer()
        print(f"ckpt_path is {resume_ckpt_path}")

        cli.trainer.fit(cli.model, datamodule=cli.datamodule, ckpt_path=resume_ckpt_path)

if __name__ == "__main__":
    main()
