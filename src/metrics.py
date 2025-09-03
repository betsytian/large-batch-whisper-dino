"""
Custom TorchMetrics implementation for classifier skill scores and contrastive learning metrics.
"""

import torch
import numpy as np
import torch.nn.functional as F
from typing import Dict, Any, Tuple
from torchmetrics import Metric
from sklearn.metrics import precision_recall_curve, auc
from collections import defaultdict


def _maybe_cat(tensor) -> torch.Tensor:
    if isinstance(tensor, torch.Tensor):
        return tensor
    elif isinstance(tensor, list) and len(tensor) == 1:
        return tensor[0]
    elif isinstance(tensor, list):
        return torch.cat(tensor, dim=0)
    else:
        raise ValueError(
            f"Unsupported tensor type: {type(tensor)}. Expected torch.Tensor or list of tensors.")


class ClassifierSkillMetrics(Metric):
    """
    Computes comprehensive skill scores for binary classification tasks.
    Metrics computed:
    - AUPRC (Area Under Precision-Recall Curve)
    - Lift (AUPRC / baseline rate)
    - Log-Loss Skill Score
    - Soft Accuracy Skill Score  
    - Hard Accuracy Skill Score
    Works with any binary classification predictions and targets.
    """

    def __init__(
        self,
        **kwargs
    ):
        super().__init__(**kwargs)
        self.add_state("preds", default=[], dist_reduce_fx="cat")
        self.add_state("targets", default=[], dist_reduce_fx="cat")

    def update(self, preds: torch.Tensor, targets: torch.Tensor):
        self.preds.append(preds.detach())
        self.targets.append(targets.detach())

    def _soft_log_loss(self, y_true: torch.Tensor, y_pred: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
        y_pred = torch.clamp(y_pred, eps, 1 - eps)
        y_true = torch.clamp(y_true, 0, 1)
        return -torch.mean(y_true * torch.log(y_pred) + (1 - y_true) * torch.log(1 - y_pred))

    def _soft_acc(self, y_true: torch.Tensor, y_pred: torch.Tensor) -> torch.Tensor:
        return torch.mean(y_true * y_pred + (1 - y_true) * (1 - y_pred))

    def _soft_balanced_acc(self, y_true: torch.Tensor, y_pred: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
        """
        Compute soft balanced accuracy for continuous predictions and targets.

        Soft balanced accuracy is the average of soft sensitivity and soft specificity:
        - Soft sensitivity = sum(y_true * y_pred) / sum(y_true)  
        - Soft specificity = sum((1-y_true) * (1-y_pred)) / sum(1-y_true)

        This generalizes balanced accuracy to the case where both predictions and 
        targets can be continuous values between 0 and 1.
        """
        # Soft true positives and false negatives (for positive class)
        soft_tp = torch.sum(y_true * y_pred)
        soft_fn = torch.sum(y_true * (1 - y_pred))

        # Soft true negatives and false positives (for negative class)
        soft_tn = torch.sum((1 - y_true) * (1 - y_pred))
        soft_fp = torch.sum((1 - y_true) * y_pred)

        # Compute soft sensitivity and specificity
        # Add eps to denominators to avoid division by zero
        pos_total = soft_tp + soft_fn + eps  # sum(y_true) + eps
        neg_total = soft_tn + soft_fp + eps  # sum(1 - y_true) + eps

        soft_sensitivity = soft_tp / pos_total
        soft_specificity = soft_tn / neg_total

        # Soft balanced accuracy is the average
        return (soft_sensitivity + soft_specificity) / 2

    def _hard_balanced_acc(self, y_true_hard: torch.Tensor, y_pred_hard: torch.Tensor) -> torch.Tensor:
        """
        Compute hard balanced accuracy for binary predictions and targets.

        Balanced accuracy is the average of sensitivity (TPR) and specificity (TNR):
        - Sensitivity = TP / (TP + FN)
        - Specificity = TN / (TN + FP)
        - Balanced Accuracy = (Sensitivity + Specificity) / 2

        Returns 0.0 if all samples are one class (edge case).
        """
        # Check if we have both positive and negative samples
        if torch.sum(y_true_hard) == 0 or torch.sum(~y_true_hard) == 0:
            # Edge case: all samples are one class
            # Return regular accuracy in this case
            return (y_true_hard == y_pred_hard).float().mean()

        # Calculate confusion matrix components
        tp = torch.sum((y_true_hard == True) & (y_pred_hard == True)).float()
        tn = torch.sum((y_true_hard == False) & (y_pred_hard == False)).float()
        fn = torch.sum((y_true_hard == True) & (y_pred_hard == False)).float()
        fp = torch.sum((y_true_hard == False) & (y_pred_hard == True)).float()

        # Calculate sensitivity and specificity
        sensitivity = tp / \
            (tp + fn) if (tp + fn) > 0 else torch.tensor(0.0, device=y_true_hard.device)
        specificity = tn / \
            (tn + fp) if (tn + fp) > 0 else torch.tensor(0.0, device=y_true_hard.device)

        # Balanced accuracy is the average
        return (sensitivity + specificity) / 2

    def _compute_single_metrics(self, preds_tensor: torch.Tensor, targets_tensor: torch.Tensor) -> Dict[str, torch.Tensor]:
        num_features = targets_tensor.shape[1]
        metrics = defaultdict(lambda: torch.zeros(
            num_features, device=targets_tensor.device))

        for i in range(num_features):
            y_true_soft = targets_tensor[:, i]
            y_true_hard = targets_tensor[:, i] > 0.5
            y_score_soft = preds_tensor[:, i]
            y_score_hard = preds_tensor[:, i] > 0.5

            baseline_hard = y_true_hard.float().mean()
            baseline_soft = y_true_soft.mean()

            metrics['baseline_hard'][i] = baseline_hard
            metrics['baseline_soft'][i] = baseline_soft

            precision, recall, _ = precision_recall_curve(
                y_true_hard.cpu().numpy(),
                y_score_soft.cpu().numpy()
            )
            auprc = auc(recall, precision)
            metrics['aupr'][i] = torch.tensor(
                auprc, device=targets_tensor.device)
            metrics['lift'][i] = torch.tensor(
                auprc, device=targets_tensor.device) / (baseline_hard)

            accuracy_hard = (y_true_hard == y_score_hard).float().mean()
            hard_acc_baseline = torch.max(baseline_hard, 1 - baseline_hard)
            metrics['hard_acc_skill'][i] = (
                accuracy_hard - hard_acc_baseline) / (1 - hard_acc_baseline)

            # Hard balanced accuracy
            hard_balanced_accuracy = self._hard_balanced_acc(
                y_true_hard, y_score_hard)
            metrics['hard_balanced_acc'][i] = hard_balanced_accuracy

            accuracy_soft = self._soft_acc(y_true_soft, y_score_soft)
            soft_acc_baseline = self._soft_acc(
                y_true_soft, torch.full_like(y_true_soft, baseline_soft))
            metrics['soft_acc_skill'][i] = (
                accuracy_soft - soft_acc_baseline) / (1 - soft_acc_baseline)

            # Soft balanced accuracy
            soft_balanced_acc = self._soft_balanced_acc(
                y_true_soft, y_score_soft)
            metrics['soft_balanced_acc'][i] = soft_balanced_acc

            hybrid_balanced_acc = self._soft_balanced_acc(
                y_true_hard.float(), y_score_soft)
            metrics['hybrid_balanced_acc'][i] = hybrid_balanced_acc

            ll_model = self._soft_log_loss(y_true_soft, y_score_soft)
            ll_baseline = self._soft_log_loss(
                y_true_soft, torch.full_like(y_score_soft, baseline_soft))
            metrics['log_loss_skill'][i] = 1 - ll_model / (ll_baseline)

        return metrics

    def compute(self) -> Dict[str, Any]:
        preds = _maybe_cat(self.preds).to(torch.float32)
        targets = _maybe_cat(self.targets).to(torch.float32)
        metrics = self._compute_single_metrics(preds, targets)
        result = {}
        for metric_name, values in metrics.items():
            result[f"{metric_name}_mean"] = torch.nanmean(values)
        return result

    def reset(self) -> None:
        super().reset()


def batch_accuracy(sims: torch.Tensor, idx: torch.Tensor, top_k: Tuple[int, ...] = (1, 5, 10)) -> Dict[str, torch.Tensor]:
    """
    Compute top-k retrieval accuracy metrics.

    Args:
        sims: Similarity matrix of shape (batch_size, batch_size)
        idx: Index tensor of shape (batch_size,) for matching positive pairs
        top_k: Tuple of k values for top-k accuracy computation

    Returns:
        Dictionary with accuracy metrics for each k value
    """
    _, preds = sims.topk(max(top_k), dim=1, largest=True, sorted=True)
    correct = idx[preds] == idx.view(-1, 1)
    return {f"acc@{k}": correct[:, :k].any(dim=1).float().mean() for k in top_k}


class ContrastiveMetrics(Metric):
    """
    TorchMetrics implementation for comprehensive contrastive analysis.
    Collects embeddings across validation batches and computes bidirectional retrieval metrics
    with subsampling for efficiency (similar to train_contrastive.py).
    """

    def __init__(self, subsample_size: int = 1000, num_subsets: int = 5, top_k: Tuple[int, ...] = (1, 5, 10), **kwargs):
        super().__init__(**kwargs)
        self.subsample_size = subsample_size
        self.num_subsets = num_subsets
        self.top_k = top_k

        self.add_state("audio_embeds", default=[], dist_reduce_fx="cat")
        self.add_state("frame_embeds", default=[], dist_reduce_fx="cat")
        self.add_state("indices", default=[], dist_reduce_fx="cat")

    def update(self, audio_emb: torch.Tensor, frame_emb: torch.Tensor, idx: torch.Tensor):
        """
        Update with embeddings from a validation batch.

        Args:
            audio_emb: Audio embeddings of shape (batch_size, embedding_dim)
            frame_emb: Frame embeddings of shape (batch_size, embedding_dim)
            idx: Index tensor of shape (batch_size,) for matching positive pairs
        """
        self.audio_embeds.append(audio_emb.detach())
        self.frame_embeds.append(frame_emb.detach())
        self.indices.append(idx.detach())

    def compute(self) -> Dict[str, torch.Tensor]:
        """
        Compute comprehensive bidirectional retrieval metrics with subsampling.

        Returns:
            Dictionary with Audio-to-Frame and Frame-to-Audio accuracy metrics
        """
        if len(self.audio_embeds) == 0:
            raise ValueError("no embeddings found")

        # Concatenate all embeddings
        audio_embeds = _maybe_cat(self.audio_embeds).to(torch.float32)
        frame_embeds = _maybe_cat(self.frame_embeds).to(torch.float32)
        idx = _maybe_cat(self.indices)

        # Subsample for efficiency (like in train_contrastive.py)
        num_samples = audio_embeds.size(0)
        num_subsets = self.num_subsets

        a2f_acc = defaultdict(list)  # Audio to Frame
        f2a_acc = defaultdict(list)  # Frame to Audio
        for _ in range(num_subsets):
            indices = torch.randperm(num_samples)[:self.subsample_size]
            sims = torch.matmul(audio_embeds[indices], frame_embeds[indices].T)
            idx_subset = idx[indices]

            a2f = batch_accuracy(sims, idx_subset, self.top_k)
            f2a = batch_accuracy(sims.T, idx_subset, self.top_k)

            for key in a2f:
                a2f_acc[key].append(a2f[key])
                f2a_acc[key].append(f2a[key])

        # Compute final results
        results = {}
        for key in a2f_acc:
            results[f"A2F/{key}"] = torch.stack(a2f_acc[key]).mean()
            results[f"F2A/{key}"] = torch.stack(f2a_acc[key]).mean()

        return results


if __name__ == "__main__":
    print("Testing ClassifierSkillMetrics...")
    torch.manual_seed(42)

    # Test ClassifierSkillMetrics
    metrics = ClassifierSkillMetrics()
    batch_size = 100
    num_features = 10
    preds = torch.sigmoid(torch.randn(batch_size, num_features) * 0.5)
    targets = torch.zeros(batch_size, num_features)
    for i in range(num_features):
        baseline_rate = 0.1 + 0.8 * torch.rand(1).item()
        targets[:, i] = torch.bernoulli(
            torch.full((batch_size,), baseline_rate))

    metrics.update(preds, targets)
    results = metrics.compute()
    print(f"Number of features: {num_features}")
    print("\nComputed classifier metrics:")
    for metric_name, value in results.items():
        print(f"  {metric_name}: {value:.4f}")
   
    comprehensive_metrics = ContrastiveMetrics(
        subsample_size=50, min_subsets=3)

    # Simulate multiple validation batches
    for batch_idx in range(3):
        batch_size = 20
        embedding_dim = 128

        # Create random embeddings
        audio_emb = F.normalize(torch.randn(batch_size, embedding_dim), dim=1)
        frame_emb = F.normalize(torch.randn(batch_size, embedding_dim), dim=1)

        # Create indices (assuming each audio matches with its corresponding frame)
        idx = torch.arange(batch_size) + batch_idx * batch_size

        comprehensive_metrics.update(audio_emb, frame_emb, idx)

    comprehensive_results = comprehensive_metrics.compute()
    print(f"Processed {3} batches of size {batch_size}")
    print("\nComputed comprehensive contrastive metrics:")
    for metric_name, value in comprehensive_results.items():
        print(f"  {metric_name}: {value:.4f}")

    print("\nAll tests completed successfully!")
