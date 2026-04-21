import numpy as np
import torch
from sklearn.metrics import precision_recall_fscore_support


def calculate_metrics(output, labels):
    _, preds = torch.max(output, 1)
    preds = preds.view(-1).cpu().numpy()
    labels = labels.view(-1).cpu().numpy()

    ious = []
    for cls in range(2):
        mask_true = labels == cls
        mask_pred = preds == cls
        intersection = np.logical_and(mask_true, mask_pred).sum()
        union = np.logical_or(mask_true, mask_pred).sum()
        iou_cls = intersection / (union + 1e-10)
        ious.append(iou_cls)

    miou = np.mean(ious)
    accuracy = np.mean(preds == labels)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels,
        preds,
        average="binary",
        zero_division=0,
    )
    dice = 2 * np.sum(preds * labels) / (np.sum(preds) + np.sum(labels) + 1e-10)

    return {
        "accuracy": accuracy,
        "miou": miou,
        "iou_bg": ious[0],
        "iou_target": ious[1],
        "dice": dice,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }
