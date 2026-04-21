import argparse
import os

import pandas as pd
import torch
import torch.nn.functional as F
from torch.optim import Adam
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm

from dataset import MyTransform, SentinelDataset, load_dataset_paths
from metrics import calculate_metrics
from model import MOCANet
from utils import extract_model_state_dict, load_checkpoint, resolve_device, set_random_seed


def build_argparser():
    parser = argparse.ArgumentParser(description="Train MOCA-Net on Sentinel-2 RTS data.")
    parser.add_argument("--base-dir", required=True, help="Dataset root directory.")
    parser.add_argument("--image-folder-name", default="images")
    parser.add_argument("--mask-folder-name", default="masks")
    parser.add_argument("--negative-folder-name", default="negative_images")
    parser.add_argument("--output-root", default="runs")
    parser.add_argument("--run-name", default="moca_seed42")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--num-classes", type=int, default=2)
    parser.add_argument("--train-split", type=float, default=0.7)
    parser.add_argument("--val-split", type=float, default=0.2)
    parser.add_argument("--test-split", type=float, default=0.1)
    parser.add_argument("--device", default="auto")
    return parser


def train_one_epoch(model, dataloader, optimizer, device):
    model.train()
    running_loss = 0.0
    for images, masks in tqdm(dataloader, desc="Training"):
        images, masks = images.to(device), masks.to(device)
        masks = torch.squeeze(masks, 1)

        optimizer.zero_grad()
        output = model(images)
        loss = F.cross_entropy(output, masks.long(), ignore_index=255)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        running_loss += loss.item()
    return running_loss / len(dataloader)


def evaluate(model, dataloader, device):
    model.eval()
    running_loss = 0.0
    total_metrics = {
        "accuracy": 0,
        "miou": 0,
        "iou_bg": 0,
        "iou_target": 0,
        "dice": 0,
        "precision": 0,
        "recall": 0,
        "f1": 0,
    }

    with torch.no_grad():
        for images, masks in tqdm(dataloader, desc="Evaluating"):
            images, masks = images.to(device), masks.to(device)
            masks = torch.squeeze(masks, 1)
            output = model(images)
            loss = F.cross_entropy(output, masks.long(), ignore_index=255)
            running_loss += loss.item()

            metrics = calculate_metrics(output, masks)
            for key, value in metrics.items():
                total_metrics[key] += value

    for key in total_metrics:
        total_metrics[key] /= len(dataloader)

    return running_loss / len(dataloader), total_metrics


def main(args):
    output_dir = os.path.join(args.output_root, args.run_name)
    os.makedirs(output_dir, exist_ok=True)

    set_random_seed(args.seed)
    device = resolve_device(args.device)
    image_size = (args.image_size, args.image_size)

    image_dir = os.path.join(args.base_dir, args.image_folder_name)
    mask_dir = os.path.join(args.base_dir, args.mask_folder_name)
    negative_dir = os.path.join(args.base_dir, args.negative_folder_name)

    model_save_path = os.path.join(output_dir, "best_model.pth")
    training_metrics_path = os.path.join(output_dir, "training_metrics.csv")
    final_training_metrics_path = os.path.join(output_dir, "final_training_metrics.csv")
    test_results_pth_path = os.path.join(output_dir, "test_results.pth")
    test_results_csv_path = os.path.join(output_dir, "test_results.csv")

    print(f"Using device: {device}")
    print(f"Seed: {args.seed}")
    print(f"Output dir: {output_dir}")

    image_paths, mask_paths, negative_image_paths = load_dataset_paths(image_dir, mask_dir, negative_dir)
    transforms = MyTransform(image_size)
    dataset = SentinelDataset(
        image_paths=image_paths,
        mask_paths=mask_paths,
        negative_image_paths=negative_image_paths,
        image_size=image_size,
        transform=transforms,
    )

    total_size = len(dataset)
    train_size = int(total_size * args.train_split)
    val_size = int(total_size * args.val_split)
    test_size = total_size - train_size - val_size

    train_dataset, val_dataset, test_dataset = random_split(
        dataset,
        [train_size, val_size, test_size],
        generator=torch.Generator().manual_seed(args.seed),
    )

    print("\nDataset splits:")
    print(f"Train: {train_size} samples")
    print(f"Validation: {val_size} samples")
    print(f"Test: {test_size} samples")

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )

    model = MOCANet(args.num_classes, pretrained=True).to(device)
    optimizer = Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=5,
    )

    best_val_loss = float("inf")
    early_stopping_counter = 0
    early_stopping_patience = 10
    history = {
        "epoch": [],
        "train_loss": [],
        "val_loss": [],
        "val_accuracy": [],
        "val_miou": [],
        "val_iou_bg": [],
        "val_iou_target": [],
        "val_dice": [],
        "val_precision": [],
        "val_recall": [],
        "val_f1": [],
        "learning_rate": [],
    }

    for epoch in range(args.epochs):
        print(f"\nEpoch {epoch + 1}/{args.epochs}")
        print("-" * 50)

        train_loss = train_one_epoch(model, train_loader, optimizer, device)
        val_loss, val_metrics = evaluate(model, val_loader, device)
        scheduler.step(val_loss)
        current_lr = optimizer.param_groups[0]["lr"]

        history["epoch"].append(epoch + 1)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_accuracy"].append(val_metrics["accuracy"])
        history["val_miou"].append(val_metrics["miou"])
        history["val_iou_bg"].append(val_metrics["iou_bg"])
        history["val_iou_target"].append(val_metrics["iou_target"])
        history["val_dice"].append(val_metrics["dice"])
        history["val_precision"].append(val_metrics["precision"])
        history["val_recall"].append(val_metrics["recall"])
        history["val_f1"].append(val_metrics["f1"])
        history["learning_rate"].append(current_lr)

        pd.DataFrame(history).to_csv(training_metrics_path, index=False)

        print(f"\nLR: {current_lr:.2e}")
        print(f"Train loss: {train_loss:.4f}")
        print(f"Val loss: {val_loss:.4f}")
        print("\nValidation Metrics:")
        print(f"Accuracy: {val_metrics['accuracy']:.4f}")
        print(f"Mean IOU: {val_metrics['miou']:.4f}")
        print(f"Background IOU: {val_metrics['iou_bg']:.4f}")
        print(f"Target IOU: {val_metrics['iou_target']:.4f}")
        print(f"Dice: {val_metrics['dice']:.4f}")
        print(f"Precision: {val_metrics['precision']:.4f}")
        print(f"Recall: {val_metrics['recall']:.4f}")
        print(f"F1: {val_metrics['f1']:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_dict = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "val_loss": val_loss,
                "val_metrics": val_metrics,
                "history": history,
            }
            torch.save(save_dict, model_save_path)
            print(f"\nModel saved: Improved val loss to {best_val_loss:.4f}")
            early_stopping_counter = 0
        else:
            early_stopping_counter += 1
            print(f"\nEarly stopping counter: {early_stopping_counter}/{early_stopping_patience}")

        if early_stopping_counter >= early_stopping_patience:
            print(f"\nEarly stopping triggered after {epoch + 1} epochs")
            break

    pd.DataFrame(history).to_csv(final_training_metrics_path, index=False)

    print("\nLoading best model for testing...")
    checkpoint = load_checkpoint(model_save_path, device)
    model.load_state_dict(extract_model_state_dict(checkpoint))

    test_loss, test_metrics = evaluate(model, test_loader, device)
    print("\nFinal Test Results:")
    print(f"Test loss: {test_loss:.4f}")
    print(f"Accuracy: {test_metrics['accuracy']:.4f}")
    print(f"Mean IOU: {test_metrics['miou']:.4f}")
    print(f"Background IOU: {test_metrics['iou_bg']:.4f}")
    print(f"Target IOU: {test_metrics['iou_target']:.4f}")
    print(f"Dice: {test_metrics['dice']:.4f}")
    print(f"Precision: {test_metrics['precision']:.4f}")
    print(f"Recall: {test_metrics['recall']:.4f}")
    print(f"F1: {test_metrics['f1']:.4f}")

    results = {
        "test_loss": test_loss,
        "test_metrics": test_metrics,
        "best_val_loss": best_val_loss,
        "final_lr": optimizer.param_groups[0]["lr"],
        "training_history": history,
    }
    torch.save(results, test_results_pth_path)

    test_results_df = pd.DataFrame(
        {
            "metric": [
                "test_loss",
                "accuracy",
                "miou",
                "iou_bg",
                "iou_target",
                "dice",
                "precision",
                "recall",
                "f1",
                "best_val_loss",
                "final_lr",
            ],
            "value": [
                test_loss,
                test_metrics["accuracy"],
                test_metrics["miou"],
                test_metrics["iou_bg"],
                test_metrics["iou_target"],
                test_metrics["dice"],
                test_metrics["precision"],
                test_metrics["recall"],
                test_metrics["f1"],
                best_val_loss,
                optimizer.param_groups[0]["lr"],
            ],
        }
    )
    test_results_df.to_csv(test_results_csv_path, index=False)


if __name__ == "__main__":
    parser = build_argparser()
    main(parser.parse_args())
