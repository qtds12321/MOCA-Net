import argparse
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms import functional as TF

from model import MOCANet
from utils import extract_model_state_dict, load_checkpoint, resolve_device


def infer_folder(model_path, input_folder, save_dir, device="auto", limit=0):
    os.makedirs(save_dir, exist_ok=True)

    device = resolve_device(device)
    print(f"Using device: {device}")

    model = MOCANet(num_classes=2, pretrained=False)
    checkpoint = load_checkpoint(model_path, device)
    model.load_state_dict(extract_model_state_dict(checkpoint))
    model.to(device)
    model.eval()

    image_files = sorted(
        [name for name in os.listdir(input_folder) if name.lower().endswith((".png", ".jpg", ".jpeg"))]
    )
    if limit and limit > 0:
        image_files = image_files[:limit]

    total_images = len(image_files)
    print(f"Found {total_images} images to process")

    processed = 0
    with torch.no_grad():
        for idx, img_file in enumerate(image_files, 1):
            print(f"\nProcessing image {idx}/{total_images}: {img_file}")
            image_path = os.path.join(input_folder, img_file)
            image = Image.open(image_path).convert("RGB")
            original_size = image.size

            input_tensor = TF.to_tensor(image.resize((224, 224)))
            input_tensor = TF.normalize(
                input_tensor,
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            )
            input_tensor = input_tensor.unsqueeze(0).to(device)

            output = model(input_tensor)
            output = F.interpolate(output, size=original_size[::-1], mode="bilinear", align_corners=False)
            _, preds = torch.max(output, 1)
            mask = preds.cpu().numpy()[0]

            mask_image = Image.fromarray((mask * 255).astype(np.uint8))
            mask_save_path = os.path.join(save_dir, img_file)
            mask_image.save(mask_save_path)
            print(f"Saved to: {mask_save_path}")
            processed += 1

    print("\nAll images processed!")
    print(f"Processed images: {processed}")


def build_argparser():
    parser = argparse.ArgumentParser(description="Run MOCA-Net inference on a folder of images.")
    parser.add_argument(
        "--model-path",
        default=str(Path(__file__).with_name("moca.pth")),
        help="Path to the model checkpoint.",
    )
    parser.add_argument("--input-folder", required=True, help="Folder containing input images.")
    parser.add_argument("--save-dir", required=True, help="Folder used to save predicted masks.")
    parser.add_argument("--device", default="auto", help="Device string, for example cpu, cuda, or auto.")
    parser.add_argument("--limit", type=int, default=0, help="Optional limit on the number of images to process.")
    return parser


if __name__ == "__main__":
    parser = build_argparser()
    args = parser.parse_args()
    infer_folder(
        model_path=args.model_path,
        input_folder=args.input_folder,
        save_dir=args.save_dir,
        device=args.device,
        limit=args.limit,
    )
