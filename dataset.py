import os
import random
import re

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import functional as TF


class SentinelDataset(Dataset):
    def __init__(self, image_paths, mask_paths, negative_image_paths, image_size, transform=None):
        self.positive_pairs = list(zip(image_paths, mask_paths))
        self.negative_images = list(negative_image_paths)
        self.image_size = image_size
        self.transform = transform

    def __len__(self):
        return len(self.positive_pairs) + len(self.negative_images)

    def __getitem__(self, idx):
        if idx < len(self.positive_pairs):
            image_path, mask_path = self.positive_pairs[idx]
            image = Image.open(image_path).convert("RGB")
            mask = Image.open(mask_path).convert("L")
        else:
            negative_idx = idx - len(self.positive_pairs)
            image = Image.open(self.negative_images[negative_idx]).convert("RGB")
            mask = Image.fromarray(np.zeros(self.image_size, dtype=np.uint8))

        if self.transform is not None:
            image, mask = self.transform(image, mask)
        return image, mask


class MyTransform:
    def __init__(self, image_size):
        self.image_size = image_size

    def __call__(self, image, mask):
        image = TF.resize(image, self.image_size)
        mask = TF.resize(mask, self.image_size)

        if torch.rand(1) < 0.5:
            image = TF.hflip(image)
            mask = TF.hflip(mask)

        if torch.rand(1) < 0.5:
            image = TF.vflip(image)
            mask = TF.vflip(mask)

        angle = torch.randint(-30, 30, (1,)).item()
        image = TF.rotate(image, angle)
        mask = TF.rotate(mask, angle)

        image = TF.to_tensor(image)
        image = TF.normalize(image, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        mask = TF.to_tensor(mask) > 0.5
        return image, mask


def file_id(filename):
    match = re.search(r"\d+", filename)
    if not match:
        raise ValueError(f"Cannot extract numeric id from filename: {filename}")
    return int(match.group())


def load_dataset_paths(image_dir, mask_dir, negative_dir):
    image_files = sorted([name for name in os.listdir(image_dir) if name.endswith(".png")], key=file_id)
    mask_files = sorted([name for name in os.listdir(mask_dir) if name.endswith(".png")], key=file_id)
    negative_files = sorted([name for name in os.listdir(negative_dir) if name.endswith(".png")], key=file_id)

    image_ids = [file_id(name) for name in image_files]
    mask_ids = [file_id(name) for name in mask_files]
    if image_ids != mask_ids:
        mismatches = [
            (image_name, mask_name)
            for image_name, mask_name, image_id, mask_id in zip(image_files, mask_files, image_ids, mask_ids)
            if image_id != mask_id
        ]
        raise ValueError(f"Image/mask id mismatch. First mismatches: {mismatches[:10]}")

    image_paths = [os.path.join(image_dir, name) for name in image_files]
    mask_paths = [os.path.join(mask_dir, name) for name in mask_files]
    negative_image_paths = [os.path.join(negative_dir, name) for name in negative_files]

    print(f"Found {len(image_paths)} positive samples and {len(negative_image_paths)} negative samples")
    return image_paths, mask_paths, negative_image_paths
