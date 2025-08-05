import cv2
import torch
from torch.utils.data import Dataset

class CustomDataset(Dataset):
    def __init__(self, crop_size, grid_crop, list_file, max_dim=None, aug=None):
        self.img_list = []
        self.mask_list = []
        with open(list_file, 'r') as f:
            for line in f:
                img_path, mask_path = line.strip().split()
                self.img_list.append(img_path)
                self.mask_list.append(mask_path)
        self.aug = aug
        self.crop_size = crop_size  # Should be a tuple like (512, 512)
        self.grid_crop = grid_crop
        self.max_dim = max_dim

    def __len__(self):
        return len(self.img_list)

    def get_img(self, idx):
        img = cv2.imread(self.img_list[idx])
        mask = cv2.imread(self.mask_list[idx], 0)

        if img is None:
            raise FileNotFoundError(f"Image not found: {self.img_list[idx]}")
        if mask is None:
            raise FileNotFoundError(f"Mask not found: {self.mask_list[idx]}")

        # Optional resize to max dimension
        if self.max_dim is not None:
            h, w = img.shape[:2]
            scale = self.max_dim / max(h, w)
            if scale < 1.0:
                img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_LINEAR)
                mask = cv2.resize(mask, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_NEAREST)

        # ✅ Resize to crop_size to make all images the same size
        if self.crop_size is not None:
            img = cv2.resize(img, self.crop_size, interpolation=cv2.INTER_LINEAR)
            mask = cv2.resize(mask, self.crop_size, interpolation=cv2.INTER_NEAREST)

        # Optional augmentations (e.g., Albumentations)
        if self.aug is not None:
            augmented = self.aug(image=img, mask=mask)
            img = augmented['image']
            mask = augmented['mask']

        img = img.transpose(2, 0, 1)  # HWC -> CHW
        img = torch.from_numpy(img).float() / 255.0  # Convert to float and normalize

        mask = torch.from_numpy(mask).long()

        return img, mask

    def get_img_name(self, idx):
        return self.img_list[idx]
