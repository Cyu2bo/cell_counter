import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from scipy.ndimage import label

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

import albumentations as A
from albumentations.pytorch import ToTensorV2

# -------------------------
# ここからモデル定義
# -------------------------
class UNet(nn.Module):
    def __init__(self):
        super().__init__()

        def conv_block(in_channels, out_channels):
            return nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_channels, out_channels, 3, padding=1),
                nn.ReLU(inplace=True)
            )

        self.enc1 = conv_block(1, 64)
        self.enc2 = conv_block(64, 128)
        self.enc3 = conv_block(128, 256)

        self.pool = nn.MaxPool2d(2)

        self.up2 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.dec2 = conv_block(256, 128)

        self.up1 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec1 = conv_block(128, 64)

        self.out_conv = nn.Conv2d(64, 1, kernel_size=1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))

        d2 = self.up2(e3)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))

        d1 = self.up1(d2)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))

        out = torch.sigmoid(self.out_conv(d1))
        return out

# -------------------------
# ここから推論用ロード
# -------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = UNet().to(device)
model.load_state_dict(torch.load("unet_trained.pth", map_location=device))
model.eval()

# -------------------------
# ここから細胞数カウント関数
# -------------------------
def count_cells(mask_tensor, threshold=0.5):
    mask_np = mask_tensor.detach().cpu().numpy()
    binary_mask = (mask_np > threshold).astype(np.uint8)
    labeled_mask, num_features = label(binary_mask)
    return num_features, labeled_mask

# -------------------------
# 推論用 Dataset クラス
# -------------------------
class CellSegTestDataset(Dataset):
    def __init__(self, image_dir, transform=None):
        self.image_dir = image_dir
        self.image_names = sorted(os.listdir(image_dir))
        self.transform = transform
        
    def __len__(self):
        return len(self.image_names)
    
    def __getitem__(self, idx):
        img_path = os.path.join(self.image_dir, self.image_names[idx])
        image = np.array(Image.open(img_path).convert("L"))

        if self.transform:
            augmented = self.transform(image=image)
            image = augmented['image']
        else:
            image = torch.from_numpy(image).unsqueeze(0).float() / 255.0

        return image, self.image_names[idx]

# -------------------------
# 推論用 transform（学習時と同じ正規化）
# -------------------------
val_transform = A.Compose([
    A.LongestMaxSize(max_size=512),
    A.PadIfNeeded(min_height=512, min_width=512, border_mode=0, value=0),
    A.Normalize(mean=(0.5,), std=(0.5,)),
    ToTensorV2()
])

# -------------------------
# 顕微鏡画像フォルダから一括カウント
# -------------------------

# 画像フォルダの指定（test_images フォルダを例とする）
test_image_dir = "test_images"

# Dataset & DataLoader
test_dataset = CellSegTestDataset(test_image_dir, transform=val_transform)
test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)

# 結果保存用
results = []

# 推論ループ
for images, names in test_loader:
    images = images.to(device)
    with torch.no_grad():
        outputs = model(images)
    mask_tensor = outputs.squeeze(0).cpu()

    num_cells, labeled_mask = count_cells(mask_tensor, threshold=0.94)
    print(f"{names[0]}: 検出された細胞数 = {num_cells}")
    results.append((names[0], num_cells))

    # 可視化（任意）
    plt.figure(figsize=(8, 4))
    plt.subplot(1, 2, 1)
    plt.title("Predicted Mask")
    plt.imshow(mask_tensor.squeeze(), cmap="gray")
    plt.subplot(1, 2, 2)
    plt.title("Labeled Cells")
    plt.imshow(labeled_mask, cmap="nipy_spectral")
    plt.show()

    # -------------------------
    # マスク画像の保存（追加部分）
    # -------------------------
    save_dir = "predicted_masks"
    os.makedirs(save_dir, exist_ok=True)
    mask_image = (mask_tensor.squeeze().numpy() * 255).astype(np.uint8)
    Image.fromarray(mask_image).save(os.path.join(save_dir, f"{names[0]}_mask.png"))

# Excelに出力
df = pd.DataFrame(results, columns=["filename", "cell_count"])
df.to_excel("cell_count_results.xlsx", index=False)
print("cell_count_results.xlsx に出力しました。")

# # CSVに出力
# df = pd.DataFrame(results, columns=["filename", "cell_count"])
# df.to_csv("cell_count_results.csv", index=False)
# print("cell_count_results.csv に出力しました。")

