import torch
import torch.nn as nn
import torch.nn.functional as F
from time import time
import numpy as np

import torch

def get_tooth_centroids(gt_coords, gt_seg_label, num_classes=16):
    """
    计算每个 batch 内各类别的质心坐标（支持 -1 忽略标签）。

    输入:
        gt_coords: [B, 3, N]
        gt_seg_label: [B, N] in (-1, 15)
    输出:
        centroids_list: List[Tensor], 每个元素 [K_b, 3]
        class_idx_list: List[Tensor], 每个元素 [K_b]
    """
    device = gt_coords.device
    dtype = gt_coords.dtype
    B, _, N = gt_coords.shape

    centroids_list = []
    class_idx_list = []

    for b in range(B):
        coords_b = gt_coords[b].T              # [N, 3]
        labels_b = gt_seg_label[b]             # [1, N]
        labels_b = labels_b.view(-1).long()    # [N]

        valid_mask = (labels_b >= 0) & (labels_b < num_classes)
        coords_valid = coords_b[valid_mask]
        labels_valid = labels_b[valid_mask]

        if labels_valid.numel() == 0:
            # 没有有效类别
            centroids_list.append(torch.empty((0, 3), device=device, dtype=dtype))
            class_idx_list.append(torch.empty((0,), device=device, dtype=torch.long))
            continue

        # 唯一类别
        unique_classes = labels_valid.unique(sorted=True)
        centroids_b = torch.stack([
            coords_valid[labels_valid == c].mean(dim=0) for c in unique_classes
        ], dim=0)

        centroids_list.append(centroids_b)      # [K_b, 3]
        class_idx_list.append(unique_classes)   # [K_b]

    return centroids_list, class_idx_list
