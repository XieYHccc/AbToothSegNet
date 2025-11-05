import torch
import torch.nn.functional as F


from AbToothSegNet.models.pointnet2_utils import square_distance

def masked_distance_loss(pred_distance, sample_xyz, centroid, centroid_exist_mask):
    """
    Args:
        pred_distance (torch.Tensor): [B, num_points], predicted distance from each sample point to the nearest ground truth centroid
        sample_xyz (torch.Tensor): [B, 3, num_points], 3D coordinates of sampled points
        centroid (torch.Tensor): [B, 3, max_centroids], padded ground truth centroid coordinates
        centroid_exist_mask (torch.Tensor): [B, max_centroids], binary mask indicating valid centroids (1 = valid, 0 = padded)

    Returns:
        loss (torch.Tensor): scalar smooth L1 loss between predicted and actual nearest centroid distances
    """
    B, _, N = sample_xyz.shape
    _, _, M = centroid.shape
    sample_xyz = sample_xyz.permute(0, 2, 1)
    centroid = centroid.permute(0, 2, 1)
    
    # Compute squared distances between each sample point and each centroid -> [B, N, M]
    dists = square_distance(sample_xyz, centroid)
    # Apply mask: assign large distance to invalid (padded) centroids
    invalid_mask = (1 - centroid_exist_mask).bool().unsqueeze(1)  # [B, 1, M]
    dists.masked_fill_(invalid_mask, float('inf'))
    # Get the square root of the minimum valid distance for each point -> [B, N]
    min_dists = torch.sqrt(dists.min(dim=-1).values)
    # Compute Smooth L1 loss between predicted and actual distances
    loss = torch.nn.functional.smooth_l1_loss(pred_distance, min_dists)
    return loss


def distance_loss(pred_distance, sample_xyz, centroid):
    pred_distance = pred_distance.view(-1, sample_xyz.shape[2])
    sample_xyz = sample_xyz.permute(0,2,1)
    centroid = centroid.permute(0,2,1)
    dists = square_distance(sample_xyz, centroid)
    sorted_dists, _ = dists.sort(dim=-1)
    min_dists = sorted_dists[:, :, 0]
    min_dists = torch.sqrt(min_dists)
    loss = torch.nn.functional.smooth_l1_loss(pred_distance, min_dists)
    return loss

def distance_loss_single(pred_distance, sample_xyz, centroids):
    """
    计算单个 batch 的距离损失。

    Args:
        pred_distance (Tensor): [N] 或 [1, N]
            模型预测的每个点到最近质心的距离。
        sample_xyz (Tensor): [3, N]
            点云坐标 (x, y, z)。
        centroids (Tensor): [M, 3]
            当前样本中 M 个质心坐标。

    Returns:
        loss (Tensor): scalar Smooth L1 loss。
    """
    if pred_distance.dim() == 1:
        pred_distance = pred_distance.unsqueeze(0)  # [1, N]

    # 转换形状：[1, N, 3] & [1, M, 3]
    sample_xyz = sample_xyz.T.unsqueeze(0)   # [1, N, 3]
    centroids = centroids.unsqueeze(0)       # [1, M, 3]

    # 计算点到质心的平方距离矩阵：[1, N, M]
    dists = torch.cdist(sample_xyz, centroids, p=2)  # Euclidean distance
    min_dists = dists.min(dim=-1).values.squeeze(0)  # [N]

    # Smooth L1 损失
    loss = F.smooth_l1_loss(pred_distance.squeeze(0), min_dists)
    return loss

def centroid_dist_loss_single(pred_offset, sample_xyz, distance, centroids):
    """
    计算单个 batch 的预测质心与 GT 质心的双向距离损失。
    类似 Chamfer Distance，但仅在一定距离阈值内计算。

    Args:
        pred_offset: [3, N]
            每个点预测的偏移向量。
        sample_xyz: [3, N]
            原始点云坐标。
        distance: [N]
            预测的点到质心的距离（用于构建 mask）。
        centroids: [M, 3]
            GT 质心坐标。

    Returns:
        loss (Tensor): scalar
    """
    # [N, 3]
    pred_centroid = (sample_xyz + pred_offset).T
    sample_xyz = sample_xyz.T  # [N, 3]

    # --- (1) 从预测点（偏移后）到 GT 质心的距离 ---
    pred_ct_dists = torch.cdist(pred_centroid.unsqueeze(0), centroids.unsqueeze(0)).squeeze(0)  # [N, M]
    min_pred_ct_dists = pred_ct_dists.min(dim=-1).values  # [N]

    # 使用 mask：只考虑距离阈值内的预测点
    mask_pred = (distance <= 0.2).view(-1)
    if mask_pred.any():
        loss_pred_to_ct = min_pred_ct_dists[mask_pred].mean()
    else:
        loss_pred_to_ct = min_pred_ct_dists.mean()  # fallback

    # --- (2) 从 GT 质心到最近预测质心的距离（对称项） ---
    ct_dists = torch.cdist(centroids.unsqueeze(0), pred_centroid.unsqueeze(0)).squeeze(0)  # [M, N]
    min_ct_dists = ct_dists.min(dim=-1).values  # [M]

    mask_ct = min_ct_dists <= 0.2
    if mask_ct.any():
        loss_ct_to_pred = min_ct_dists[mask_ct].mean()
    else:
        loss_ct_to_pred = min_ct_dists.mean()

    # --- (3) 双向平均 ---
    loss = loss_pred_to_ct + loss_ct_to_pred
    return loss


def chamfer_distance_loss_single(pred_offset, sample_xyz, centroids):
    """
    计算单个 batch 的改进 Chamfer 距离损失：
    使用预测质心与最近两个 GT 质心的距离比 (d1/d2)。

    Args:
        pred_offset: [3, N]
            每个点的预测偏移向量。
        sample_xyz: [3, N]
            原始点云坐标。
        centroids: [M, 3]
            GT 质心坐标。

    Returns:
        loss (Tensor): scalar
    """
    # [N, 3]
    pred_centroid = (sample_xyz + pred_offset).T
    centroids = centroids  # [M, 3]

    # --- 1.计算预测质心到所有 GT 质心的距离 ---
    dists = torch.cdist(pred_centroid.unsqueeze(0), centroids.unsqueeze(0)).squeeze(0)  # [N, M]

    # --- 2️.对每个预测点，找到最近两个 GT 质心的距离 ---
    sorted_dists, _ = torch.sort(dists, dim=-1)  # [N, M]
    if sorted_dists.shape[1] < 2:
        # 如果 GT 质心数量 < 2，退化为 d1
        min_two = torch.cat([sorted_dists, sorted_dists[:, :1]], dim=-1)
    else:
        min_two = sorted_dists[:, :2]  # [N, 2]

    # --- 3.Mask：只保留最近 GT 质心距离 < 0.2 的点 ---
    mask = min_two[:, 0] <= 0.2

    # --- 4.计算距离比 ratio = d1 / d2 ---
    # 防止除 0
    ratio = min_two[:, 0] / (min_two[:, 1].clamp_min(1e-12))
    ratio_masked = ratio[mask]

    # --- 5.平均损失 ---
    if ratio_masked.numel() > 0:
        loss = ratio_masked.mean()
    else:
        loss = ratio.mean()  # fallback

    return loss