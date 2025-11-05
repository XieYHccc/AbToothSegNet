import torch
import numpy as np
from sklearn.neighbors import KDTree
from AbToothSegNet.external.pointops2.functions import pointops

def pc_normalize(pc):
    centroid = np.mean(pc, axis=0)
    pc = pc - centroid
    m = np.max(np.sqrt(np.sum(pc**2, axis=1)))
    pc = pc / m
    return pc

def farthest_point_sample(point, npoint):
    """
    Input:
        xyz: pointcloud data, [N, D]
        npoint: number of samples
    Return:
        centroids: sampled pointcloud index, [npoint, D]
    """
    N, D = point.shape
    xyz = point[:,:3]
    centroids = np.zeros((npoint,))
    distance = np.ones((N,)) * 1e10
    farthest = np.random.randint(0, N)
    for i in range(npoint):
        centroids[i] = farthest
        centroid = xyz[farthest, :]
        dist = np.sum((xyz - centroid) ** 2, -1)
        mask = dist < distance
        distance[mask] = dist[mask]
        farthest = np.argmax(distance, -1)
    point = point[centroids.astype(np.int32)]
    return point

def torch_to_numpy(cuda_arr):
    return cuda_arr.cpu().detach().numpy()

def farthest_point_sample_torch(points, npoint):
    if points.shape[0]<=npoint:
        raise "new fps error"
    points = torch.from_numpy(np.array(points)).type(torch.float).cuda()
    idx = pointops.furthestsampling(points, torch.tensor([points.shape[0]]).cuda().type(torch.int), torch.tensor([npoint]).cuda().type(torch.int))
    return torch_to_numpy(idx).reshape(-1)

def get_nearest_neighbor_idx(org_xyz, sampled_clusters, crop_num=4096):
    """
    Args:
        org_xyz => type np => B, N, 3
        sampled_clusters => type np => B, cluster_num, 3
    Retruns:
        return - B, cluster_num, 4096
    """
    cropped_all = []
    for batch_idx in range(org_xyz.shape[0]):
        cropped_points = []

        tree = KDTree(org_xyz[batch_idx,:,:], leaf_size=2)
        indexs = tree.query(sampled_clusters[batch_idx], k=crop_num, return_distance = False)
        cropped_all.append(indexs)
    return cropped_all

def get_indexed_features(features, cropped_indexes):
    """
    Args:
        features => type torch cuda/np => B, channel, N
        cropped indexes => type torch cuda/np => B, cluster_num, 4096
    Returns:
        cropped_item_ls => type torch cuda/np => new batch B, channel, 4096
    """
    cropped_item_ls = []
    for b_idx in range(len(cropped_indexes)):
        for cluster_idx in range(len(cropped_indexes[b_idx])):
            #cropped_point = torch.index_select(features[b_idx,:,:], 1, torch.tensor(cropped_indexes[b_idx][cluster_idx]).cuda())
            cropped_point = features[b_idx][:, cropped_indexes[b_idx][cluster_idx]]
            cropped_item_ls.append(cropped_point)
    if type(cropped_item_ls[0]) == torch.Tensor:
        cropped_item_ls = torch.stack(cropped_item_ls, dim=0)
    elif type(cropped_item_ls[0]) == np.ndarray:
        cropped_item_ls = np.stack(cropped_item_ls, axis=0)
    else:
        raise "someting unknwon type"
    return cropped_item_ls

def get_tooth_centroids_np(pos_arr, labels):
    """
    Args:
        pos_arr (np.ndarray): A (N, 3) array of 3D coordinates.
        labels (np.ndarray): A (N,) array of integer (0, 16) labels corresponding to each point. 
    Returns:
        centroids (np.ndarray): A (16, 3) array of centroid's 3D coordinates
        exists (torch.Tensor): A (16,) array of tooth's existing mask 
    """

    # -1 means gingiva, 0-15 means 16 tooth
    labels = labels[:] - 1
    gt_cent_coords = []
    gt_cent_exists = []
    for class_idx in range(0, 16):
        cls_cond = labels==class_idx
        
        cls_verts = pos_arr[cls_cond]
        if cls_verts.shape[0]==0:
            gt_cent_coords.append(np.array([-10,-10,-10]))
            gt_cent_exists.append(0)
        else:
            centroid = np.mean(cls_verts, axis=0)
            gt_cent_coords.append(centroid)
            gt_cent_exists.append(1)
    
    gt_cent_coords = np.concatenate(gt_cent_coords, axis=0)
    gt_cent_exists = np.array(gt_cent_exists)

def seg_label_to_cent_batch1(gt_coords, gt_seg_label):
    """
    gt_coords: (B, 3, N)
    gt_seg_label: (B, N)
    返回:
      gt_cent_coords: (B, 3, num_classes)
      gt_cent_exists: (B, num_classes)
    """
    B, _, N = gt_coords.shape
    device = gt_coords.device
    num_classes = 16

    gt_cent_coords = []
    gt_cent_exists = []

    for b in range(B):
        coords = gt_coords[b].permute(1, 0)   # (N, 3)
        labels = gt_seg_label[b]
        centroids = []
        exists = []

        for c in range(num_classes):
            mask = (labels == c).reshape(-1)
            pts = coords[mask]
            if pts.shape[0] == 0:
                centroids.append(torch.tensor([-10., -10., -10.], device=device))
                exists.append(torch.zeros(1, device=device))
            else:
                centroids.append(torch.mean(pts, dim=0))
                exists.append(torch.ones(1, device=device))

        centroids = torch.stack(centroids).T.unsqueeze(0)  # (1, 3, num_classes)
        exists = torch.stack(exists).view(1, -1)

        gt_cent_coords.append(centroids)
        gt_cent_exists.append(exists)

    gt_cent_coords = torch.cat(gt_cent_coords, dim=0)  # (B, 3, num_classes)
    gt_cent_exists = torch.cat(gt_cent_exists, dim=0)  # (B, num_classes)

    return gt_cent_coords, gt_cent_exists

def seg_label_to_cent(gt_coords, gt_seg_label):
    gt_coords = gt_coords.permute(0, 2, 1)
    gt_coords = gt_coords.reshape(-1, 3)
    gt_seg_label = gt_seg_label.view(-1)

    device = gt_coords.device

    gt_cent_coords = []
    gt_cent_exists = []
    for class_idx in range(0, 16):
        cls_cond = gt_seg_label == class_idx
        cls_sample_xyz = gt_coords[cls_cond, :]

        if cls_sample_xyz.shape[0] == 0:
            gt_cent_coords.append(torch.tensor([-10., -10., -10.], device=device))
            gt_cent_exists.append(torch.zeros(1, device=device))
        else:
            centroid = torch.mean(cls_sample_xyz, dim=0)
            gt_cent_coords.append(centroid)
            gt_cent_exists.append(torch.ones(1, device=device))

    gt_cent_coords = torch.stack(gt_cent_coords)
    gt_cent_coords = gt_cent_coords.view(1, *gt_cent_coords.shape)
    gt_cent_coords = gt_cent_coords.permute(0, 2, 1)
    gt_cent_exists = torch.stack(gt_cent_exists)
    gt_cent_exists = gt_cent_exists.view(1, -1)

    return gt_cent_coords, gt_cent_exists

import torch

def seg_label_to_cent_batch(gt_coords, gt_seg_label, num_classes=16, placeholder=-10.0):
    """
    计算每个 batch 内每个类别的质心坐标。
    支持 gt_seg_label 中存在 -1（表示忽略标签）。

    输入:
        gt_coords: [B, 3, N] 或 [B, N, 3]
        gt_seg_label: [B, N] 或 [B, 1, N] 或 [B, N, 1]
    输出:
        gt_cent_coords: [B, 3, num_classes]
        gt_cent_exists: [B, num_classes]
    """
    device = gt_coords.device
    dtype = gt_coords.dtype

    # ---- 1.统一坐标到 [B, N, 3] ----
    if gt_coords.shape[1] == 3:
        coords_bn3 = gt_coords.permute(0, 2, 1)  # [B,N,3]
    else:
        coords_bn3 = gt_coords  # 已经是 [B,N,3]
    B, N, _ = coords_bn3.shape

    # ---- 2.统一标签到 [B, N] ----
    if gt_seg_label.dim() == 3:
        if gt_seg_label.shape[1] == 1:
            idx = gt_seg_label[:, 0, :]
        elif gt_seg_label.shape[2] == 1:
            idx = gt_seg_label[:, :, 0]
        else:
            raise ValueError(f"Unexpected gt_seg_label shape: {gt_seg_label.shape}")
    else:
        idx = gt_seg_label
    idx = idx.long()

    # ---- 3.处理忽略标签 (-1) ----
    valid_mask = (idx >= 0) & (idx < num_classes)
    idx_safe = idx.clone()
    idx_safe[~valid_mask] = 0  # 临时把无效标签改成 0，以免 scatter 越界

    coords_safe = coords_bn3.clone()
    coords_safe[~valid_mask] = 0  # 忽略点设为 0，不会影响平均值

    # ---- 4.聚合求和、计数 ----
    sums = torch.zeros(B, num_classes, 3, device=device, dtype=dtype)
    counts = torch.zeros(B, num_classes, 1, device=device, dtype=dtype)

    sums.scatter_add_(dim=1, index=idx_safe.unsqueeze(-1).expand(-1, -1, 3), src=coords_safe)
    ones = torch.ones(B, N, 1, device=device, dtype=dtype)
    ones[~valid_mask.unsqueeze(-1)] = 0
    counts.scatter_add_(dim=1, index=idx_safe.unsqueeze(-1), src=ones)

    # ---- 5.计算质心 ----
    centroids = sums / counts.clamp_min(1.0)
    exists = (counts.squeeze(-1) > 0).to(dtype)

    # ---- 6.填充不存在类的占位坐标 ----
    mask = exists == 0
    if mask.any():
        centroids[mask] = torch.tensor([placeholder, placeholder, placeholder],
                                       device=device, dtype=dtype)

    # ---- 7.调整形状 ----
    gt_cent_coords = centroids.permute(0, 2, 1)  # [B,3,C]
    gt_cent_exists = exists                      # [B,C]
    return gt_cent_coords, gt_cent_exists
