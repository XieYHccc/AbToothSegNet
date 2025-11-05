import os
import torch
import torch.nn.functional as F
from torch import nn
from sklearn.neighbors import KDTree

from AbToothSegNet.utils.pointops_utils import pc_normalize, farthest_point_sample_torch

def tensors_to_numpy(obj):
    """
    Recursively convert all torch.Tensors in a nested structure to numpy.ndarray.

    Args:
        obj: A tensor, or a nested structure (list, tuple, dict) containing tensors.

    Returns:
        The same structure with all tensors converted to NumPy arrays.
    """
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().numpy()  # Safely convert tensor to numpy
    elif isinstance(obj, dict):
        return {k: tensors_to_numpy(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [tensors_to_numpy(v) for v in obj]
    elif isinstance(obj, tuple):
        return tuple(tensors_to_numpy(v) for v in obj)
    else:
        return obj  # Non-tensor, return as-is


class BaseModel(nn.Module):
    def __init__(self, cfg):
        super(BaseModel, self).__init__()
        self.cfg = cfg

    def forward(self, inputs):
        """
        Args:
            inputs: input tensor
        Returns:
            Dict[str, torch.Tensor]
        """
        raise NotImplementedError

    def compute_loss(self, outputs, targets):
        """
        Args:
            outputs: Dict[str, torch.Tensor]
            targets: ground truth labels
        Returns:
            LossMap

        """
        raise NotImplementedError

    def step(self, inputs, targets):
        """
        Args:
            inputs: input tensor
            targets: ground truth labels
        Returns:
            LossMap

        """
        raise NotImplementedError

    @torch.no_grad()
    def predict(self, vert_arr, jaw_type):
        """
        Args:
            vert_arr (np.ndarray): (N, 6), position + normal
            jaw_type (str): upper or lower
        Returns:
            outputs (dict): with key in output names
        """
        # normalize and downsample
        vert_arr[:, :3] = pc_normalize(vert_arr[:, :3])
        samples_indexes = farthest_point_sample_torch(vert_arr[:, :3], 16000)
        original_feat = vert_arr.copy().astype("float32")
        sampled_feat = original_feat[samples_indexes]

        sampled_feat_cuda = torch.from_numpy(sampled_feat)
        sampled_feat_cuda = sampled_feat_cuda.permute(1, 0)
        sampled_feat_cuda = sampled_feat_cuda.unsqueeze(0)
        sampled_feat_cuda = sampled_feat_cuda.cuda()

        # run model
        was_training = self.training
        self.eval()
        outputs = self.forward(sampled_feat_cuda)
        if "pred_cls" in outputs:
            outputs["labels"] = self.postprocess(outputs["pred_cls"])
        if was_training: self.train()

        results = tensors_to_numpy(outputs)

        # interpolation to original point cloud
        tree = KDTree(sampled_feat[:, :3], leaf_size=2)
        near_points = tree.query(original_feat[:,:3], k=1, return_distance=False)
        if "labels" in outputs:
            labels = outputs["labels"].squeeze()[near_points.reshape(-1)]
            # map label from 0-16 to fdi system
            labels[labels>=9] += 2
            labels[labels>0] += 10
            if jaw_type == "lower":
                labels[labels>0] += 20
            elif jaw_type == "upper":
                pass
            else:
                raise "Jaw type error"
            results["labels"] = labels

        return results

    def load(self):
        self.load_state_dict(torch.load(self.cfg["checkpoint_path"] + ".h5"))

    def save(self, phase):
        if not os.path.exists(os.path.dirname(self.cfg["checkpoint_path"])):
            os.makedirs(os.path.dirname(self.cfg["checkpoint_path"]), exist_ok=True)

        if phase == "train":
            torch.save(self.state_dict(), self.cfg["checkpoint_path"] + ".h5")
        elif phase == "val":
            torch.save(self.state_dict(), self.cfg["checkpoint_path"] + "_val.h5")
        else:
            raise "phase is something unknown"

    def postprocess(self, cls_pred):
        probs = F.softmax(cls_pred, dim=1)
        pred_labels = probs.argmax(axis=1)
        pred_labels = pred_labels.cpu().detach().numpy()
        batch_size = pred_labels.shape[0]
        pred_labels.reshape(batch_size, 16000, 1)
        return pred_labels
