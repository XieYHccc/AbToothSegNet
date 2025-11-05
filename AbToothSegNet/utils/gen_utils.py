import os
import json

import trimesh
import numpy as np
import open3d as o3d

def load_json(file_path):
    with open(file_path, "r") as st_json:
        return json.load(st_json)


def load_txt(file_path):
    with open(file_path, "r") as st_txt:
        return [line.strip() for line in st_txt]


def get_jaw_type_from_path(path):
    list = os.path.basename(path).split('.')[0].split("_")
    return list[1]


class NpEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super(NpEncoder, self).default(obj)


def save_predicted_labels(output_path, patient_id, jaw_type, labels):
    pred_output = {
        'id_patient': patient_id,
        'jaw': jaw_type,
        'labels': labels,
    }
    with open(output_path, 'w') as fp:
        json.dump(pred_output, fp, cls=NpEncoder)


def load_mesh(file_path):
    """
    Load a 3D mesh file and return a combined array of vertex positions and normals.

    Args:
        file_path (str): Path to the 3D mesh file (e.g., .ply, .obj, .stl).

    Returns:
        np.ndarray: A (N, 6) array where each row contains a vertex's
                    3D position [x, y, z] and its normal vector [nx, ny, nz].
    """
    mesh = trimesh.load_mesh(file_path, process=False, maintain_order=True)
    pos_array = np.array(mesh.vertices)
    normal_array = np.array(mesh.vertex_normals)
    concat = np.concatenate([pos_array, normal_array], axis=1)
    return concat


def load_mesh_o3d(mesh_path, only_tooth_crop=False):
    mesh = o3d.io.read_triangle_mesh(mesh_path)
    mesh.remove_duplicated_vertices()
    mesh.remove_degenerate_triangles()
    mesh.remove_unreferenced_vertices()

    if only_tooth_crop:
        cluster_idxes, cluster_nums, _ = mesh.cluster_connected_triangles()
        cluster_idxes = np.asarray(cluster_idxes)
        cluster_nums = np.asarray(cluster_nums)
        tooth_cluster_num = np.argmax(cluster_nums)
        mesh.remove_triangles_by_mask(cluster_idxes != tooth_cluster_num)
    return mesh


def map_fdi_to_flat_label(labels, jaw_type):
    """
    Map FDI dental numbering labels to flat indices in the range [0, 16),
    suitable for model training or visualization. 0 is gingiva.

    Args:
        labels (np.ndarray): An array of FDI tooth labels (e.g., 11, 42, etc.).
        jaw_type (str): Either 'upper' or 'lower' to distinguish between arches.

    Returns:
        np.ndarray: An array of mapped labels in the range [0, 16),
                    where label 0 may also represent gingiva or background.
    """

    labels = labels.copy()
    if jaw_type == 'lower':
        labels -= 20
    labels[labels // 10 == 1] %= 10
    labels[labels // 10 == 2] = (labels[labels // 10 == 2] % 10) + 8
    labels[labels < 0] = 0

    return labels

def read_txt_obj_ls(path, ret_mesh=False, use_tri_mesh=False):
    # In some cases, trimesh can change vertex order
    if use_tri_mesh:
        tri_mesh_loaded_mesh = trimesh.load_mesh(path, process=False)
        vertex_ls = np.array(tri_mesh_loaded_mesh.vertices)
        tri_ls = np.array(tri_mesh_loaded_mesh.faces)+1
    else:
        f = open(path, 'r')
        vertex_ls = []
        tri_ls = []
        #vertex_color_ls = []
        while True:
            line = f.readline().split()
            if not line: break
            if line[0]=='v':
                vertex_ls.append(list(map(float,line[1:4])))
                #vertex_color_ls.append(list(map(float,line[4:7])))
            elif line[0]=='f':
                tri_verts_idxes = list(map(str,line[1:4]))
                if "//" in tri_verts_idxes[0]:
                    for i in range(len(tri_verts_idxes)):
                        tri_verts_idxes[i] = tri_verts_idxes[i].split("//")[0]
                tri_verts_idxes = list(map(int, tri_verts_idxes))
                tri_ls.append(tri_verts_idxes)
            else:
                continue
        f.close()

    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices = o3d.utility.Vector3dVector(vertex_ls)
    mesh.triangles = o3d.utility.Vector3iVector(np.array(tri_ls)-1)
    mesh.compute_vertex_normals()

    norms = np.array(mesh.vertex_normals)

    vertex_ls = np.array(vertex_ls)
    output = [np.concatenate([vertex_ls,norms], axis=1)]

    if ret_mesh:
        output.append(mesh)
    return output