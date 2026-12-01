"""Step 7：由点云生成三维模型（PLY / STL / OBJ）。

用法：python step7_mesh.py [--input output/pointcloud/000_raft.ply] [--depth 9] [--show]
流程：体素降采样 → 统计滤波去离群点 → 估计法向并朝向相机 → 泊松重建 → 删掉低密度面片 → 导出。
"""
import argparse

import numpy as np
import open3d as o3d

import config as C
from stereo_core import o3d_read, o3d_write   # 支持中文路径


def build_mesh(path, voxel=0.002, depth=9, density_q=0.05, log=print):
    pcd = o3d_read(o3d.io.read_point_cloud, path)
    log(f"读入 {len(pcd.points)} 点")
    pcd = pcd.voxel_down_sample(voxel)
    pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
    log(f"降采样 + 去离群后 {len(pcd.points)} 点")
    pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=voxel * 5, max_nn=30))
    pcd.orient_normals_towards_camera_location(np.zeros(3))
    mesh, dens = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pcd, depth=depth)
    dens = np.asarray(dens)
    mesh.remove_vertices_by_mask(dens < np.quantile(dens, density_q))  # 泊松会在空洞处“鼓包”，去掉低密度部分
    mesh = mesh.crop(pcd.get_axis_aligned_bounding_box())
    mesh.remove_degenerate_triangles(); mesh.remove_unreferenced_vertices()
    mesh.compute_vertex_normals()
    log(f"网格：{len(mesh.vertices)} 顶点，{len(mesh.triangles)} 三角面")

    C.MESH_DIR.mkdir(parents=True, exist_ok=True)
    stem = C.MESH_DIR / path.stem
    o3d_write(o3d.io.write_point_cloud, str(stem) + "_clean.ply", pcd)
    o3d_write(o3d.io.write_triangle_mesh, str(stem) + "_mesh.ply", mesh)
    o3d_write(o3d.io.write_triangle_mesh, str(stem) + "_mesh.obj", mesh)
    o3d_write(o3d.io.write_triangle_mesh, str(stem) + "_mesh.stl", mesh)  # STL 不带颜色
    log(f"已导出 {stem.name}_mesh.ply / .obj / .stl")
    return mesh


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", help="点云文件，默认取 output/pointcloud 里最新的 .ply")
    ap.add_argument("--depth", type=int, default=9, help="泊松重建深度，越大越细（8~10）")
    ap.add_argument("--voxel", type=float, default=0.002, help="降采样体素边长（米）")
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()
    from pathlib import Path
    path = Path(a.input) if a.input else max(C.CLOUD_DIR.glob("*.ply"), key=lambda p: p.stat().st_mtime, default=None)
    if path is None:
        raise RuntimeError("没有点云，先运行 step6_pointcloud.py")
    mesh = build_mesh(path, a.voxel, a.depth)
    if a.show:
        mesh.transform([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]])
        o3d.visualization.draw_geometries([mesh], window_name=path.stem, mesh_show_back_face=True)


if __name__ == "__main__":
    main()
