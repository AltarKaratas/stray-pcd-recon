import os
import argparse
import numpy as np
import open3d as o3d


def postprocess_light(pcd,
                      rad_radius=0.05,
                      rad_min_neighbors=10,
                      cluster_eps=0.05,
                      cluster_min_points=50):
    """
    Hafif post-processing:

    1) Radius outlier removal
    2) En büyük cluster'ı tut (küçük adacıkları at)
    """
    if len(pcd.points) == 0:
        print("[WARN] PCD has 0 points, skipping processing.")
        return pcd

    print(f"[INFO] Initial points: {len(pcd.points)}")

    # 1) Radius outlier removal
    print(f"[INFO] Radius outlier removal (radius={rad_radius}, min_neighbors={rad_min_neighbors})")
    pcd, ind = pcd.remove_radius_outlier(
        nb_points=rad_min_neighbors,
        radius=rad_radius
    )
    print(f"[INFO] After radius outlier removal: {len(pcd.points)} points")

    # 2) En büyük cluster'ı tut (DBSCAN)
    print(f"[INFO] DBSCAN clustering (eps={cluster_eps}, min_points={cluster_min_points})")
    labels = np.array(
        pcd.cluster_dbscan(eps=cluster_eps,
                           min_points=cluster_min_points,
                           print_progress=True)
    )
    if labels.size > 0 and labels.max() >= 0:
        max_label = labels.max()
        counts = [(labels == i).sum() for i in range(max_label + 1)]
        main_label = int(np.argmax(counts))
        print(f"[INFO] Found {max_label + 1} clusters. Keeping largest cluster id={main_label} "
              f"with {counts[main_label]} points.")
        mask = (labels == main_label)
        idx = np.where(mask)[0]
        pcd = pcd.select_by_index(idx)
        print(f"[INFO] After cluster filtering: {len(pcd.points)} points")
    else:
        print("[INFO] No valid clusters found (all labels = -1). Skipping cluster filter.")

    print(f"[INFO] Final points: {len(pcd.points)}")
    return pcd


def main():
    parser = argparse.ArgumentParser(description="Light post-process (radius + cluster) for a point cloud (.ply).")
    parser.add_argument("input_ply", type=str, help="Input PLY file path (e.g., tsdf_orb_depthres.ply)")
    parser.add_argument("--rad_radius", type=float, default=0.05, help="Radius (m) for radius outlier removal")
    parser.add_argument("--rad_min_neighbors", type=int, default=10, help="Min neighbors for radius outlier removal")
    parser.add_argument("--cluster_eps", type=float, default=0.05, help="DBSCAN eps (m)")
    parser.add_argument("--cluster_min_points", type=int, default=50, help="DBSCAN min points per cluster")
    parser.add_argument("--output_ply", type=str, default=None, help="Output PLY path (default: *_post.ply)")
    args = parser.parse_args()

    in_path = args.input_ply
    if not os.path.exists(in_path):
        print(f"[ERROR] Input file not found: {in_path}")
        return

    print(f"[INFO] Loading point cloud: {in_path}")
    pcd = o3d.io.read_point_cloud(in_path)
    print(f"[INFO] Loaded {len(pcd.points)} points")

    pcd_clean = postprocess_light(
        pcd,
        rad_radius=args.rad_radius,
        rad_min_neighbors=args.rad_min_neighbors,
        cluster_eps=args.cluster_eps,
        cluster_min_points=args.cluster_min_points,
    )

    if args.output_ply is None:
        base, ext = os.path.splitext(in_path)
        out_path = base + "_post.ply"
    else:
        out_path = args.output_ply

    print(f"[INFO] Saving cleaned point cloud to: {out_path}")
    o3d.io.write_point_cloud(out_path, pcd_clean)
    print("[INFO] Done.")


if __name__ == "__main__":
    main()
