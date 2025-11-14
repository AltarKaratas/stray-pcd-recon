import os
import argparse
import open3d as o3d

def main():
    parser = argparse.ArgumentParser(description="Visualize point cloud(s) without coloring.")
    parser.add_argument("pcd1", type=str, help="First PLY file")
    parser.add_argument("--pcd2", type=str, default=None, help="Optional second PLY")
    args = parser.parse_args()

    if not os.path.exists(args.pcd1):
        print(f"[ERROR] {args.pcd1} not found")
        return

    pcd1 = o3d.io.read_point_cloud(args.pcd1)
    print(f"[INFO] Loaded pcd1: {args.pcd1}, points={len(pcd1.points)}")

    if args.pcd2:
        if not os.path.exists(args.pcd2):
            print(f"[ERROR] {args.pcd2} not found")
            return
        pcd2 = o3d.io.read_point_cloud(args.pcd2)
        print(f"[INFO] Loaded pcd2: {args.pcd2}, points={len(pcd2.points)}")
        o3d.visualization.draw_geometries([pcd1, pcd2], window_name=f"{args.pcd1} + {args.pcd2}")
    else:
        o3d.visualization.draw_geometries([pcd1], window_name=args.pcd1)

if __name__ == "__main__":
    main()
