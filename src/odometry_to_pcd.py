import os
import csv
import glob
import numpy as np
import cv2
import open3d as o3d

# ================== PATHS ==================
ROOT = "/home_domuser/s36bkara/Desktop/stray-measurement/41b2ebe822/41b2ebe822/"
DEPTH_DIR = os.path.join(ROOT, "depth")
CONF_DIR = os.path.join(ROOT, "confidence")
RGB_MP4 = os.path.join(ROOT, "rgb.mp4")
RGB_FRAMES_DIR = os.path.join(ROOT, "rgb_frames")  # opsiyonel frame klasörü
CAM_CSV = os.path.join(ROOT, "camera_matrix.csv")
ODOM_CSV = os.path.join(ROOT, "odometry.csv")
TRAJ_TXT = os.path.join(ROOT, "trajectory.txt")
TRAJ_CSV = os.path.join(ROOT, "trajectory.csv")

# ================== MODES ==================
POSE_SOURCE = "iphone"      # "orb" veya "iphone"
RUN_PCD = True             # True: classic fusion hunk + merge)
RUN_TSDF = True            # True: TSDF volume fusion

# ================== GLOBAL PARAMS ==================
DEPTH_SCALE = 1000.0       # Stray/PromptDepth mm ise 1000, metre ise 1.0
DEPTH_TRUNC = 5.0          # m
MIN_DEPTH_M = 0.01         # m
CONF_THRESHOLD = 1.5
USE_CONFIDENCE = True

SMOOTH_WINDOW = 2
MAX_TRANS_JUMP = 0.8      # m
MAX_ROT_JUMP_DEG = 45    # deg
TIME_MAX_DIFF = 0.01    # sadece ORB için (timestamp interp toleransı)

# Frame offset'leri (default 0 = mevcut davranış)
# DEPTH_DIR raw ise: 0,0
# DEPTH_DIR upscaled ise denemek için: 1,1
POSE_FRAME_OFFSET = 0    # pose_frame_id = depth_frame_id + POSE_FRAME_OFFSET
RGB_FRAME_OFFSET  = 0    # rgb_frame_id  = depth_frame_id + RGB_FRAME_OFFSET

# PCD fusion
MAX_FRAMES = None          # None = tüm depth frameleri
CHUNK_SIZE = 400
VOXEL_SIZE = 0.01      # 1.5 cm

# TSDF fusion
FRAME_STRIDE_TSDF = 1      # her frame / 2 / 3...
TSDF_VOXEL = 0.01      # m
TSDF_TRUNC = 0.08          # m
TSDF_STRIDE = 1            # depth_sampling_stride


# ================== UTILS ==================
def moving_average(arr, w):
    if w <= 1:
        return arr.copy()
    out = np.zeros_like(arr)
    half = w // 2
    n = len(arr)
    for i in range(n):
        s = max(0, i - half)
        e = min(n, i + half + 1)
        out[i] = arr[s:e].mean(axis=0)
    return out


def smooth_quat(qs, w):
    if w <= 1:
        return qs.copy()
    out = np.zeros_like(qs)
    half = w // 2
    n = len(qs)
    for i in range(n):
        base = qs[i]
        acc = np.zeros(4)
        for j in range(i - half, i + half + 1):
            if 0 <= j < n:
                q = qs[j]
                if np.dot(q, base) < 0:
                    q = -q
                acc += q
        out[i] = acc / (np.linalg.norm(acc) + 1e-12)
    return out


def pq_to_T(p, q):
    R = o3d.geometry.get_rotation_matrix_from_quaternion(q.tolist())
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = p
    return T


def is_pose_jump(prev_T, T,
                 max_trans=MAX_TRANS_JUMP,
                 max_rot_deg=MAX_ROT_JUMP_DEG):
    if prev_T is None:
        return False
    dt = np.linalg.norm(T[:3, 3] - prev_T[:3, 3])
    if dt > max_trans:
        return True
    R_rel = prev_T[:3, :3].T @ T[:3, :3]
    val = np.clip((np.trace(R_rel) - 1.0)/2.0, -1.0, 1.0)
    ang = np.degrees(np.arccos(val))
    return ang > max_rot_deg


def slerp(q0, q1, t):
    q0 = q0 / (np.linalg.norm(q0) + 1e-12)
    q1 = q1 / (np.linalg.norm(q1) + 1e-12)
    dot = np.dot(q0, q1)
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    dot = np.clip(dot, -1.0, 1.0)
    if dot > 0.9995:
        return (q0 + t * (q1 - q0)) / (np.linalg.norm(q0 + t * (q1 - q0)) + 1e-12)
    theta_0 = np.arccos(dot)
    sin_0 = np.sin(theta_0)
    theta = theta_0 * t
    s0 = np.sin(theta_0 - theta) / (sin_0 + 1e-12)
    s1 = np.sin(theta) / (sin_0 + 1e-12)
    return s0 * q0 + s1 * q1


def get_orb_pose_for_timestamp_interp(ts, orb_ts, orb_p, orb_q,
                                      max_dt=TIME_MAX_DIFF):
    if ts < orb_ts[0] or ts > orb_ts[-1]:
        return None

    j = int(np.searchsorted(orb_ts, ts))
    if j == 0:
        if abs(orb_ts[0] - ts) > max_dt:
            return None
        p, q = orb_p[0], orb_q[0]
    elif j >= len(orb_ts):
        if abs(orb_ts[-1] - ts) > max_dt:
            return None
        p, q = orb_p[-1], orb_q[-1]
    else:
        t0, t1 = orb_ts[j-1], orb_ts[j]
        if (ts - t0) > max_dt and (t1 - ts) > max_dt:
            return None
        alpha = (ts - t0) / (t1 - t0 + 1e-12)
        p = (1.0 - alpha) * orb_p[j-1] + alpha * orb_p[j]
        q = slerp(orb_q[j-1], orb_q[j], alpha)

    return pq_to_T(p, q)


# ================== POSE LOADERS ==================
orb_ts = None
orb_p = None
orb_q = None
iphone_T = {}
frame_ts = {}   # frame_id -> timestamp (odometry.csv'den)


def load_orbslam_poses():
    global orb_ts, orb_p, orb_q

    if os.path.exists(TRAJ_TXT):
        traj_path = TRAJ_TXT
    elif os.path.exists(TRAJ_CSV):
        traj_path = TRAJ_CSV
    else:
        raise RuntimeError("trajectory.txt or trajectory.csv not found")

    ts_list, p_list, q_list = [], [], []
    with open(traj_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.replace(",", " ").split()
            if len(parts) < 8:
                continue
            ts, tx, ty, tz, qx, qy, qz, qw = map(float, parts[:8])
            q = np.array([qw, qx, qy, qz], dtype=np.float64)
            q /= np.linalg.norm(q) + 1e-12
            ts_list.append(ts)
            p_list.append([tx, ty, tz])
            q_list.append(q)

    if not ts_list:
        raise RuntimeError("No valid poses in ORB trajectory")

    orb_ts = np.array(ts_list)
    orb_p = moving_average(np.array(p_list), SMOOTH_WINDOW)
    orb_q = smooth_quat(np.array(q_list), SMOOTH_WINDOW)
    print(f"[INFO] Loaded {len(orb_ts)} ORB poses from {traj_path}")


def load_iphone_poses_and_frame_ts():
    global iphone_T, frame_ts

    iphone_T = {}
    frame_ts = {}

    with open(ODOM_CSV, "r") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise RuntimeError("odometry.csv has no header")
        mapping = {h.strip().lower(): h for h in reader.fieldnames}

        fk = mapping.get("frame")
        tk = mapping.get("timestamp")

        if fk is None or tk is None:
            raise RuntimeError("odometry.csv must contain 'frame' and 'timestamp'")

        frames = []
        ts_list = []
        p_list = []
        q_list = []

        for row in reader:
            try:
                frame_id = int(row[fk].strip())
                ts = float(row[tk].strip())
                tx = float(row[mapping["x"]])
                ty = float(row[mapping["y"]])
                tz = float(row[mapping["z"]])
                qx = float(row[mapping["qx"]])
                qy = float(row[mapping["qy"]])
                qz = float(row[mapping["qz"]])
                qw = float(row[mapping["qw"]])
                q = np.array([qw, qx, qy, qz], dtype=np.float64)
                q /= np.linalg.norm(q) + 1e-12
            except Exception:
                continue

            frames.append(frame_id)
            ts_list.append(ts)
            p_list.append([tx, ty, tz])
            q_list.append(q)

        if not frames:
            raise RuntimeError("No valid rows in odometry.csv")

        ts_arr = np.array(ts_list)
        p_arr = moving_average(np.array(p_list), SMOOTH_WINDOW)
        q_arr = smooth_quat(np.array(q_list), SMOOTH_WINDOW)

        for fid, ts, p, q in zip(frames, ts_arr, p_arr, q_arr):
            frame_ts[fid] = ts
            iphone_T[fid] = pq_to_T(p, q)

        print(f"[INFO] Loaded {len(iphone_T)} iPhone poses + frame_ts")


def load_frame_ts_only():
    global frame_ts
    frame_ts = {}
    with open(ODOM_CSV, "r") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise RuntimeError("odometry.csv has no header")
        mapping = {h.strip().lower(): h for h in reader.fieldnames}
        fk = mapping.get("frame")
        tk = mapping.get("timestamp")
        if fk is None or tk is None:
            raise RuntimeError("odometry.csv must contain 'frame' and 'timestamp'")
        for row in reader:
            try:
                frame_id = int(row[fk].strip())
                ts = float(row[tk].strip())
                frame_ts[frame_id] = ts
            except Exception:
                continue
    if not frame_ts:
        raise RuntimeError("No frame_ts mapping from odometry.csv")
    print(f"[INFO] Loaded {len(frame_ts)} frame timestamps from odometry.csv")


def get_pose_for_frame(frame_id):
    if POSE_SOURCE == "iphone":
        return iphone_T.get(frame_id, None)
    elif POSE_SOURCE == "orb":
        if frame_id not in frame_ts:
            return None
        ts = frame_ts[frame_id]
        return get_orb_pose_for_timestamp_interp(ts, orb_ts, orb_p, orb_q, TIME_MAX_DIFF)
    else:
        raise RuntimeError(f"Unknown POSE_SOURCE: {POSE_SOURCE}")


# ================== CAMERA + DEPTH-DRIVEN INTRINSICS ==================
def load_cam_rgb_and_depth_intrinsic():
    # 1) Kamera matrisi (RGB orijinal çözünürlük için)
    with open(CAM_CSV, "r") as f:
        rows = [list(map(float, l.strip().split(","))) for l in f if l.strip()]
    K = np.array(rows).reshape(3, 3)
    fx_rgb, fy_rgb, cx_rgb, cy_rgb = K[0, 0], K[1, 1], K[0, 2], K[1, 2]

    # 2) RGB boyutlarını al
    rgb_w = rgb_h = rgb_f = None

    # Önce mp4'ten dene (mevcut davranış)
    cap = cv2.VideoCapture(RGB_MP4)
    if cap.isOpened():
        rgb_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        rgb_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        rgb_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        print(f"[INFO] RGB (from mp4): {rgb_w}x{rgb_h}, frames={rgb_f}")
    else:
        print(f"[WARN] Cannot open {RGB_MP4}")

    # Eğer mp4 açılamadıysa ama rgb_frames klasörü varsa, oradan boyut al
    if (rgb_w is None or rgb_h is None or rgb_f is None) and os.path.isdir(RGB_FRAMES_DIR):
        frame_files = sorted(f for f in os.listdir(RGB_FRAMES_DIR) if f.endswith(".png"))
        if not frame_files:
            raise RuntimeError("rgb_frames directory exists but no PNGs found")
        sample_rgb = cv2.imread(os.path.join(RGB_FRAMES_DIR, frame_files[0]), cv2.IMREAD_COLOR)
        if sample_rgb is None:
            raise RuntimeError("Failed to read sample rgb frame from rgb_frames")
        rgb_h, rgb_w = sample_rgb.shape[:2]
        rgb_f = len(frame_files)
        print(f"[INFO] RGB (from rgb_frames): {rgb_w}x{rgb_h}, frames={rgb_f}")

    if rgb_w is None or rgb_h is None or rgb_f is None:
        raise RuntimeError("Cannot determine RGB resolution / frame count")

    # 3) Depth örnek çözünürlüğü
    depth_files = sorted(f for f in os.listdir(DEPTH_DIR) if f.endswith(".png"))
    if not depth_files:
        raise RuntimeError("No depth PNGs found")
    sample_depth = cv2.imread(os.path.join(DEPTH_DIR, depth_files[0]), cv2.IMREAD_UNCHANGED)
    if sample_depth is None:
        raise RuntimeError("Failed to read sample depth image")
    depth_h, depth_w = sample_depth.shape[:2]
    print(f"[INFO] Depth resolution: {depth_w}x{depth_h}")

    # 4) Intrinsics'i depth çözünürlüğüne scale et
    scale_x = depth_w / rgb_w
    scale_y = depth_h / rgb_h

    fx_d = fx_rgb * scale_x
    fy_d = fy_rgb * scale_y
    cx_d = cx_rgb * scale_x
    cy_d = cy_rgb * scale_y

    print(f"[INFO] Scaled intrinsics for depth:\n"
          f"  fx={fx_d:.3f}, fy={fy_d:.3f}, cx={cx_d:.3f}, cy={cy_d:.3f}")

    intrinsic = o3d.camera.PinholeCameraIntrinsic(
        depth_w, depth_h, fx_d, fy_d, cx_d, cy_d
    )
    # cap'ı burada return ediyoruz; PCD/TSDF için yeniden açacaksın zaten
    return K, cap, rgb_w, rgb_h, rgb_f, depth_w, depth_h, intrinsic, depth_files


# ================== DEPTH + CONF PROCESSOR (depth-res based) ==================
def load_filtered_depth(depth_name, depth_w, depth_h):
    depth_path = os.path.join(DEPTH_DIR, depth_name)
    depth_raw = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
    if depth_raw is None:
        return None

    # depth'i TARGET = depth_w x depth_h çözünürlüğe getir
    h0, w0 = depth_raw.shape[:2]
    if (w0, h0) != (depth_w, depth_h):
        depth_up = cv2.resize(
            depth_raw,
            (depth_w, depth_h),
            interpolation=cv2.INTER_NEAREST
        ).astype(np.float32)
    else:
        depth_up = depth_raw.astype(np.float32)

    # Confidence map'i de depth çözünürlüğüne getir
    if USE_CONFIDENCE and os.path.isdir(CONF_DIR):
        conf_path = os.path.join(CONF_DIR, depth_name)
        if os.path.exists(conf_path):
            conf_low = cv2.imread(conf_path, cv2.IMREAD_UNCHANGED)
            if conf_low is not None:
                conf_up = cv2.resize(
                    conf_low,
                    (depth_w, depth_h),
                    interpolation=cv2.INTER_NEAREST
                ).astype(np.float32)
                if conf_up.max() > 2.5:
                    conf_up /= 127.5  # ~0-2
                depth_up[conf_up < CONF_THRESHOLD] = 0.0

    min_depth_raw = MIN_DEPTH_M * DEPTH_SCALE
    max_depth_raw = DEPTH_TRUNC * DEPTH_SCALE
    depth_up[(depth_up < min_depth_raw) | (depth_up > max_depth_raw)] = 0.0

    depth_final = np.clip(depth_up, 0, 65535).astype(np.uint16)
    if (depth_final > 0).sum() < 1000:
        return None
    return depth_final


# ================== 1) POSE SOURCE HAZIRLA ==================
if POSE_SOURCE == "iphone":
    load_iphone_poses_and_frame_ts()
elif POSE_SOURCE == "orb":
    load_orbslam_poses()
    load_frame_ts_only()
else:
    raise RuntimeError(f"Unknown POSE_SOURCE: {POSE_SOURCE}")

# ================== 2) CAMERA + DEPTH-BASED INTRINSIC + DEPTH LIST ==================
K_rgb, cap_base, rgb_w, rgb_h, rgb_f, depth_w, depth_h, intrinsic, depth_files = load_cam_rgb_and_depth_intrinsic()
use_conf = USE_CONFIDENCE and os.path.isdir(CONF_DIR)
has_rgb_frames_dir = os.path.isdir(RGB_FRAMES_DIR)


# ================== 3) PCD FUSION (CHUNK + MERGE) ==================
if RUN_PCD:
    print("\n================== PCD FUSION ==================")
    cap = cv2.VideoCapture(RGB_MP4)  # video fallback, davranış aynı kalsın
    pcd = o3d.geometry.PointCloud()
    prev_T = None
    chunk_id = 0

    n = len(depth_files) if MAX_FRAMES is None else min(MAX_FRAMES, len(depth_files))
    print(f"[INFO] PCD: processing {n} frames in chunks of {CHUNK_SIZE}")
    print(f"[INFO] PCD uses depth resolution: {depth_w}x{depth_h} (RGB downscaled)")
    if has_rgb_frames_dir:
        print(f"[INFO] Using rgb_frames directory for RGB (fallback: mp4 if needed)")

    for i in range(n):
        depth_name = depth_files[i]
        stem = os.path.splitext(depth_name)[0]
        try:
            frame_id = int(stem)
        except ValueError:
            frame_id = i

        # Pose için offset uygulanmış frame id
        pose_frame_id = frame_id + POSE_FRAME_OFFSET
        T_w_c = get_pose_for_frame(pose_frame_id)
        if T_w_c is None or is_pose_jump(prev_T, T_w_c):
            continue

        depth_final = load_filtered_depth(depth_name, depth_w, depth_h)
        if depth_final is None:
            continue

        # ---- RGB okuma: önce rgb_frames klasörü, yoksa mp4 ----
        rgb_frame_full = None
        rgb_idx = frame_id + RGB_FRAME_OFFSET

        if has_rgb_frames_dir:
            if rgb_idx >= 0:
                rgb_path = os.path.join(RGB_FRAMES_DIR, f"{rgb_idx:06d}.png")
                if os.path.exists(rgb_path):
                    rgb_frame_full = cv2.imread(rgb_path, cv2.IMREAD_COLOR)

        if rgb_frame_full is None:
            # Video fallback (mevcut davranış + offset)
            if rgb_idx < 0 or rgb_idx >= rgb_f:
                continue
            cap.set(cv2.CAP_PROP_POS_FRAMES, rgb_idx)
            ret, rgb_frame_full = cap.read()
            if not ret or rgb_frame_full is None:
                continue

        # RGB'yi depth çözünürlüğüne downscale et
        rgb_frame = cv2.resize(
            rgb_frame_full,
            (depth_w, depth_h),
            interpolation=cv2.INTER_AREA
        )
        rgb_frame = cv2.cvtColor(rgb_frame, cv2.COLOR_BGR2RGB)

        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d.geometry.Image(rgb_frame.astype(np.uint8)),
            o3d.geometry.Image(depth_final),
            depth_scale=DEPTH_SCALE,
            depth_trunc=DEPTH_TRUNC,
            convert_rgb_to_intensity=False,
        )

        pcd_frame = o3d.geometry.PointCloud.create_from_rgbd_image(rgbd, intrinsic)
        pcd_frame.transform(T_w_c)

        pcd += pcd_frame
        prev_T = T_w_c

        if (i + 1) % CHUNK_SIZE == 0 or i == n - 1:
            print(f"[INFO] PCD: exporting chunk {chunk_id} at frame {i+1}")
            if len(pcd.points) > 0:
                pcd = pcd.voxel_down_sample(VOXEL_SIZE)
                _, ind = pcd.remove_statistical_outlier(nb_neighbors=40, std_ratio=1.3)
                pcd = pcd.select_by_index(ind)
            out_chunk = os.path.join(ROOT, f"pcd_chunk_{POSE_SOURCE}_{chunk_id:03d}.ply")
            o3d.io.write_point_cloud(out_chunk, pcd)
            print(f"[INFO] Saved {out_chunk} with {len(pcd.points)} points")
            pcd.clear()
            chunk_id += 1

    cap.release()

    # Merge chunks
    chunk_paths = sorted(glob.glob(os.path.join(ROOT, f"pcd_chunk_{POSE_SOURCE}_*.ply")))
    print(f"[INFO] PCD: merging {len(chunk_paths)} chunks...")
    merged = o3d.geometry.PointCloud()
    for path in chunk_paths:
        part = o3d.io.read_point_cloud(path)
        merged += part
    if len(merged.points) > 0:
        merged = merged.voxel_down_sample(VOXEL_SIZE)
        _, ind = merged.remove_statistical_outlier(nb_neighbors=40, std_ratio=1.2)
        merged = merged.select_by_index(ind)

    out_pcd = os.path.join(ROOT, f"merged_pcd_{POSE_SOURCE}_depthres.ply")
    o3d.io.write_point_cloud(out_pcd, merged)
    print(f"[INFO] PCD: saved merged -> {out_pcd}")
    if len(merged.points) > 0:
        o3d.visualization.draw_geometries([merged], window_name=f"PCD fused ({POSE_SOURCE}, depth-res)")


# ================== 4) TSDF FUSION ==================
if RUN_TSDF:
    print("\n================== TSDF FUSION ==================")
    cap = cv2.VideoCapture(RGB_MP4)  # yine fallback
    volume = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=TSDF_VOXEL,
        sdf_trunc=TSDF_TRUNC,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
        volume_unit_resolution=16,
        depth_sampling_stride=TSDF_STRIDE,
    )

    prev_T = None
    n = len(depth_files)
    print(f"[INFO] TSDF: processing {n} frames (stride={FRAME_STRIDE_TSDF})")
    print(f"[INFO] TSDF uses depth resolution: {depth_w}x{depth_h} (RGB downscaled)")
    if has_rgb_frames_dir:
        print(f"[INFO] Using rgb_frames directory for RGB (fallback: mp4 if needed)")

    for idx in range(0, n, FRAME_STRIDE_TSDF):
        depth_name = depth_files[idx]
        stem = os.path.splitext(depth_name)[0]
        try:
            frame_id = int(stem)
        except ValueError:
            frame_id = idx

        # Pose offset
        pose_frame_id = frame_id + POSE_FRAME_OFFSET
        T_w_c = get_pose_for_frame(pose_frame_id)
        if T_w_c is None or is_pose_jump(prev_T, T_w_c):
            continue

        depth_final = load_filtered_depth(depth_name, depth_w, depth_h)
        if depth_final is None:
            continue

        # ---- RGB okuma: önce rgb_frames, sonra mp4 fallback ----
        rgb_frame_full = None
        rgb_idx = frame_id + RGB_FRAME_OFFSET

        if has_rgb_frames_dir:
            if rgb_idx >= 0:
                rgb_path = os.path.join(RGB_FRAMES_DIR, f"{rgb_idx:06d}.png")
                if os.path.exists(rgb_path):
                    rgb_frame_full = cv2.imread(rgb_path, cv2.IMREAD_COLOR)

        if rgb_frame_full is None:
            if rgb_idx < 0 or rgb_idx >= rgb_f:
                continue
            cap.set(cv2.CAP_PROP_POS_FRAMES, rgb_idx)
            ret, rgb_frame_full = cap.read()
            if not ret or rgb_frame_full is None:
                continue

        rgb_frame = cv2.resize(
            rgb_frame_full,
            (depth_w, depth_h),
            interpolation=cv2.INTER_AREA
        )
        rgb_frame = cv2.cvtColor(rgb_frame, cv2.COLOR_BGR2RGB)

        color_o3d = o3d.geometry.Image(rgb_frame.astype(np.uint8))
        depth_o3d = o3d.geometry.Image(depth_final)

        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            color_o3d,
            depth_o3d,
            depth_scale=DEPTH_SCALE,
            depth_trunc=DEPTH_TRUNC,
            convert_rgb_to_intensity=False,
        )

        T_c_w = np.linalg.inv(T_w_c)
        volume.integrate(rgbd, intrinsic, T_c_w)

        prev_T = T_w_c

    cap.release()

    tsdf_pcd = volume.extract_point_cloud()
    print(f"[INFO] TSDF extracted {len(tsdf_pcd.points)} points")
    if len(tsdf_pcd.points) > 0:
        tsdf_pcd = tsdf_pcd.voxel_down_sample(VOXEL_SIZE)
        _, ind = tsdf_pcd.remove_statistical_outlier(nb_neighbors=40, std_ratio=1.3)
        tsdf_pcd = tsdf_pcd.select_by_index(ind)

    out_tsdf = os.path.join(ROOT, f"tsdf_{POSE_SOURCE}_depthres.ply")
    o3d.io.write_point_cloud(out_tsdf, tsdf_pcd)
    print(f"[INFO] TSDF: saved -> {out_tsdf}")
    if len(tsdf_pcd.points) > 0:
        o3d.visualization.draw_geometries([tsdf_pcd], window_name=f"TSDF fused ({POSE_SOURCE}, depth-res)")
