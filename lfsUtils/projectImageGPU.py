"""
This code was generated using Anthropic'S Claude Opus 4.8
"""

import lichtfeld as lf
import numpy as np
import cv2
import pycolmap
import torch
from pathlib import Path

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DTYPE  = torch.float32


# ── intrinsics convention ─────────────────────────────────────────────────────
def colmap_K_to_cv(K):
    """COLMAP puts pixel centers at (0.5, 0.5); OpenCV/numpy at (0, 0)."""
    K = K.copy()
    K[0, 2] -= 0.5   # cx
    K[1, 2] -= 0.5   # cy
    return K


# ── mask undistortion (CPU: cv2 remap is already fast, and it's one-off) ───────
def undistort_mask(mask01, K_dist, dist, K_new, out_size):
    """Warp a 0/1 mask from the distorted frame into the undistorted frame."""
    map1, map2 = cv2.initUndistortRectifyMap(
        K_dist, dist, np.eye(3), K_new, out_size, cv2.CV_16SC2
    )
    return cv2.remap(mask01, map1, map2, cv2.INTER_NEAREST)


# ── batched 2x2 inverse ───────────────────────────────────────────────────────
def inv2x2(M):
    a, b, c, d = M[:, 0, 0], M[:, 0, 1], M[:, 1, 0], M[:, 1, 1]
    det = a * d - b * c
    det = torch.where(det.abs() < 1e-12, torch.full_like(det, 1e-12), det)
    out = torch.empty_like(M)
    out[:, 0, 0], out[:, 0, 1] =  d / det, -b / det
    out[:, 1, 0], out[:, 1, 1] = -c / det,  a / det
    return out


# ── Eq 5: Σ = R S Sᵀ Rᵀ ───────────────────────────────────────────────────────
def compute_sigma3d(quats, scales):
    """quats: (N,4) wxyz, scales: (N,3) linear → Sigma3D: (N,3,3)"""
    q = quats / quats.norm(dim=1, keepdim=True)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]

    R = torch.empty((q.shape[0], 3, 3), device=q.device, dtype=q.dtype)
    R[:, 0, 0] = 1 - 2 * (y * y + z * z); R[:, 0, 1] = 2 * (x * y - w * z);     R[:, 0, 2] = 2 * (x * z + w * y)
    R[:, 1, 0] = 2 * (x * y + w * z);     R[:, 1, 1] = 1 - 2 * (x * x + z * z); R[:, 1, 2] = 2 * (y * z - w * x)
    R[:, 2, 0] = 2 * (x * z - w * y);     R[:, 2, 1] = 2 * (y * z + w * x);     R[:, 2, 2] = 1 - 2 * (x * x + y * y)

    # R @ diag(scales): scaling column j of R by scales[:, j]
    RS = R * scales.unsqueeze(1)
    return RS @ RS.transpose(1, 2)


def build_camera(R, t):
    cam = torch.eye(4, device=DEVICE, dtype=DTYPE)
    cam[:3, :3] = torch.as_tensor(R, device=DEVICE, dtype=DTYPE)
    cam[:3,  3] = torch.as_tensor(t, device=DEVICE, dtype=DTYPE)
    return cam


def project_gaussians(means, Sigma3D, cam, fx, fy, cx, cy):
    """Returns x_proj, y_proj (N,), Sigma2D (N,2,2), z (N,)."""
    W_rot = cam[:3, :3]
    N = means.shape[0]
    ones    = torch.ones((N, 1), device=means.device, dtype=means.dtype)
    pos_h   = torch.cat([means, ones], dim=1)
    pos_cam = (cam @ pos_h.T).T[:, :3]
    z = pos_cam[:, 2]
    X, Y = pos_cam[:, 0], pos_cam[:, 1]

    J = torch.zeros((N, 2, 3), device=means.device, dtype=means.dtype)
    J[:, 0, 0] =  fx / z
    J[:, 0, 2] = -fx * X / (z * z)
    J[:, 1, 1] =  fy / z
    J[:, 1, 2] = -fy * Y / (z * z)

    Sigma_cam = W_rot @ Sigma3D @ W_rot.T          # (3,3) broadcasts over (N,3,3)
    Sigma2D   = J @ Sigma_cam @ J.transpose(1, 2)

    x_proj = (X / z) * fx + cx
    y_proj = (Y / z) * fy + cy
    return x_proj, y_proj, Sigma2D, z


def select_contributing(x_proj, y_proj, Sigma2D, z, mask, maha_thresh=9.0,
                        window_cap=48, chunk_pixels=8_000_000):
    """
    mask: (H,W) uint8 torch tensor on DEVICE (0/1).
    Returns (N,) bool torch tensor.
    """
    H, W = mask.shape
    N = x_proj.shape[0]
    contributing = torch.zeros(N, dtype=torch.bool, device=mask.device)
    n_sigma = maha_thresh ** 0.5

    # 1. per-splat 3σ axis-aligned bbox from covariance diagonal
    rx = n_sigma * Sigma2D[:, 0, 0].clamp_min(0.0).sqrt()
    ry = n_sigma * Sigma2D[:, 1, 1].clamp_min(0.0).sqrt()
    finite = torch.isfinite(rx) & torch.isfinite(ry) & torch.isfinite(x_proj) & torch.isfinite(y_proj)

    x0, x1 = torch.floor(x_proj - rx), torch.ceil(x_proj + rx)
    y0, y1 = torch.floor(y_proj - ry), torch.ceil(y_proj + ry)
    on_screen = (z > 0) & finite & (x1 >= 0) & (x0 < W) & (y1 >= 0) & (y0 < H)
    cand = on_screen.nonzero(as_tuple=True)[0]
    if cand.numel() == 0:
        return contributing

    # 2. integral image → O(1) "any masked pixel inside this bbox?"
    ii = torch.zeros((H + 1, W + 1), dtype=torch.int64, device=mask.device)
    ii[1:, 1:] = mask.to(torch.int64).cumsum(0).cumsum(1)

    xi0 = x0[cand].long().clamp(0, W); xi1 = (x1[cand].long() + 1).clamp(0, W)
    yi0 = y0[cand].long().clamp(0, H); yi1 = (y1[cand].long() + 1).clamp(0, H)
    covered = (ii[yi1, xi1] - ii[yi0, xi1] - ii[yi1, xi0] + ii[yi0, xi0]) > 0
    cand = cand[covered]
    if cand.numel() == 0:
        return contributing

    # 3. exact ellipse test on a LOCAL window per splat (not the whole mask).
    #    Testing every candidate against all foreground pixels is O(K·M) and
    #    blows up on dense masks; instead each splat only looks at the pixels
    #    inside its own 3σ window — the same locality the CPU version had.
    cxp, cyp = x_proj[cand], y_proj[cand]
    Sinv = inv2x2(Sigma2D[cand])                   # (K,2,2)
    ext  = torch.maximum(rx[cand], ry[cand])       # 3σ pixel extent per splat

    # window half-size from the 99th percentile of splat extent (capped).
    # splats larger than the window are accepted via the bbox prefilter — they
    # already have a mask pixel in-box — while the rest get the exact test.
    h = int(ext.quantile(0.99).ceil().clamp(1, window_cap).item())
    is_big = ext > h

    oy, ox = torch.meshgrid(
        torch.arange(-h, h + 1, device=mask.device),
        torch.arange(-h, h + 1, device=mask.device),
        indexing="ij",
    )
    off_x, off_y = ox.reshape(-1), oy.reshape(-1)  # (P,)
    P = off_x.numel()

    hits = is_big.clone()                          # big splats already count
    todo = (~is_big).nonzero(as_tuple=True)[0]     # splats needing exact test
    cx_i, cy_i = torch.round(cxp).long(), torch.round(cyp).long()

    chunk = max(1, chunk_pixels // P)
    for s in range(0, todo.numel(), chunk):
        idx = todo[s:s + chunk]                            # (k,)
        px = cx_i[idx].unsqueeze(1) + off_x.unsqueeze(0)   # (k,P)
        py = cy_i[idx].unsqueeze(1) + off_y.unsqueeze(0)
        inb = (px >= 0) & (px < W) & (py >= 0) & (py < H)
        mvals = (mask[py.clamp(0, H - 1), px.clamp(0, W - 1)] > 0) & inb

        dx = px.to(DTYPE) - cxp[idx].unsqueeze(1)
        dy = py.to(DTYPE) - cyp[idx].unsqueeze(1)
        S = Sinv[idx]
        maha = (S[:, 0, 0].unsqueeze(1) * dx * dx
                + 2.0 * S[:, 0, 1].unsqueeze(1) * dx * dy
                + S[:, 1, 1].unsqueeze(1) * dy * dy)
        hits[idx] = ((maha < maha_thresh) & mvals).any(dim=1)

    contributing[cand] = hits
    return contributing


def select_splats(contributing):
    mask_np = contributing.to(torch.uint8).cpu().numpy()
    selection = lf.Tensor.from_numpy(mask_np).cuda()
    lf.get_scene().set_selection_mask(selection)
    print(f"Selected {int(contributing.sum())} splats")


# ── entry point ───────────────────────────────────────────────────────────────
def runProjection(project, frame, mask_folder, apply, splat_node):
    """
    Project the scene's Gaussians into `frame` and select those whose 2D
    footprint overlaps the (in-memory undistorted) mask.

    project      path to the project root (contains reconstruction/…)
    frame        frame number/name, resolves to "{frame}.png"
    mask_folder  folder holding the raw (distorted) masks
    apply        if True, set the scene selection mask; else only return the array
    """
    project = Path(project)
    mask_folder = Path(mask_folder)

    # ── reconstructions ───────────────────────────────────────────────────────
    undist     = pycolmap.Reconstruction(project / "reconstruction/undistorted/sparse")
    dist_recon = pycolmap.Reconstruction(project / "reconstruction/distorted/1")

    u_img = {im.name: im for im in undist.images.values()}[f"{frame}.png"]
    u_cam = undist.cameras[u_img.camera_id]
    d_img = {im.name: im for im in dist_recon.images.values()}[f"{frame}.png"]
    d_cam = dist_recon.cameras[d_img.camera_id]

    # ── intrinsics (OpenCV/numpy convention on BOTH sides) ─────────────────────
    K_new  = colmap_K_to_cv(u_cam.calibration_matrix())
    K_dist = colmap_K_to_cv(d_cam.calibration_matrix())
    k = d_cam.params[3]                       # SIMPLE_RADIAL: [f, cx, cy, k]
    dist = np.array([k, 0, 0, 0], np.float64)

    fx, fy = float(K_new[0, 0]), float(K_new[1, 1])
    cx, cy = float(K_new[0, 2]), float(K_new[1, 2])

    # ── pose (world → camera) from the undistorted recon ───────────────────────
    T = u_img.cam_from_world()
    R = T.rotation.matrix()
    t = T.translation

    # ── load raw mask, undistort (CPU), then move to GPU ───────────────────────
    mask_path = mask_folder / f"{frame}.png"
    raw = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if raw is None:
        raise FileNotFoundError(mask_path)
    raw01 = (raw > 0).astype(np.uint8)
    mask_np = undistort_mask(raw01, K_dist, dist, K_new, (u_cam.width, u_cam.height))
    mask_np = (mask_np > 0).astype(np.uint8)
    mask = torch.from_numpy(mask_np).to(DEVICE)

    # ── splat data from the live scene → GPU tensors ───────────────────────────
    sd = lf.get_scene().get_node(splat_node).splat_data()
    means  = torch.as_tensor(sd.get_means().numpy(),    device=DEVICE, dtype=DTYPE)
    scales = torch.as_tensor(sd.get_scaling().numpy(),  device=DEVICE, dtype=DTYPE)
    quats  = torch.as_tensor(sd.get_rotation().numpy(), device=DEVICE, dtype=DTYPE)
    opacity = torch.as_tensor(sd.get_opacity().numpy(), device=DEVICE, dtype=DTYPE).reshape(-1)
    print(f"GS count: {means.shape[0]}")

    # ── project + select (all on GPU) ──────────────────────────────────────────
    cam     = build_camera(R, t)
    Sigma3D = compute_sigma3d(quats, scales)
    x_proj, y_proj, Sigma2D, z = project_gaussians(means, Sigma3D, cam, fx, fy, cx, cy)
    contributing = select_contributing(x_proj, y_proj, Sigma2D, z, mask)

    if apply:
        select_splats(contributing)

    # return a CPU numpy bool array so the existing voting loop still works
    return contributing.cpu().numpy()