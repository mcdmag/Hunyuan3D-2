"""Pure PyTorch rasterizer for Apple Silicon MPS.

Replaces the custom_rasterizer C++ kernel with fully vectorized GPU operations.
No Python for-loops over individual triangles or pixels.

Strategy:
1. Compute barycentric coords for all pixels in each triangle's bbox (GPU batched)
2. Collect all valid fragments (pixel, depth, face, barycentrics)
3. Sort by pixel then depth, take closest per pixel (vectorized)
"""

import torch


@torch.no_grad()
def rasterize(pos, tri, resolution, clamp_depth=torch.zeros(0), use_depth_prior=0):
    """Rasterize triangles — fully vectorized, MPS-compatible."""
    device = pos.device
    H, W = resolution

    verts = pos[0]  # [V, 4]
    w_clip = verts[:, 3:4].clamp(min=1e-8)
    ndc = verts[:, :3] / w_clip

    vx = (ndc[:, 0] * 0.5 + 0.5) * (W - 1)
    vy = (ndc[:, 1] * 0.5 + 0.5) * (H - 1)
    vz = ndc[:, 2]

    tri_long = tri.long()
    F_count = tri_long.shape[0]

    ax, ay, az = vx[tri_long[:, 0]], vy[tri_long[:, 0]], vz[tri_long[:, 0]]
    bx, by, bz = vx[tri_long[:, 1]], vy[tri_long[:, 1]], vz[tri_long[:, 1]]
    cx, cy, cz = vx[tri_long[:, 2]], vy[tri_long[:, 2]], vz[tri_long[:, 2]]

    # Bounding boxes
    tri_min_x = torch.stack([ax, bx, cx]).min(0).values.floor().long().clamp(0, W - 1)
    tri_max_x = torch.stack([ax, bx, cx]).max(0).values.ceil().long().clamp(0, W - 1)
    tri_min_y = torch.stack([ay, by, cy]).min(0).values.floor().long().clamp(0, H - 1)
    tri_max_y = torch.stack([ay, by, cy]).max(0).values.ceil().long().clamp(0, H - 1)

    denom = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
    valid_tri = (denom.abs() > 1e-10) & (tri_max_x >= tri_min_x) & (tri_max_y >= tri_min_y)

    valid_idx = valid_tri.nonzero(as_tuple=True)[0]
    if valid_idx.numel() == 0:
        return (torch.zeros(H, W, dtype=torch.int32, device=device),
                torch.zeros(H, W, 3, dtype=torch.float32, device=device))

    # Collect all fragments across batches of triangles
    all_pixel_idx = []  # flat pixel index (y * W + x)
    all_depth = []
    all_face = []
    all_w0 = []
    all_w1 = []
    all_w2 = []

    BATCH = 1024
    for batch_start in range(0, valid_idx.numel(), BATCH):
        batch_end = min(batch_start + BATCH, valid_idx.numel())
        bidx = valid_idx[batch_start:batch_end]
        B = bidx.numel()

        b_ax, b_ay, b_az = ax[bidx], ay[bidx], az[bidx]
        b_bx, b_by, b_bz = bx[bidx], by[bidx], bz[bidx]
        b_cx, b_cy, b_cz = cx[bidx], cy[bidx], cz[bidx]
        b_denom = denom[bidx]
        b_min_x, b_max_x = tri_min_x[bidx], tri_max_x[bidx]
        b_min_y, b_max_y = tri_min_y[bidx], tri_max_y[bidx]

        max_w = (b_max_x - b_min_x + 1).max().item()
        max_h = (b_max_y - b_min_y + 1).max().item()
        if max_w <= 0 or max_h <= 0:
            continue

        # Local pixel grids offset to global coords: [B, max_h, max_w]
        local_y = torch.arange(max_h, device=device, dtype=torch.float32)
        local_x = torch.arange(max_w, device=device, dtype=torch.float32)
        gy, gx = torch.meshgrid(local_y, local_x, indexing='ij')

        px_g = gx.unsqueeze(0) + b_min_x.float().view(B, 1, 1)
        py_g = gy.unsqueeze(0) + b_min_y.float().view(B, 1, 1)

        in_bbox = (
            (px_g <= b_max_x.float().view(B, 1, 1)) &
            (py_g <= b_max_y.float().view(B, 1, 1)) &
            (px_g < W) & (py_g < H) & (px_g >= 0) & (py_g >= 0)
        )

        # Barycentric coords: [B, max_h, max_w]
        inv_d = 1.0 / b_denom.view(B, 1, 1)
        w0 = ((b_by.view(B,1,1) - b_cy.view(B,1,1)) * (px_g - b_cx.view(B,1,1)) +
              (b_cx.view(B,1,1) - b_bx.view(B,1,1)) * (py_g - b_cy.view(B,1,1))) * inv_d
        w1 = ((b_cy.view(B,1,1) - b_ay.view(B,1,1)) * (px_g - b_cx.view(B,1,1)) +
              (b_ax.view(B,1,1) - b_cx.view(B,1,1)) * (py_g - b_cy.view(B,1,1))) * inv_d
        w2 = 1.0 - w0 - w1

        inside = (w0 >= -1e-5) & (w1 >= -1e-5) & (w2 >= -1e-5) & in_bbox
        if not inside.any():
            continue

        depth = w0 * b_az.view(B,1,1) + w1 * b_bz.view(B,1,1) + w2 * b_cz.view(B,1,1)

        # Gather valid fragments
        face_ids = bidx.view(B, 1, 1).expand(B, max_h, max_w)
        flat_pixel = (py_g.long() * W + px_g.long())

        all_pixel_idx.append(flat_pixel[inside].long())
        all_depth.append(depth[inside])
        all_face.append(face_ids[inside].int() + 1)  # 1-indexed
        all_w0.append(w0[inside])
        all_w1.append(w1[inside])
        all_w2.append(w2[inside])

    if not all_pixel_idx:
        return (torch.zeros(H, W, dtype=torch.int32, device=device),
                torch.zeros(H, W, 3, dtype=torch.float32, device=device))

    # Concatenate all fragments
    pixel_idx = torch.cat(all_pixel_idx)   # [N]
    depths = torch.cat(all_depth)          # [N]
    faces = torch.cat(all_face)            # [N]
    w0_all = torch.cat(all_w0)             # [N]
    w1_all = torch.cat(all_w1)             # [N]
    w2_all = torch.cat(all_w2)             # [N]

    # Resolve depth: for each pixel, keep the fragment with minimum depth.
    # Sort by pixel_idx first, then by depth within each pixel.
    # Use (pixel_idx * large_constant + depth) as sort key.
    depth_range = depths.max() - depths.min() + 1.0
    sort_key = pixel_idx.float() * depth_range + depths
    sorted_order = sort_key.argsort()

    pixel_sorted = pixel_idx[sorted_order]
    # Take first occurrence of each pixel (= closest depth after sort)
    # unique returns the first occurrence when input is sorted
    _, first_idx = torch.unique(pixel_sorted, return_inverse=True)
    # Get indices of first occurrences
    unique_pixels, inverse = torch.unique(pixel_sorted, return_inverse=True)
    # Find first occurrence index for each unique pixel
    first_occ = torch.zeros(unique_pixels.numel(), dtype=torch.long, device=device)
    # scatter first occurrence: reverse iterate to get first
    arange = torch.arange(pixel_sorted.numel() - 1, -1, -1, device=device)
    first_occ.scatter_(0, inverse, arange)
    # Now first_occ[i] = index in sorted_order of the first (closest) fragment for unique_pixels[i]

    winner_sorted_idx = first_occ
    winner_orig_idx = sorted_order[winner_sorted_idx]

    # Write results
    findices = torch.zeros(H * W, dtype=torch.int32, device=device)
    bary_flat = torch.zeros(H * W, 3, dtype=torch.float32, device=device)

    win_pixels = pixel_idx[winner_orig_idx]
    findices[win_pixels] = faces[winner_orig_idx]
    bary_flat[win_pixels, 0] = w0_all[winner_orig_idx]
    bary_flat[win_pixels, 1] = w1_all[winner_orig_idx]
    bary_flat[win_pixels, 2] = w2_all[winner_orig_idx]

    return findices.view(H, W), bary_flat.view(H, W, 3)


def interpolate(col, findices, barycentric, tri):
    """Interpolate vertex attributes using barycentric coordinates."""
    f = findices - 1 + (findices == 0)
    vcol = col[0, tri.long()[f.long()]]
    result = barycentric.view(*barycentric.shape, 1) * vcol
    result = torch.sum(result, axis=-2)
    return result.view(1, *result.shape)
