"""
Image-space cell placement.

Given:
- a segmented histology image (label map with R regions),
- a soft cluster→region assignment for each cell (from diffusion label propagation),
- a doublet flag per cell,

place each cell at an (x, y) pixel in the image such that:
  - doublets land on the shared border between their two most-likely regions
    (the two regions with the highest posterior under label propagation),
  - the closest-to-centroid fraction of non-doublet cells per cluster is anchored
    at the assigned region's centroid,
  - all remaining non-doublet cells settle by graph diffusion of (x, y) along
    the scRNA-seq kNN graph (anchors clamped).

Doublets-on-shared-boundary is the biologically interesting bit: they mark the
spatial interface between two cell populations and therefore help constrain
which cluster maps to which region.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp
from collections import defaultdict


# ---------------------------------------------------------------------------
# Region boundary precomputation
# ---------------------------------------------------------------------------

def compute_region_boundaries(
    label_image: np.ndarray,
) -> tuple[dict, dict]:
    """
    Walk the label map once and collect:
      - perimeter[r]                 : (P_r, 2) array of (x, y) pixels on region r's outer perimeter
      - shared[(r1, r2)] with r1<r2  : (P, 2) array of (x, y) pixels of region r1 that are 4-adjacent to r2

    Background (label 0) is treated as a region for the perimeter calculation
    only (so single-region islands still have a perimeter), but never used for
    shared-boundary lookups.
    """
    H, W = label_image.shape
    perimeter: dict[int, list] = defaultdict(list)
    shared: dict[tuple[int, int], list] = defaultdict(list)

    # 4-neighbour shifts
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        ys, xs = np.mgrid[0:H, 0:W]
        ny, nx = ys + dy, xs + dx
        in_bounds = (ny >= 0) & (ny < H) & (nx >= 0) & (nx < W)

        lbl_self = label_image
        lbl_nbr = np.where(in_bounds, label_image[np.clip(ny, 0, H - 1), np.clip(nx, 0, W - 1)], -1)
        edge_mask = (lbl_self > 0) & (lbl_self != lbl_nbr)

        ey, ex = np.where(edge_mask)
        for y, x in zip(ey, ex):
            r = int(lbl_self[y, x])
            n = int(lbl_nbr[y, x])
            perimeter[r].append((x, y))
            if n > 0 and n != r:
                key = (min(r, n), max(r, n))
                # store the side-r pixel (the one inside region r)
                if r == key[0]:
                    shared[key].append((x, y))

    perim_out = {r: np.unique(np.asarray(v, dtype=np.int32), axis=0)
                 for r, v in perimeter.items()}
    shared_out = {k: np.unique(np.asarray(v, dtype=np.int32), axis=0)
                  for k, v in shared.items()}
    return perim_out, shared_out


# ---------------------------------------------------------------------------
# Image-space placement
# ---------------------------------------------------------------------------

def place_cells_in_image(
    label_image: np.ndarray,
    region_props_df: pd.DataFrame,
    cluster_col: np.ndarray,
    sel_mask: np.ndarray,
    doublet_mask: np.ndarray,
    soft_assignments: np.ndarray,   # (N, R) probabilities from label propagation
    region_label_order: list,        # length R: label of each column in soft_assignments
    cluster_to_region: dict,         # cluster str → region label int
    transition_matrix: sp.csr_matrix,
    anchor_frac: float = 0.20,
    n_iter: int = 60,
    alpha: float = 0.7,
    rng_seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute (N, 2) pixel coordinates for every cell in `label_image` space.

    Returns
    -------
    xy : (N, 2) float array — (x, y) image pixels
    placement_kind : (N,) int array — 0=unselected, 1=anchor (centroid),
                                       2=diffused, 3=doublet-on-shared-border,
                                       4=doublet-on-own-perimeter (fallback)
    """
    rng = np.random.default_rng(rng_seed)
    N = len(cluster_col)
    xy = np.zeros((N, 2), dtype=np.float64)
    kind = np.zeros(N, dtype=np.int8)

    perimeter, shared = compute_region_boundaries(label_image)

    # Region centroids in image space
    region_centroid = {
        int(r["label"]): np.array([r["centroid_x"], r["centroid_y"]], dtype=np.float64)
        for _, r in region_props_df.iterrows()
    }

    # Region label → column index in soft_assignments
    rlabel_to_col = {int(lbl): i for i, lbl in enumerate(region_label_order)}

    anchor_mask = np.zeros(N, dtype=bool)

    # --- 1) Non-doublet centroid anchors --------------------------------------
    for cl in np.unique(cluster_col[sel_mask]):
        region_lbl = cluster_to_region.get(str(cl), -1)
        if region_lbl < 0 or region_lbl not in region_centroid:
            continue
        cells = np.where((cluster_col == cl) & sel_mask & ~doublet_mask)[0]
        if len(cells) == 0:
            continue
        # take fraction closest (in soft_assignments space) to this region
        col = rlabel_to_col.get(int(region_lbl), -1)
        if col < 0:
            # fallback: take all
            chosen = cells
        else:
            scores = soft_assignments[cells, col]
            n_anchor = max(1, int(len(cells) * anchor_frac))
            chosen = cells[np.argsort(-scores)[:n_anchor]]
        centroid = region_centroid[int(region_lbl)]
        # small jitter so points don't stack
        jitter = rng.normal(0, max(label_image.shape) * 0.005, (len(chosen), 2))
        xy[chosen] = centroid[None, :] + jitter
        anchor_mask[chosen] = True
        kind[chosen] = 1

    # --- 2) Doublets on shared boundary between top-2 regions -----------------
    doublet_idx = np.where(doublet_mask & sel_mask)[0]
    for i in doublet_idx:
        probs = soft_assignments[i]
        top2 = np.argsort(-probs)[:2]
        if probs[top2[0]] <= 0:
            # no signal — leave at its cluster's region centroid
            cl = cluster_col[i]
            r = cluster_to_region.get(str(cl), -1)
            if r in region_centroid:
                xy[i] = region_centroid[int(r)]
                anchor_mask[i] = True
                kind[i] = 4
            continue

        r1 = int(region_label_order[top2[0]])
        # if top-2 is meaningful (nonzero probability), look for shared border
        placed = False
        if len(top2) > 1 and probs[top2[1]] > 0:
            r2 = int(region_label_order[top2[1]])
            key = (min(r1, r2), max(r1, r2))
            if key in shared and len(shared[key]) > 0:
                pix = shared[key][rng.integers(len(shared[key]))]
                xy[i] = pix.astype(np.float64) + rng.normal(0, 1.0, 2)
                anchor_mask[i] = True
                kind[i] = 3
                placed = True
        if not placed:
            # fallback: random perimeter pixel of r1
            if r1 in perimeter and len(perimeter[r1]) > 0:
                pix = perimeter[r1][rng.integers(len(perimeter[r1]))]
                xy[i] = pix.astype(np.float64) + rng.normal(0, 1.0, 2)
                anchor_mask[i] = True
                kind[i] = 4
            elif r1 in region_centroid:
                xy[i] = region_centroid[r1]
                anchor_mask[i] = True
                kind[i] = 4

    # --- 3) Remaining non-doublet, non-anchor cells: graph diffusion ----------
    # Initialise un-anchored selected cells at their assigned region centroid
    free = sel_mask & ~anchor_mask
    for i in np.where(free)[0]:
        cl = cluster_col[i]
        r = cluster_to_region.get(str(cl), -1)
        if r in region_centroid:
            xy[i] = region_centroid[int(r)]
        else:
            # fallback: use soft-argmax
            best = int(np.argmax(soft_assignments[i])) if soft_assignments[i].sum() > 0 else -1
            if 0 <= best < len(region_label_order):
                lbl = int(region_label_order[best])
                xy[i] = region_centroid.get(lbl, np.array([label_image.shape[1] / 2,
                                                            label_image.shape[0] / 2]))

    # Iterate: x_new = α · neighbour_mean + (1-α) · x_init; clamp anchors
    T = transition_matrix
    Y = xy.copy()
    F = xy.copy()
    anchored = anchor_mask | ~sel_mask  # unselected stay where placed (zeros), anchors stay clamped

    for _ in range(n_iter):
        F_new = alpha * T.dot(F) + (1.0 - alpha) * Y
        F_new[anchored] = Y[anchored]
        delta = np.abs(F_new - F).max()
        F = F_new
        if delta < 1e-3:
            break

    # tag diffused
    diffused = sel_mask & ~anchor_mask
    kind[diffused] = 2

    # clamp to image bounds
    H, W = label_image.shape
    F[:, 0] = np.clip(F[:, 0], 0, W - 1)
    F[:, 1] = np.clip(F[:, 1], 0, H - 1)

    return F, kind
