"""
Image-space cell placement constrained by the histology segmentation.

Algorithm
---------
Given a label image (R regions over a (H, W) raster), a cluster→region
assignment, an scRNA-seq kNN graph in expression space, and a doublet flag:

1. Doublets are classified by **cluster proximity**: each doublet votes its
   kNN-graph weight into the cluster of every neighbour; the top-2 clusters
   are the two it bridges. The two clusters' assigned regions define the
   border the doublet should sit on.

2. Non-doublet cells of cluster C with region R are scattered uniformly at
   random across the **pixel mask of region R**. The closest-to-centroid
   `anchor_frac` fraction (in the expression embedding) are pinned at the
   region centroid (snapped to a pixel inside the region).

3. The free (non-anchor, non-doublet) cells then **diffuse along the
   scRNA-seq kNN graph**, but every step their new (x, y) is projected
   back to the **nearest pixel inside their home region** using a
   per-region KDTree. So cells smooth out by expression similarity but
   never cross a segmentation boundary.

4. Doublets are placed on the **shared border** between the two regions of
   their top-2 clusters; they stay clamped during diffusion. If the two
   regions share no boundary in the image (spatially non-adjacent),
   they fall back to the own-cluster region's perimeter.

placement_kind legend (returned alongside xy):
   0 = unselected         1 = anchor (centroid, in region)
   2 = diffused (in region)
   3 = doublet on shared border between top-2 clusters' regions
   4 = doublet on own-cluster region perimeter (fallback)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp
from collections import defaultdict, Counter
from scipy.spatial import cKDTree


# ---------------------------------------------------------------------------
# Region geometry precomputation
# ---------------------------------------------------------------------------

def compute_region_boundaries(label_image: np.ndarray) -> tuple[dict, dict]:
    """
    Walk the label map once and collect, in image pixel space:
      - perimeter[r]                : (P, 2) int array of (x, y) outer-perimeter pixels of region r
      - shared[(r1, r2)] (r1 < r2) : (P, 2) int array of region-r1 pixels 4-adjacent to a region-r2 pixel

    Background (label 0) is ignored for shared-boundary keys.
    """
    H, W = label_image.shape
    perimeter: dict[int, list] = defaultdict(list)
    shared: dict[tuple[int, int], list] = defaultdict(list)

    lbl = label_image
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        ny = np.clip(np.arange(H)[:, None] + dy, 0, H - 1)
        nx = np.clip(np.arange(W)[None, :] + dx, 0, W - 1)
        oob = (np.arange(H)[:, None] + dy < 0) | (np.arange(H)[:, None] + dy >= H) | \
              (np.arange(W)[None, :] + dx < 0) | (np.arange(W)[None, :] + dx >= W)
        lbl_nbr = np.where(oob, -1, lbl[ny, nx])
        edge = (lbl > 0) & (lbl != lbl_nbr)
        ey, ex = np.where(edge)
        if len(ey) == 0:
            continue
        rs = lbl[ey, ex].astype(np.int32)
        ns = lbl_nbr[ey, ex].astype(np.int32)
        for x, y, r, n in zip(ex.tolist(), ey.tolist(), rs.tolist(), ns.tolist()):
            perimeter[r].append((x, y))
            if n > 0 and n != r:
                a, b = (r, n) if r < n else (n, r)
                if r == a:
                    shared[(a, b)].append((x, y))

    perim_out = {r: np.unique(np.asarray(v, dtype=np.int32), axis=0)
                 for r, v in perimeter.items()}
    shared_out = {k: np.unique(np.asarray(v, dtype=np.int32), axis=0)
                  for k, v in shared.items()}
    return perim_out, shared_out


def _region_pixel_index(label_image: np.ndarray) -> dict[int, np.ndarray]:
    """region_label -> (P, 2) int array of (x, y) pixels belonging to that region."""
    H, W = label_image.shape
    out: dict[int, np.ndarray] = {}
    for r in np.unique(label_image):
        if r <= 0:
            continue
        ys, xs = np.where(label_image == r)
        out[int(r)] = np.column_stack([xs, ys]).astype(np.int32)
    return out


# ---------------------------------------------------------------------------
# Doublet → top-2 clusters by kNN-graph proximity
# ---------------------------------------------------------------------------

def doublet_top2_clusters(
    transition_matrix: sp.csr_matrix,
    cluster_col: np.ndarray,
    doublet_mask: np.ndarray,
    sel_mask: np.ndarray,
) -> dict[int, tuple[str, str | None]]:
    """
    For each doublet i, accumulate kNN-graph edge weight into the cluster of
    every neighbour j (regardless of doublet status). The two clusters with
    the highest summed weight are returned as (top1, top2).

    Returns {cell_index: (top1_cluster, top2_cluster or None)}.
    """
    T = transition_matrix.tocsr()
    out: dict[int, tuple[str, str | None]] = {}
    doublet_idx = np.where(doublet_mask & sel_mask)[0]
    for i in doublet_idx:
        start, end = T.indptr[i], T.indptr[i + 1]
        nbr_idx = T.indices[start:end]
        nbr_w = T.data[start:end]
        if len(nbr_idx) == 0:
            out[int(i)] = (str(cluster_col[i]), None)
            continue
        votes: dict[str, float] = defaultdict(float)
        for j, w in zip(nbr_idx.tolist(), nbr_w.tolist()):
            votes[str(cluster_col[j])] += float(w)
        ranked = sorted(votes.items(), key=lambda kv: -kv[1])
        top1 = ranked[0][0] if ranked else str(cluster_col[i])
        top2 = ranked[1][0] if len(ranked) > 1 else None
        out[int(i)] = (top1, top2)
    return out


# ---------------------------------------------------------------------------
# Main placement
# ---------------------------------------------------------------------------

def place_cells_in_image(
    label_image: np.ndarray,
    region_props_df: pd.DataFrame,
    cluster_col: np.ndarray,
    sel_mask: np.ndarray,
    doublet_mask: np.ndarray,
    embedding_coords: np.ndarray,        # (N, 2) UMAP/tSNE for picking anchors
    cluster_to_region: dict,              # str cluster -> int region label
    transition_matrix: sp.csr_matrix,     # (N, N) row-stochastic, used for diffusion
    expression_graph: sp.csr_matrix | None = None,
                                          # (N, N) kNN in PCA/expression space,
                                          # used to find each doublet's top-2 clusters.
                                          # Falls back to transition_matrix if None.
    anchor_frac: float = 0.20,
    n_iter: int = 60,
    alpha: float = 0.7,
    rng_seed: int = 0,
    # kept for backward compat with callers that still pass them; unused.
    soft_assignments: np.ndarray | None = None,
    region_label_order: list | None = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """
    Place every cell at an (x, y) image pixel. See module docstring.

    Returns
    -------
    xy : (N, 2) float — image pixel coordinates per cell
    placement_kind : (N,) int8 — see module docstring
    debug : dict — {doublet_top2: {i: (c1, c2)}}, useful for diagnostics
    """
    rng = np.random.default_rng(rng_seed)
    N = len(cluster_col)
    H, W = label_image.shape
    xy = np.zeros((N, 2), dtype=np.float64)
    kind = np.zeros(N, dtype=np.int8)
    anchor_mask = np.zeros(N, dtype=bool)

    # Region geometry
    perimeter, shared = compute_region_boundaries(label_image)
    region_pixels = _region_pixel_index(label_image)
    region_kdtree = {r: cKDTree(p) for r, p in region_pixels.items() if len(p) > 0}
    region_centroid = {
        int(r["label"]): np.array([r["centroid_x"], r["centroid_y"]], dtype=np.float64)
        for _, r in region_props_df.iterrows()
    }

    def snap_into_region(pt: np.ndarray, r: int) -> np.ndarray:
        if r not in region_kdtree:
            return pt
        _, idx = region_kdtree[r].query(pt)
        return region_kdtree[r].data[idx].astype(np.float64)

    # ---- 1. Doublet top-2 by cluster proximity (kNN votes) ------------------
    voting_graph = expression_graph if expression_graph is not None else transition_matrix
    top2 = doublet_top2_clusters(voting_graph, cluster_col,
                                  doublet_mask, sel_mask)

    # ---- 2. Non-doublet cells: random pixel inside assigned region ----------
    # Track each cell's home region so the diffusion step can project back.
    cell_region = np.full(N, -1, dtype=int)
    for cl in np.unique(cluster_col[sel_mask]):
        r = int(cluster_to_region.get(str(cl), -1))
        if r < 0 or r not in region_pixels:
            continue
        cells = np.where((cluster_col == cl) & sel_mask & ~doublet_mask)[0]
        if len(cells) == 0:
            continue
        cell_region[cells] = r
        pixels = region_pixels[r]
        idx = rng.integers(0, len(pixels), size=len(cells))
        xy[cells] = pixels[idx].astype(np.float64)

        # Anchor closest-to-centroid in expression embedding → snap to centroid
        c_centroid_emb = embedding_coords[cells].mean(axis=0)
        d_emb = np.linalg.norm(embedding_coords[cells] - c_centroid_emb, axis=1)
        n_anchor = max(1, int(len(cells) * anchor_frac))
        anchors = cells[np.argsort(d_emb)[:n_anchor]]
        region_c = region_centroid.get(r, pixels[len(pixels) // 2].astype(np.float64))
        for a in anchors:
            xy[a] = snap_into_region(region_c, r)
        anchor_mask[anchors] = True
        kind[anchors] = 1

    # ---- 3. Doublets: shared border between top-2 clusters' regions ---------
    for i, (c1, c2) in top2.items():
        r1 = int(cluster_to_region.get(c1, -1))
        r2 = int(cluster_to_region.get(c2, -1)) if c2 is not None else -1
        placed = False
        if r1 >= 0 and r2 >= 0 and r1 != r2:
            key = (min(r1, r2), max(r1, r2))
            pix = shared.get(key)
            if pix is not None and len(pix) > 0:
                p = pix[rng.integers(len(pix))]
                xy[i] = p.astype(np.float64)
                anchor_mask[i] = True
                kind[i] = 3
                placed = True
        if not placed and r1 >= 0 and r1 in perimeter and len(perimeter[r1]) > 0:
            p = perimeter[r1][rng.integers(len(perimeter[r1]))]
            xy[i] = p.astype(np.float64)
            anchor_mask[i] = True
            kind[i] = 4
            placed = True
        if not placed and r1 in region_centroid:
            xy[i] = region_centroid[r1]
            anchor_mask[i] = True
            kind[i] = 4
        # doublets are not assigned a "home region" for projection; they're clamped
        cell_region[i] = -1

    # ---- 4. Region-constrained diffusion ------------------------------------
    # Free cells = selected, non-doublet, non-anchor. They diffuse along the
    # kNN graph but get projected back inside their home region every step.
    free = sel_mask & ~anchor_mask & ~doublet_mask
    free_idx = np.where(free)[0]
    kind[free_idx] = 2

    T = transition_matrix
    Y = xy.copy()
    F = xy.copy()
    clamped = anchor_mask | ~sel_mask  # doublets are in anchor_mask too

    for _ in range(n_iter):
        F_new = alpha * T.dot(F) + (1.0 - alpha) * Y
        F_new[clamped] = Y[clamped]

        # Project free cells back to their region mask if they leaked out.
        for i in free_idx:
            r = cell_region[i]
            if r < 0:
                continue
            xi, yi = F_new[i]
            yi_int = int(round(yi))
            xi_int = int(round(xi))
            if 0 <= yi_int < H and 0 <= xi_int < W and label_image[yi_int, xi_int] == r:
                continue
            F_new[i] = snap_into_region(F_new[i], r)

        delta = float(np.abs(F_new - F).max())
        F = F_new
        if delta < 0.5:  # half a pixel ⇒ converged in this raster
            break

    # Clip to image bounds (safety)
    F[:, 0] = np.clip(F[:, 0], 0, W - 1)
    F[:, 1] = np.clip(F[:, 1], 0, H - 1)

    return F, kind, {"doublet_top2": top2}
