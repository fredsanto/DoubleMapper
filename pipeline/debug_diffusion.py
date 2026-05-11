#!/usr/bin/env python3
"""
Standalone debugger for the diffusion / label-propagation mapping pipeline.

Usage:
    python debug_diffusion.py                    # synthetic data
    python debug_diffusion.py --loom my.loom     # real loom + synthetic regions
    python -m pdb debug_diffusion.py             # step through with pdb

Each stage prints diagnostics so you can see exactly where propagation breaks.
Insert  `breakpoint()`  anywhere to drop into pdb.
"""
from __future__ import annotations

import argparse
import sys
import os

import numpy as np
import pandas as pd
import scipy.sparse as sp

# ── make sure pipeline/ is on the path ───────────────────────────────────────
sys.path.insert(0, os.path.dirname(__file__))

from mapping import (
    build_umap_knn_graph,
    build_expr_knn_graph,
    label_propagation,
    merge_clusters_to_target,
    merge_regions_to_target,
    assign_clusters_to_regions,
    prepare_mapping_context,
    execute_mapping_config,
    _cluster_centroids,
    _normalize_coords,
)


# ─────────────────────────────────────────────────────────────────────────────
# Synthetic data helpers
# ─────────────────────────────────────────────────────────────────────────────

def make_synthetic_adata(n_cells: int = 400, n_clusters: int = 5, seed: int = 0):
    """Return a minimal AnnData with UMAP coords and Leiden labels (no real counts)."""
    import anndata
    rng = np.random.default_rng(seed)

    # Lay out clusters as 2-D Gaussians
    centers = rng.uniform(0, 10, size=(n_clusters, 2))
    per_cluster = n_cells // n_clusters
    coords_list, labels_list = [], []
    for i, c in enumerate(centers):
        pts = rng.normal(loc=c, scale=0.8, size=(per_cluster, 2))
        coords_list.append(pts)
        labels_list.extend([str(i)] * per_cluster)

    coords = np.vstack(coords_list).astype(np.float32)
    n_actual = len(labels_list)

    obs = pd.DataFrame({"leiden": labels_list}, index=[f"cell_{i}" for i in range(n_actual)])

    # Dummy X (just noise — not used by mapping, but required by AnnData)
    X = rng.normal(size=(n_actual, 20)).astype(np.float32)

    adata = anndata.AnnData(X=X, obs=obs)
    adata.obsm["X_umap"] = coords
    adata.obsm["X_tsne"] = coords  # reuse for simplicity
    return adata


def make_synthetic_regions(n_regions: int = 5, image_shape=(512, 512), seed: int = 1):
    """Return (label_map, region_props_df) for synthetic square regions."""
    H, W = image_shape
    rng = np.random.default_rng(seed)
    centers = rng.uniform(50, min(H, W) - 50, size=(n_regions, 2))

    label_map = np.zeros((H, W), dtype=np.int32)
    rows_list = []

    for idx, (cy, cx) in enumerate(centers, start=1):
        r0 = max(0, int(cy) - 40)
        r1 = min(H, int(cy) + 40)
        c0 = max(0, int(cx) - 40)
        c1 = min(W, int(cx) + 40)
        label_map[r0:r1, c0:c1] = idx
        area = (r1 - r0) * (c1 - c0)
        rows_list.append({"label": idx, "area": area,
                          "centroid_y": cy, "centroid_x": cx})

    region_df = pd.DataFrame(rows_list)
    return label_map, region_df


# ─────────────────────────────────────────────────────────────────────────────
# Diagnostic helpers
# ─────────────────────────────────────────────────────────────────────────────

def _sep(title=""):
    w = 60
    if title:
        pad = (w - len(title) - 2) // 2
        print("\n" + "─" * pad + f" {title} " + "─" * (w - pad - len(title) - 2))
    else:
        print("\n" + "─" * w)


def inspect_transition_matrix(T: sp.csr_matrix):
    _sep("Transition matrix")
    print(f"  shape          : {T.shape}")
    print(f"  nnz            : {T.nnz}")
    row_sums = np.array(T.sum(axis=1)).ravel()
    print(f"  row-sum  min/max/mean : {row_sums.min():.4f} / {row_sums.max():.4f} / {row_sums.mean():.4f}")
    zero_rows = (row_sums == 0).sum()
    print(f"  zero rows      : {zero_rows}  (cells with NO neighbours — cannot receive signal)")
    if zero_rows:
        print("  *** WARNING: zero-row cells will never be assigned! ***")


def inspect_anchors(anchor_mask, anchor_region_ids, n_regions):
    _sep("Anchor setup")
    n_anchors = anchor_mask.sum()
    n_cells   = len(anchor_mask)
    print(f"  total cells    : {n_cells}")
    print(f"  anchor cells   : {n_anchors}  ({100*n_anchors/n_cells:.1f}%)")
    print(f"  n_regions_eff  : {n_regions}")
    for r in range(n_regions):
        cnt = ((anchor_region_ids == r) & anchor_mask).sum()
        print(f"    region idx {r}: {cnt} anchors")
    no_anchor_regions = [r for r in range(n_regions)
                         if ((anchor_region_ids == r) & anchor_mask).sum() == 0]
    if no_anchor_regions:
        print(f"  *** WARNING: regions {no_anchor_regions} have NO anchors → those labels can never propagate! ***")


def inspect_propagation_result(F, anchor_mask, n_regions):
    _sep("After label_propagation")
    N = F.shape[0]
    row_sums = F.sum(axis=1)
    unresolved = (~anchor_mask) & (row_sums < 1e-6)
    print(f"  cells with F.sum == 0 (unresolved): {unresolved.sum()}  ({100*unresolved.sum()/N:.1f}%)")
    resolved_non_anchor = (~anchor_mask) & (row_sums >= 1e-6)
    print(f"  non-anchor cells resolved          : {resolved_non_anchor.sum()}")
    print(f"  anchor cells                       : {anchor_mask.sum()}")
    if unresolved.sum() > 0:
        print("  *** Cells with zero signal will fall back to cluster-centroid assignment ***")

    # Per-region soft probability stats
    assignments = F.argmax(axis=1)
    assignments[unresolved] = -1
    print("\n  Hard assignments (before fallback):")
    for r in range(n_regions):
        cnt = (assignments == r).sum()
        print(f"    region idx {r}: {cnt} cells")
    print(f"    unresolved  : {(assignments == -1).sum()} cells")


# ─────────────────────────────────────────────────────────────────────────────
# Instrumented label_propagation (same logic, extra diagnostics)
# ─────────────────────────────────────────────────────────────────────────────

def label_propagation_debug(
    transition_matrix: sp.csr_matrix,
    anchor_mask: np.ndarray,
    anchor_region_ids: np.ndarray,
    n_regions: int,
    n_iter: int = 30,
    alpha: float = 0.85,
    tol: float = 1e-4,
    verbose: bool = True,
):
    N = transition_matrix.shape[0]

    Y = np.zeros((N, n_regions), dtype=np.float32)
    valid = anchor_mask & (anchor_region_ids >= 0)
    for i in np.where(valid)[0]:
        rid = anchor_region_ids[i]
        if 0 <= rid < n_regions:
            Y[i, rid] = 1.0

    # Diagnostic: how many anchors actually got a Y entry?
    y_set = (Y.sum(axis=1) > 0).sum()
    if verbose:
        print(f"\n  Y matrix: {y_set} cells have a non-zero row  (should equal n_anchors={anchor_mask.sum()})")
        if y_set != anchor_mask.sum():
            print("  *** MISMATCH: some anchors have anchor_region_ids out of [0, n_regions) ***")

    F = Y.copy()

    converged_at = n_iter
    for step in range(n_iter):
        F_new = alpha * transition_matrix.dot(F) + (1 - alpha) * Y
        F_new[anchor_mask] = Y[anchor_mask]
        delta = float(np.abs(F_new - F).max())
        F = F_new
        if verbose and (step < 5 or step % 10 == 9):
            cells_with_signal = (F.sum(axis=1) > 1e-6).sum()
            print(f"  step {step+1:3d}: delta={delta:.2e}  cells_with_signal={cells_with_signal}/{N}")
        if delta < tol:
            converged_at = step + 1
            if verbose:
                print(f"  → converged at step {converged_at} (delta={delta:.2e} < tol={tol})")
            break

    if converged_at == n_iter and verbose:
        print(f"  → did NOT converge in {n_iter} steps (final delta={delta:.2e})")

    confidence  = F.max(axis=1)
    assignments = F.argmax(axis=1).astype(int)
    unresolved  = (~anchor_mask) & (F.sum(axis=1) < 1e-6)
    assignments[unresolved] = -1

    inspect_propagation_result(F, anchor_mask, n_regions)
    return assignments, confidence, F


# ─────────────────────────────────────────────────────────────────────────────
# Main debug run
# ─────────────────────────────────────────────────────────────────────────────

def run_debug(args):
    # ── 1. Load / generate data ───────────────────────────────────────────────
    _sep("Data loading")
    if args.loom:
        from scrna import load_loom, run_scrna_pipeline
        print(f"  Loading loom: {args.loom}")
        adata_raw = load_loom(args.loom)
        print(f"  {adata_raw.n_obs} cells × {adata_raw.n_vars} genes")
        adata = run_scrna_pipeline(adata_raw, embedding=args.embedding)
        print(f"  After QC: {adata.n_obs} cells, {len(adata.obs['leiden'].unique())} clusters")
    else:
        print(f"  No loom supplied — using synthetic data ({args.n_cells} cells, {args.n_clusters} clusters)")
        adata = make_synthetic_adata(n_cells=args.n_cells, n_clusters=args.n_clusters)

    _sep("Regions")
    _, region_df = make_synthetic_regions(n_regions=args.n_regions)
    print(f"  {len(region_df)} synthetic regions")
    print(region_df.to_string(index=False))

    # ── 2. Build transition matrix ────────────────────────────────────────────
    _sep("Building transition matrix")
    embedding_key = "X_umap" if "X_umap" in adata.obsm else "X_tsne"
    umap_coords   = adata.obsm[embedding_key].astype(float)
    print(f"  embedding key  : {embedding_key}")
    print(f"  coords shape   : {umap_coords.shape}")

    T = build_umap_knn_graph(umap_coords, n_neighbors=args.n_neighbors)
    inspect_transition_matrix(T)

    # ── 3. Cluster / region balancing ─────────────────────────────────────────
    _sep("Cluster / region balancing")
    cluster_col   = adata.obs["leiden"].astype(str).values
    selected_str  = sorted(adata.obs["leiden"].astype(str).unique().tolist(), key=str)
    n_sel         = len(selected_str)
    n_reg         = len(region_df)
    print(f"  selected clusters  : {n_sel}  {selected_str}")
    print(f"  image regions      : {n_reg}")

    if n_sel > n_reg:
        print(f"  → merging {n_sel} clusters → {n_reg}")
        merge_map      = merge_clusters_to_target(umap_coords, cluster_col, selected_str, n_target=n_reg)
        effective_props = region_df.copy()
        region_merge_map = None
    elif n_sel < n_reg:
        print(f"  → merging {n_reg} regions → {n_sel}")
        effective_props, region_merge_map = merge_regions_to_target(region_df, n_target=n_sel)
        merge_map = {c: c for c in selected_str}
    else:
        print(f"  → equal (1-to-1)")
        merge_map       = {c: c for c in selected_str}
        effective_props = region_df.copy()
        region_merge_map = None

    merged_col           = np.array([merge_map.get(c, c) for c in cluster_col])
    merged_labels_unique = sorted(set(merge_map.values()), key=str)
    region_labels_list   = effective_props["label"].tolist()
    n_regions_eff        = len(region_labels_list)
    print(f"  effective clusters : {len(merged_labels_unique)}  {merged_labels_unique}")
    print(f"  effective regions  : {n_regions_eff}  {region_labels_list}")

    # ── 4. Hungarian assignment ───────────────────────────────────────────────
    _sep("Hungarian assignment")
    region_centroids_eff = np.column_stack([
        effective_props["centroid_x"].values,
        effective_props["centroid_y"].values,
    ])
    cluster_centroids_umap = _cluster_centroids(umap_coords, merged_col, merged_labels_unique)
    c_norm = _normalize_coords(cluster_centroids_umap)
    r_norm = _normalize_coords(region_centroids_eff)

    cluster_to_region = assign_clusters_to_regions(
        cluster_centroids_umap, region_centroids_eff,
        merged_labels_unique, region_labels_list,
    )
    print(f"  cluster → region assignment:")
    for cl, rl in cluster_to_region.items():
        print(f"    cluster {cl} → region {rl}")

    # ── 5. Build anchors ──────────────────────────────────────────────────────
    _sep("Building anchors")
    sel_mask          = np.isin(cluster_col, selected_str)
    N                 = len(cluster_col)
    anchor_mask_cells = np.zeros(N, dtype=bool)
    anchor_region_ids = np.full(N, -1, dtype=int)
    region_idx_to_label = {i: lbl for i, lbl in enumerate(region_labels_list)}

    for mc in merged_labels_unique:
        region_id = cluster_to_region.get(str(mc), -1)
        if region_id < 0:
            print(f"  *** cluster {mc} has no assigned region — skipping ***")
            continue
        try:
            region_idx = region_labels_list.index(int(region_id))
        except ValueError:
            print(f"  *** region_id {region_id} not found in region_labels_list — skipping ***")
            continue

        cells_in_cluster = np.where((merged_col == mc) & sel_mask)[0]
        if len(cells_in_cluster) == 0:
            print(f"  *** cluster {mc}: no cells found — skipping ***")
            continue

        centroid   = umap_coords[cells_in_cluster].mean(axis=0)
        dists      = np.linalg.norm(umap_coords[cells_in_cluster] - centroid, axis=1)
        n_anchor   = max(1, int(len(cells_in_cluster) * args.anchor_frac))
        closest    = cells_in_cluster[np.argsort(dists)[:n_anchor]]
        anchor_mask_cells[closest] = True
        anchor_region_ids[closest] = region_idx
        print(f"  cluster {mc}: {len(cells_in_cluster)} cells, {n_anchor} anchors → region_idx={region_idx} (label={region_id})")

    inspect_anchors(anchor_mask_cells, anchor_region_ids, n_regions_eff)

    # ── 6. Label propagation (instrumented) ───────────────────────────────────
    _sep("Label propagation (instrumented)")
    print(f"  alpha={args.alpha}  n_iter={args.n_iter}  tol={args.tol}")

    # breakpoint()   ← uncomment to pause here in pdb

    assignments, confidence, F = label_propagation_debug(
        T, anchor_mask_cells, anchor_region_ids,
        n_regions=n_regions_eff,
        n_iter=args.n_iter,
        alpha=args.alpha,
        tol=args.tol,
    )

    # ── 7. Fallback for unresolved selected cells ─────────────────────────────
    _sep("Fallback for unresolved cells")
    region_assignment_labels = np.array([
        region_idx_to_label.get(int(r), -1) for r in assignments
    ])
    mc_to_region_label = {
        mc: int(cluster_to_region.get(str(mc), -1))
        for mc in merged_labels_unique
    }
    unresolved_mask = sel_mask & (region_assignment_labels == -1)
    print(f"  cells needing fallback: {unresolved_mask.sum()}")
    for i in np.where(unresolved_mask)[0]:
        region_assignment_labels[i] = mc_to_region_label.get(merged_col[i], -1)

    still_neg = sel_mask & (region_assignment_labels == -1)
    print(f"  still unassigned after fallback: {still_neg.sum()}")
    if still_neg.sum():
        bad_clusters = set(merged_col[np.where(still_neg)[0]])
        print(f"  *** clusters with no fallback assignment: {bad_clusters} ***")

    # ── 8. Summary ────────────────────────────────────────────────────────────
    _sep("Final summary")
    n_placed    = (region_assignment_labels >= 0).sum()
    n_total     = N
    n_selected  = sel_mask.sum()
    n_unselected = (~sel_mask).sum()
    print(f"  total cells             : {n_total}")
    print(f"  selected cells          : {n_selected}")
    print(f"  unselected cells        : {n_unselected}  (will always have region=-1)")
    print(f"  placed cells (label≥0)  : {n_placed}")
    print(f"  unplaced cells (label=-1): {(region_assignment_labels == -1).sum()}")
    print()

    if n_placed == 0:
        print("  *** ALL cells unplaced — diffusion or anchor setup is broken ***")
    elif n_placed < n_selected * 0.5:
        print("  *** WARNING: less than 50% of selected cells placed ***")
    else:
        print("  ✓ Propagation looks healthy")

    _sep()

    # Return everything for interactive inspection in pdb
    return dict(
        adata=adata,
        region_df=region_df,
        effective_props=effective_props,
        T=T,
        umap_coords=umap_coords,
        cluster_col=cluster_col,
        merged_col=merged_col,
        merged_labels_unique=merged_labels_unique,
        anchor_mask_cells=anchor_mask_cells,
        anchor_region_ids=anchor_region_ids,
        F=F,
        assignments=assignments,
        confidence=confidence,
        region_assignment_labels=region_assignment_labels,
        cluster_to_region=cluster_to_region,
        region_idx_to_label=region_idx_to_label,
        sel_mask=sel_mask,
    )


# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--loom",          default=None,  help="Path to .loom file (omit for synthetic data)")
    p.add_argument("--embedding",     default="umap", choices=["umap", "tsne"])
    p.add_argument("--n-cells",       type=int,   default=400,  help="Synthetic: number of cells")
    p.add_argument("--n-clusters",    type=int,   default=5,    help="Synthetic: number of clusters")
    p.add_argument("--n-regions",     type=int,   default=5,    help="Number of image regions")
    p.add_argument("--n-neighbors",   type=int,   default=15,   help="kNN graph neighbours")
    p.add_argument("--anchor-frac",   type=float, default=0.20, help="Fraction of cells per cluster used as anchors")
    p.add_argument("--alpha",         type=float, default=0.85, help="Diffusion weight")
    p.add_argument("--n-iter",        type=int,   default=30,   help="Max diffusion iterations")
    p.add_argument("--tol",           type=float, default=1e-4, help="Convergence tolerance")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    state = run_debug(args)
    # Drop into interactive session so you can inspect `state` after the run
    # python -c "import debug_diffusion; ..." or just use pdb
