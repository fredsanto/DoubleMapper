"""
Diffusion-based mapping of scRNAseq clusters to histological image regions.

Algorithm:
1. Build kNN transition matrix on UMAP 2D coordinates.
2. If n_selected_clusters < n_regions: merge closest clusters hierarchically
   until counts match.
3. If n_selected_clusters > n_regions: merge image regions instead (RAG).
4. Normalize UMAP cluster centroids and image region centroids to [0,1]^2.
5. Hungarian assignment preserving 2D spatial structure.
6. Label propagation through kNN graph (diffusion) to assign every cell.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp
import scipy.cluster.hierarchy as sch
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from sklearn.neighbors import kneighbors_graph
import anndata


# ---------------------------------------------------------------------------
# Graph / transition matrix
# ---------------------------------------------------------------------------

def build_umap_knn_graph(
    umap_coords: np.ndarray,
    n_neighbors: int = 15,
    metric: str = "gaussian",
    a: float = 1.0,
    b: float = 1.0,
) -> sp.csr_matrix:
    """
    Build a symmetric, row-stochastic transition matrix.

    Parameters
    ----------
    umap_coords : (N, d) array
        Coordinates (e.g., UMAP 2D or PCA space)
    n_neighbors : int
        Number of neighbors for kNN graph
    metric : str
        "gaussian": w_ij = exp(-d_ij² / σ²)
        "riemann": w_ij = (1 + a * d_ij^(2b))^(-1)
    a, b : float
        Parameters for Riemann metric

    Returns
    -------
    T : sparse matrix
        Row-stochastic transition matrix
    """
    A = kneighbors_graph(
        umap_coords, n_neighbors=n_neighbors, mode="distance", include_self=False
    )

    if metric == "riemann":
        # q_ij = (1 + a * d_ij^(2b))^(-1)
        A.data = (1 + a * (A.data ** (2 * b))) ** (-1)
    else:
        # Gaussian kernel (default UMAP)
        sigma = np.median(A.data) if len(A.data) > 0 else 1.0
        A.data = np.exp(-(A.data ** 2) / (sigma ** 2))

    A = (A + A.T) / 2  # symmetrize
    return _row_normalize(A)


def build_graph_distance_matrix(
    connectivities: sp.csr_matrix,
    n_neighbors: int = 15,
) -> np.ndarray:
    """
    Compute shortest-path distances on the kNN graph (Floyd-Warshall approximation).

    Uses Dijkstra from each node to compute geodesic distances on the manifold.
    This gives the "Riemann" distance: d_kNN(i,j) = shortest path on graph.

    Parameters
    ----------
    connectivities : sparse matrix
        kNN graph adjacency matrix (from PCA space)
    n_neighbors : int
        Number of neighbors (used for max distance clamping)

    Returns
    -------
    dist_matrix : (N, N) array
        Shortest-path distances (inf for disconnected pairs)
    """
    import scipy.sparse.csgraph as csgraph

    N = connectivities.shape[0]

    # Convert to shortest path distances
    # Use Floyd-Warshall on the sparse graph
    # First, ensure the graph is symmetric and has 0 on diagonal
    G = (connectivities + connectivities.T) / 2.0
    G.setdiag(0)

    # Compute shortest path distances
    dist_matrix = csgraph.shortest_path(G, method='D', directed=False)

    return dist_matrix


def build_riemann_transition_matrix(
    graph_distances: np.ndarray,
    a: float = 1.0,
    b: float = 1.0,
    n_neighbors: int = 15,
) -> sp.csr_matrix:
    """
    Build transition matrix using Riemann metric on graph distances.

    q_ij = (1 + a * d_kNN(i,j)^(2b))^(-1)

    where d_kNN(i,j) is the shortest path distance on the kNN graph.

    Parameters
    ----------
    graph_distances : (N, N) array
        Shortest-path distances from build_graph_distance_matrix
    a, b : float
        Riemann parameters
    n_neighbors : int
        Used to clamp large distances

    Returns
    -------
    T : sparse matrix
        Row-stochastic transition matrix
    """
    N = graph_distances.shape[0]

    # Clamp distances to avoid numerical issues
    # Use the median distance * 10 as max
    max_dist = np.nanmedian(graph_distances[graph_distances < np.inf]) * 10
    dist_clamped = np.clip(graph_distances, 0, max_dist)

    # Compute Riemann weights: w_ij = (1 + a * d^(2b))^(-1)
    weights = (1 + a * (dist_clamped ** (2 * b))) ** (-1)

    # Zero out self-connections
    np.fill_diagonal(weights, 0)

    # Convert to sparse and row-normalize
    W_sparse = sp.csr_matrix(weights)
    return _row_normalize(W_sparse)


def build_expr_knn_graph(connectivities: sp.csr_matrix) -> sp.csr_matrix:
    """Use the pre-built scanpy connectivities matrix (PCA-space neighbors)."""
    A = connectivities.copy()
    A = (A + A.T) / 2
    return _row_normalize(A)


def _row_normalize(A: sp.csr_matrix) -> sp.csr_matrix:
    row_sums = np.array(A.sum(axis=1)).flatten()
    row_sums[row_sums == 0] = 1.0
    D_inv = sp.diags(1.0 / row_sums)
    return (D_inv @ A).tocsr()


# ---------------------------------------------------------------------------
# Cluster merging (when n_clusters != n_regions)
# ---------------------------------------------------------------------------

def _cluster_centroids(
    umap_coords: np.ndarray,
    cluster_col: np.ndarray,
    cluster_labels: list,
) -> np.ndarray:
    """Return (K, 2) array of cluster centroids in UMAP 2D."""
    centroids = np.array([
        umap_coords[cluster_col == cl].mean(axis=0)
        for cl in cluster_labels
    ])
    return centroids


def merge_regions_to_target(
    region_props_df: pd.DataFrame,
    n_target: int,
) -> tuple[pd.DataFrame, dict]:
    """
    When n_clusters < n_regions: merge the spatially closest pair of image
    regions iteratively until n_effective_regions == n_target.

    Returns:
        merged_props_df: updated props DataFrame (with merged super-regions)
        region_merge_map: dict {original_label -> merged_label}
                          merged_label is the representative of each group
    """
    df = region_props_df.copy()
    merge_map = {int(lbl): int(lbl) for lbl in df["label"]}

    while len(df) > n_target:
        # Find closest pair of region centroids
        coords = df[["centroid_x", "centroid_y"]].values
        labels = df["label"].values
        dists = cdist(coords, coords)
        np.fill_diagonal(dists, np.inf)
        flat_idx = dists.argmin()
        i, j = flat_idx // len(df), flat_idx % len(df)
        lbl_i, lbl_j = int(labels[i]), int(labels[j])

        # Merge j into i (keep label i as representative)
        rep = min(lbl_i, lbl_j)
        other = max(lbl_i, lbl_j)
        # Update merge_map
        for orig, cur in merge_map.items():
            if cur == other:
                merge_map[orig] = rep

        # Compute new centroid (area-weighted)
        row_i = df[df["label"] == lbl_i].iloc[0]
        row_j = df[df["label"] == lbl_j].iloc[0]
        total_area = row_i["area"] + row_j["area"]
        new_cx = (row_i["centroid_x"] * row_i["area"] + row_j["centroid_x"] * row_j["area"]) / total_area
        new_cy = (row_i["centroid_y"] * row_i["area"] + row_j["centroid_y"] * row_j["area"]) / total_area

        # Update the dataframe
        df = df[df["label"] != other].copy()
        df.loc[df["label"] == rep, "centroid_x"] = new_cx
        df.loc[df["label"] == rep, "centroid_y"] = new_cy
        df.loc[df["label"] == rep, "area"] = total_area
        df = df.reset_index(drop=True)

    return df, merge_map


def merge_clusters_to_target(
    umap_coords: np.ndarray,
    cluster_col: np.ndarray,
    cluster_labels: list,
    n_target: int,
) -> dict:
    """
    Hierarchically merge closest clusters until len == n_target.
    Returns mapping: original_label -> merged_group_label (str).
    Uses Ward linkage on UMAP centroids.
    """
    n = len(cluster_labels)
    if n <= n_target:
        return {cl: cl for cl in cluster_labels}

    centroids = _cluster_centroids(umap_coords, cluster_col, cluster_labels)

    if n_target == 1:
        # Merge everything
        rep = str(cluster_labels[0])
        return {cl: rep for cl in cluster_labels}

    Z = sch.linkage(centroids, method="ward")
    group_ids = sch.fcluster(Z, t=n_target, criterion="maxclust")

    # Map original label -> group representative (lowest-numbered in group)
    label_to_group: dict = {}
    for cl, gid in zip(cluster_labels, group_ids):
        label_to_group.setdefault(gid, []).append(cl)

    merge_map = {}
    for gid, members in label_to_group.items():
        rep = str(min(members, key=str))  # lexicographic minimum as representative
        for m in members:
            merge_map[str(m)] = rep

    return merge_map


# ---------------------------------------------------------------------------
# Hungarian assignment: clusters → regions
# ---------------------------------------------------------------------------

def _normalize_coords(coords: np.ndarray) -> np.ndarray:
    """Min-max normalize each axis to [0, 1]."""
    mn = coords.min(axis=0)
    mx = coords.max(axis=0)
    rng = mx - mn
    rng[rng == 0] = 1.0
    return (coords - mn) / rng


def assign_clusters_to_regions(
    cluster_centroids_umap: np.ndarray,   # (K, 2) UMAP coords
    region_centroids_image: np.ndarray,   # (N, 2) image coords normalized to [0,1]
    merged_cluster_labels: list,           # K merged cluster labels
    region_labels: list,                   # N region labels (ints)
) -> dict:
    """
    Hungarian assignment of clusters to regions preserving 2D topology.

    Returns dict: merged_cluster_label -> region_label
    """
    K = len(merged_cluster_labels)
    N = len(region_labels)

    c_norm = _normalize_coords(cluster_centroids_umap)
    r_norm = _normalize_coords(region_centroids_image)

    # Cost matrix: Euclidean distance between normalized coords
    cost = cdist(c_norm, r_norm)  # (K, N)

    row_ind, col_ind = linear_sum_assignment(cost)

    assignment = {}
    for ri, ci in zip(row_ind, col_ind):
        assignment[str(merged_cluster_labels[ri])] = int(region_labels[ci])

    return assignment


# ---------------------------------------------------------------------------
# Label propagation (diffusion on manifold)
# ---------------------------------------------------------------------------

def label_propagation(
    transition_matrix: sp.csr_matrix,
    anchor_mask: np.ndarray,         # bool (N_cells,): anchor cells
    anchor_region_ids: np.ndarray,   # int (N_cells,): region id, -1 if not anchor
    n_regions: int,
    n_iter: int = 30,
    alpha: float = 0.85,
    tol: float = 1e-4,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Semi-supervised label propagation.

    alpha: diffusion weight (fraction spread through graph per step).
    Returns:
        region_assignments: int (N_cells,) — hard region label per cell (-1 = unselected)
        confidence        : float (N_cells,) — max soft probability per cell
    """
    N = transition_matrix.shape[0]

    # Build one-hot Y for anchored cells
    Y = np.zeros((N, n_regions), dtype=np.float32)
    valid = anchor_mask & (anchor_region_ids >= 0)
    for i in np.where(valid)[0]:
        rid = anchor_region_ids[i]
        if 0 <= rid < n_regions:
            Y[i, rid] = 1.0

    F = Y.copy()

    for _ in range(n_iter):
        F_new = alpha * transition_matrix.dot(F) + (1 - alpha) * Y
        F_new[anchor_mask] = Y[anchor_mask]  # clamp anchors
        delta = np.abs(F_new - F).max()
        F = F_new
        if delta < tol:
            break

    confidence = F.max(axis=1)
    assignments = F.argmax(axis=1).astype(int)
    # Cells with no label signal stay -1
    unresolved = (~anchor_mask) & (F.sum(axis=1) < 1e-6)
    assignments[unresolved] = -1

    return assignments, confidence


def label_propagation_steps(
    transition_matrix: sp.csr_matrix,
    anchor_mask: np.ndarray,
    anchor_region_ids: np.ndarray,
    n_regions: int,
    n_iter: int = 30,
    alpha: float = 0.85,
    tol: float = 1e-4,
) -> tuple[np.ndarray, np.ndarray, list]:
    """
    Same as label_propagation but also records which cell indices become
    newly assigned at each diffusion step.

    Returns:
        assignments   : int (N,)
        confidence    : float (N,)
        new_per_step  : list[list[int]] — new_per_step[k] holds the cell
                        indices that received signal for the first time at
                        step k (step 0 = initial anchor seeding).
    """
    N = transition_matrix.shape[0]

    Y = np.zeros((N, n_regions), dtype=np.float32)
    valid = anchor_mask & (anchor_region_ids >= 0)
    for i in np.where(valid)[0]:
        rid = anchor_region_ids[i]
        if 0 <= rid < n_regions:
            Y[i, rid] = 1.0

    F = Y.copy()
    assigned_so_far = np.zeros(N, dtype=bool)
    new_per_step = []

    def _harvest(F_mat):
        """Return indices of cells that just crossed the signal threshold."""
        has_signal = F_mat.sum(axis=1) >= 1e-6
        new_mask = has_signal & ~assigned_so_far
        assigned_so_far[:] |= has_signal
        return np.where(new_mask)[0].tolist()

    new_per_step.append(_harvest(F))   # step 0: anchors

    for _ in range(n_iter):
        F_new = alpha * transition_matrix.dot(F) + (1 - alpha) * Y
        F_new[anchor_mask] = Y[anchor_mask]
        delta = float(np.abs(F_new - F).max())
        F = F_new
        new_per_step.append(_harvest(F))
        if delta < tol:
            break

    confidence = F.max(axis=1)
    assignments = F.argmax(axis=1).astype(int)
    unresolved = (~anchor_mask) & (F.sum(axis=1) < 1e-6)
    assignments[unresolved] = -1

    return assignments, confidence, new_per_step


# ---------------------------------------------------------------------------
# Full orchestration
# ---------------------------------------------------------------------------

def run_full_mapping(
    adata: anndata.AnnData,
    selected_clusters: list,
    region_props_df: pd.DataFrame,
    use_umap_graph: bool = True,
    n_neighbors: int = 15,
    anchor_frac: float = 0.20,
    n_iter: int = 30,
    alpha: float = 0.85,
    embedding_key: str = "X_tsne",   # "X_tsne" or "X_umap"
    use_riemann: bool = False,
    riemann_a: float = 1.0,
    riemann_b: float = 1.0,
    doublet_key: str = "is_doublet",
) -> pd.DataFrame:
    """
    Complete cluster → region mapping pipeline with Riemann metric support.

    Returns DataFrame: [cell_id, cluster, merged_cluster, region_label, confidence]
    embedding_key: which 2-D obsm key to use as spatial layout for the mapper.
    use_riemann: if True, use graph distances (d_kNN) instead of Euclidean.
    """
    key = embedding_key if embedding_key in adata.obsm else "X_tsne"
    umap_coords = adata.obsm[key].astype(float)
    cluster_col = adata.obs["leiden"].astype(str).values
    N = len(cluster_col)

    # --- 1. Transition matrix ---
    if use_riemann and "connectivities" in adata.obsp:
        # Use Riemann metric with graph distances
        graph_dist = build_graph_distance_matrix(adata.obsp["connectivities"], n_neighbors)
        T = build_riemann_transition_matrix(graph_dist, a=riemann_a, b=riemann_b, n_neighbors=n_neighbors)
    elif use_umap_graph:
        T = build_umap_knn_graph(umap_coords, n_neighbors=n_neighbors,
                                   metric="riemann" if use_riemann else "gaussian",
                                   a=riemann_a, b=riemann_b)
    else:
        T = build_expr_knn_graph(adata.obsp["connectivities"])

    # --- 2. Region info ---
    region_labels_list = region_props_df["label"].tolist()
    n_regions = len(region_labels_list)
    # image centroids already have centroid_x, centroid_y columns
    region_centroids = np.column_stack([
        region_props_df["centroid_x"].values,
        region_props_df["centroid_y"].values,
    ])

    selected_str = [str(c) for c in selected_clusters]
    n_sel = len(selected_str)

    # --- 3. Balance n_clusters ↔ n_regions ---
    # sel_mask uses ORIGINAL cluster labels (before any merging)
    sel_mask = np.isin(cluster_col, selected_str)

    if n_sel > n_regions:
        # More clusters than regions: merge closest clusters (hierarchically)
        merge_map = merge_clusters_to_target(
            umap_coords, cluster_col, selected_str, n_target=n_regions
        )
        effective_props = region_props_df.copy()
        region_merge_map = None
    elif n_sel < n_regions:
        # Fewer clusters than regions: merge closest IMAGE REGIONS until equal.
        # "2 very close clusters in the same region" → achieved by merging regions
        # so that spatially adjacent regions collapse together.
        effective_props, region_merge_map = merge_regions_to_target(
            region_props_df, n_target=n_sel
        )
        merge_map = {c: c for c in selected_str}  # identity on clusters
    else:
        # Equal counts: 1-to-1 assignment
        merge_map = {c: c for c in selected_str}
        effective_props = region_props_df.copy()
        region_merge_map = None

    # Effective region list after possible region merging
    region_labels_list = effective_props["label"].tolist()
    n_regions_eff = len(region_labels_list)
    region_centroids = np.column_stack([
        effective_props["centroid_x"].values,
        effective_props["centroid_y"].values,
    ])

    # Compute merged cluster labels for selected cells only
    merged_labels_unique = sorted(set(merge_map.values()), key=str)

    # --- 4. Compute merged cluster centroids in UMAP 2D ---
    merged_col = np.array([merge_map.get(c, c) for c in cluster_col])

    cluster_centroids_umap = _cluster_centroids(
        umap_coords, merged_col, merged_labels_unique
    )

    # --- 5. Hungarian assignment ---
    cluster_to_region = assign_clusters_to_regions(
        cluster_centroids_umap,
        region_centroids,
        merged_labels_unique,
        region_labels_list,
    )

    # --- 6. Build anchor arrays (with doublet boundary placement) ---
    anchor_mask_cells = np.zeros(N, dtype=bool)
    anchor_region_ids = np.full(N, -1, dtype=int)

    # Get doublet mask if available
    doublet_mask = np.zeros(N, dtype=bool)
    if doublet_key in adata.obs:
        doublet_mask = adata.obs[doublet_key].values.astype(bool)

    for mc in merged_labels_unique:
        region_id = cluster_to_region.get(str(mc), -1)
        if region_id < 0:
            continue
        # find index in effective region_labels_list
        try:
            region_idx = region_labels_list.index(int(region_id))
        except ValueError:
            continue

        # cells in this merged cluster
        cells_in_cluster = np.where((merged_col == mc) & sel_mask)[0]
        if len(cells_in_cluster) == 0:
            continue

        # Separate doublets and non-doublets
        is_doublet = doublet_mask[cells_in_cluster]
        non_doublet_cells = cells_in_cluster[~is_doublet]
        doublet_cells = cells_in_cluster[is_doublet]

        # Anchor non-doublet cells: fraction closest to their centroid
        if len(non_doublet_cells) > 0:
            centroid = umap_coords[non_doublet_cells].mean(axis=0)
            dists = np.linalg.norm(umap_coords[non_doublet_cells] - centroid, axis=1)
            n_anchor = max(1, int(len(non_doublet_cells) * anchor_frac))
            closest = non_doublet_cells[np.argsort(dists)[:n_anchor]]

            anchor_mask_cells[closest] = True
            anchor_region_ids[closest] = region_idx

        # Place doublets at region boundaries (for optimal placement ambiguity)
        if len(doublet_cells) > 0:
            # Mark them as anchors but with a special boundary region index
            # We'll use negative indices to indicate boundary placement
            anchor_mask_cells[doublet_cells] = True
            # Use region_idx + n_regions_eff to indicate boundary of this region
            anchor_region_ids[doublet_cells] = region_idx + n_regions_eff

    # Store doublet info for label propagation adjustment
    doublet_boundary_mask = (anchor_mask_cells) & (anchor_region_ids >= n_regions_eff)
    result_df.attrs["doublet_boundary_mask"] = doublet_boundary_mask
    result_df.attrs["n_regions_eff"] = n_regions_eff

    # --- 7. Label propagation ---
    region_assignments_idx, confidence = label_propagation(
        T, anchor_mask_cells, anchor_region_ids, n_regions=n_regions_eff,
        n_iter=n_iter, alpha=alpha,
    )

    # Convert region index → effective region label (possibly merged)
    region_idx_to_label = {i: lbl for i, lbl in enumerate(region_labels_list)}
    region_assignment_labels = np.array([
        region_idx_to_label.get(int(r), -1) for r in region_assignments_idx
    ])

    # Fallback for unresolved cells (no diffusion signal reached them):
    # assign the region of their merged cluster directly.
    mc_to_region_label = {
        mc: int(cluster_to_region.get(str(mc), -1))
        for mc in merged_labels_unique
    }
    unresolved_mask = sel_mask & (region_assignment_labels == -1)
    for i in np.where(unresolved_mask)[0]:
        region_assignment_labels[i] = mc_to_region_label.get(merged_col[i], -1)

    # --- 8. Build result DataFrame ---
    result_df = pd.DataFrame({
        "cell_id": adata.obs_names,
        "cluster": cluster_col,
        "merged_cluster": merged_col,
        "region_label": region_assignment_labels,
        "confidence": confidence,
    })

    # Mark unselected cells
    result_df.loc[~sel_mask, "region_label"] = -1
    result_df.loc[~sel_mask, "confidence"] = 0.0

    # Store merge info for reporting
    result_df.attrs["region_merge_map"] = region_merge_map or {}
    result_df.attrs["cluster_merge_map"] = merge_map
    result_df.attrs["cluster_to_region"] = cluster_to_region

    return result_df


# ---------------------------------------------------------------------------
# Multi-configuration support (D4 topology-preserving transforms)
# ---------------------------------------------------------------------------

N_CONFIGS = 8

_TRANSFORM_NAMES = [
    "Original",
    "Rotate 90°",
    "Rotate 180°",
    "Rotate 270°",
    "Flip horizontal",
    "Flip vertical",
    "Reflect diagonal",
    "Reflect anti-diagonal",
]


def _apply_transform(c_norm: np.ndarray, idx: int) -> np.ndarray:
    """
    Apply one of 8 isometric transforms (D4 group) to normalized cluster centroids
    in [0,1]^2.  All 8 preserve pairwise distances after re-normalization, so the
    resulting Hungarian assignment is topology-preserving.
    """
    x, y = c_norm[:, 0].copy(), c_norm[:, 1].copy()
    pairs = [
        (x,     y    ),   # 0: identity
        (1 - y, x    ),   # 1: rotate 90° CCW
        (1 - x, 1 - y),   # 2: rotate 180°
        (y,     1 - x),   # 3: rotate 270° CCW
        (1 - x, y    ),   # 4: flip horizontal
        (x,     1 - y),   # 5: flip vertical
        (y,     x    ),   # 6: reflect main diagonal
        (1 - y, 1 - x),   # 7: reflect anti-diagonal
    ]
    tx, ty = pairs[idx % N_CONFIGS]
    return np.column_stack([np.asarray(tx), np.asarray(ty)])


def prepare_mapping_context(
    adata: anndata.AnnData,
    selected_clusters: list,
    region_props_df: pd.DataFrame,
    use_umap_graph: bool = True,
    n_neighbors: int = 15,
    anchor_frac: float = 0.20,
    embedding_key: str = "X_tsne",
) -> dict:
    """
    Pre-compute everything reusable across topology configurations:
    transition matrix, cluster/region merging, normalised centroids.
    Call execute_mapping_config() with the returned context to get a result_df.
    """
    key = embedding_key if embedding_key in adata.obsm else "X_tsne"
    umap_coords = adata.obsm[key].astype(float)
    cluster_col = adata.obs["leiden"].astype(str).values

    if use_umap_graph:
        T = build_umap_knn_graph(umap_coords, n_neighbors=n_neighbors)
    else:
        T = build_expr_knn_graph(adata.obsp["connectivities"])

    region_labels_list = region_props_df["label"].tolist()
    n_regions = len(region_labels_list)
    selected_str = [str(c) for c in selected_clusters]
    n_sel = len(selected_str)
    sel_mask = np.isin(cluster_col, selected_str)

    if n_sel > n_regions:
        merge_map = merge_clusters_to_target(umap_coords, cluster_col, selected_str, n_target=n_regions)
        effective_props = region_props_df.copy()
        region_merge_map = None
    elif n_sel < n_regions:
        effective_props, region_merge_map = merge_regions_to_target(region_props_df, n_target=n_sel)
        merge_map = {c: c for c in selected_str}
    else:
        merge_map = {c: c for c in selected_str}
        effective_props = region_props_df.copy()
        region_merge_map = None

    region_labels_list = effective_props["label"].tolist()
    n_regions_eff = len(region_labels_list)
    region_centroids_eff = np.column_stack([
        effective_props["centroid_x"].values,
        effective_props["centroid_y"].values,
    ])

    merged_labels_unique = sorted(set(merge_map.values()), key=str)
    merged_col = np.array([merge_map.get(c, c) for c in cluster_col])
    cluster_centroids_umap = _cluster_centroids(umap_coords, merged_col, merged_labels_unique)

    c_norm = _normalize_coords(cluster_centroids_umap)
    r_norm = _normalize_coords(region_centroids_eff)
    region_idx_to_label = {i: lbl for i, lbl in enumerate(region_labels_list)}

    return {
        "T": T,
        "obs_names": list(adata.obs_names),
        "umap_coords": umap_coords,
        "cluster_col": cluster_col,
        "merged_col": merged_col,
        "sel_mask": sel_mask,
        "merged_labels_unique": merged_labels_unique,
        "region_labels_list": region_labels_list,
        "n_regions_eff": n_regions_eff,
        "c_norm": c_norm,
        "r_norm": r_norm,
        "region_idx_to_label": region_idx_to_label,
        "anchor_frac": anchor_frac,
        "region_merge_map": region_merge_map or {},
        "cluster_merge_map": merge_map,
    }


def execute_mapping_config(
    ctx: dict,
    config_idx: int = 0,
    n_iter: int = 30,
    alpha: float = 0.85,
) -> pd.DataFrame:
    """
    Run Hungarian assignment + label propagation for one of the 8 topology-
    preserving transforms.  config_idx 0 is the original orientation.
    """
    T                    = ctx["T"]
    obs_names            = ctx["obs_names"]
    umap_coords          = ctx["umap_coords"]
    cluster_col          = ctx["cluster_col"]
    merged_col           = ctx["merged_col"]
    sel_mask             = ctx["sel_mask"]
    merged_labels_unique = ctx["merged_labels_unique"]
    region_labels_list   = ctx["region_labels_list"]
    n_regions_eff        = ctx["n_regions_eff"]
    c_norm               = ctx["c_norm"]
    r_norm               = ctx["r_norm"]
    region_idx_to_label  = ctx["region_idx_to_label"]
    anchor_frac          = ctx["anchor_frac"]

    c_transformed = _apply_transform(c_norm, config_idx)
    cost = cdist(c_transformed, r_norm)
    row_ind, col_ind = linear_sum_assignment(cost)
    cluster_to_region = {
        str(merged_labels_unique[ri]): int(region_labels_list[ci])
        for ri, ci in zip(row_ind, col_ind)
    }

    N = len(cluster_col)
    anchor_mask_cells = np.zeros(N, dtype=bool)
    anchor_region_ids = np.full(N, -1, dtype=int)

    for mc in merged_labels_unique:
        region_id = cluster_to_region.get(str(mc), -1)
        if region_id < 0:
            continue
        try:
            region_idx = region_labels_list.index(int(region_id))
        except ValueError:
            continue
        cells_in_cluster = np.where((merged_col == mc) & sel_mask)[0]
        if len(cells_in_cluster) == 0:
            continue
        centroid = umap_coords[cells_in_cluster].mean(axis=0)
        dists = np.linalg.norm(umap_coords[cells_in_cluster] - centroid, axis=1)
        n_anchor = max(1, int(len(cells_in_cluster) * anchor_frac))
        closest = cells_in_cluster[np.argsort(dists)[:n_anchor]]
        anchor_mask_cells[closest] = True
        anchor_region_ids[closest] = region_idx

    region_assignments_idx, confidence = label_propagation(
        T, anchor_mask_cells, anchor_region_ids,
        n_regions=n_regions_eff, n_iter=n_iter, alpha=alpha,
    )

    region_assignment_labels = np.array([
        region_idx_to_label.get(int(r), -1) for r in region_assignments_idx
    ])

    mc_to_region_label = {mc: int(cluster_to_region.get(str(mc), -1)) for mc in merged_labels_unique}
    unresolved_mask = sel_mask & (region_assignment_labels == -1)
    for i in np.where(unresolved_mask)[0]:
        region_assignment_labels[i] = mc_to_region_label.get(merged_col[i], -1)

    result_df = pd.DataFrame({
        "cell_id": obs_names,
        "cluster": cluster_col,
        "merged_cluster": merged_col,
        "region_label": region_assignment_labels,
        "confidence": confidence,
    })
    result_df.loc[~sel_mask, "region_label"] = -1
    result_df.loc[~sel_mask, "confidence"] = 0.0
    result_df.attrs["cluster_to_region"] = cluster_to_region
    result_df.attrs["region_merge_map"]  = ctx["region_merge_map"]
    result_df.attrs["cluster_merge_map"] = ctx["cluster_merge_map"]
    return result_df


# ---------------------------------------------------------------------------
# Image-constrained embedding diffusion
# ---------------------------------------------------------------------------

def diffuse_embedding_to_image(
    embedding_coords: np.ndarray,
    transition_matrix: sp.csr_matrix,
    region_centroids_image: np.ndarray,
    cluster_col: np.ndarray,
    cluster_to_region: dict,
    sel_mask: np.ndarray,
    n_iter: int = 50,
    alpha: float = 0.85,
    anchor_frac: float = 0.20,
    doublet_mask: np.ndarray = None,
    boundary_threshold: float = 0.3,
) -> np.ndarray:
    """
    Diffuse the embedding coordinates to project them into image space.

    This function takes an existing embedding (e.g., from UMAP) and diffuses
    the coordinates so that cells move towards their assigned region centroids
    in the image while preserving the gene expression manifold structure.

    Doublet handling: Cells identified as doublets are placed at region
    boundaries to maximize the chance of being in the correct region.

    Parameters
    ----------
    embedding_coords : (N, 2) array
        Current embedding coordinates (e.g., from UMAP)
    transition_matrix : sparse matrix
        kNN transition matrix from gene expression space
    region_centroids_image : (R, 2) array
        Region centroids in image space
    cluster_col : (N,) array
        Cluster assignment for each cell
    cluster_to_region : dict
        Mapping from cluster label (str) to region label (int)
    sel_mask : (N,) bool array
        Mask of selected cells (clusters to map)
    n_iter : int
        Number of diffusion iterations
    alpha : float
        Diffusion weight (higher = more diffusion along graph)
    anchor_frac : float
        Fraction of cells per cluster to use as anchors
    doublet_mask : (N,) bool array, optional
        Mask of cells identified as doublets. These are placed at region boundaries.
    boundary_threshold : float
        Distance from region centroid (normalized) where doublets are placed.
        Lower values = closer to boundary.

    Returns
    -------
    new_coords : (N, 2) array
        Embedding coordinates projected into image space
    """
    N = len(embedding_coords)
    coords = embedding_coords.copy().astype(np.float64)

    # Build anchor arrays: for each anchor cell, store its target region centroid
    anchor_mask = np.zeros(N, dtype=bool)
    anchor_targets = np.zeros((N, 2), dtype=np.float64)

    # Handle doublets: place them at region boundaries
    doublet_boundary_mask = np.zeros(N, dtype=bool)
    doublet_boundary_targets = np.zeros((N, 2), dtype=np.float64)

    for cl, region_lbl in cluster_to_region.items():
        region_idx = int(region_lbl)
        if region_idx < 0 or region_idx >= len(region_centroids_image):
            continue

        cells_in_cluster = np.where((cluster_col == str(cl)) & sel_mask)[0]
        if len(cells_in_cluster) == 0:
            continue

        region_centroid = region_centroids_image[region_idx]

        # Separate doublets and non-doublets
        if doublet_mask is not None:
            is_doublet = doublet_mask[cells_in_cluster]
            doublet_cells = cells_in_cluster[is_doublet]
            non_doublet_cells = cells_in_cluster[~is_doublet]
        else:
            non_doublet_cells = cells_in_cluster
            doublet_cells = np.array([], dtype=int)

        # Anchor non-doublet cells (fraction closest to cluster centroid)
        if len(non_doublet_cells) > 0:
            centroid = coords[non_doublet_cells].mean(axis=0)
            dists = np.linalg.norm(coords[non_doublet_cells] - centroid, axis=1)
            n_anchor = max(1, int(len(non_doublet_cells) * anchor_frac))
            closest = non_doublet_cells[np.argsort(dists)[:n_anchor]]

            anchor_mask[closest] = True
            anchor_targets[closest] = region_centroid

        # Place doublets at region boundaries (between this region and neighbors)
        if len(doublet_cells) > 0:
            # Boundary position: interpolate between centroid and a point at boundary_threshold
            # For simplicity, place slightly offset from centroid toward edge
            boundary_pos = region_centroid * (1.0 - boundary_threshold) + 0.5 * boundary_threshold
            doublet_boundary_mask[doublet_cells] = True
            doublet_boundary_targets[doublet_cells] = boundary_pos

    # Combine anchors and doublet boundary positions
    all_anchors = anchor_mask | doublet_boundary_mask
    Y = np.zeros((N, 2), dtype=np.float64)
    Y[anchor_mask] = anchor_targets[anchor_mask]
    Y[doublet_boundary_mask] = doublet_boundary_targets[doublet_boundary_mask]

    # Diffusion process: blend graph diffusion with anchor attraction
    F = coords.copy()

    for _ in range(n_iter):
        F_new = alpha * transition_matrix.dot(F) + (1 - alpha) * Y
        F_new[all_anchors] = Y[all_anchors]  # Clamp anchors and doublet boundaries
        delta = np.abs(F_new - F).max()
        F = F_new
        if delta < 1e-5:
            break

    return F


def image_constrained_umap_pipeline(
    adata: anndata.AnnData,
    region_props_df: pd.DataFrame,
    selected_clusters: list,
    embedding_key: str = "X_umap",
    use_umap_graph: bool = True,
    n_neighbors: int = 15,
    n_iter_diffusion: int = 50,
    alpha: float = 0.85,
    anchor_frac: float = 0.20,
    riemann_a: float = 1.0,
    riemann_b: float = 1.0,
    use_riemann: bool = False,
    doublet_key: str = "is_doublet",
) -> tuple[np.ndarray, dict]:
    """
    Complete pipeline for image-constrained UMAP with Riemann metric support.

    This projects cells directly into the segmented image space by:
    1. Computing graph distances (Riemann metric) if requested
    2. Assigning clusters to image regions (Hungarian algorithm)
    3. Diffusing the embedding using Riemann distances to align with image regions
    4. Placing doublets at region boundaries for optimal placement

    Parameters
    ----------
    use_riemann : bool
        If True, use d_kNN (shortest path on graph) instead of Euclidean distance
    riemann_a, riemann_b : float
        Parameters for q_ij = (1 + a * d_kNN^(2b))^(-1)
    doublet_key : str
        Column in adata.obs marking doublets

    Returns
    -------
    constrained_embedding : (N, 2) array
        UMAP embedding projected into image space
    info : dict
        Metadata about the mapping
    """
    # Get the current embedding
    if embedding_key not in adata.obsm:
        raise ValueError(f"Embedding key '{embedding_key}' not found in adata.obsm")
    embedding = adata.obsm[embedding_key].copy()

    # Build transition matrix using Riemann metric on graph distances
    if use_riemann:
        # Compute shortest-path distances on the kNN graph
        if "connectivities" in adata.obsp:
            graph_dist = build_graph_distance_matrix(adata.obsp["connectivities"], n_neighbors)
            T = build_riemann_transition_matrix(graph_dist, a=riemann_a, b=riemann_b, n_neighbors=n_neighbors)
        else:
            # Fall back to Euclidean if no graph available
            T = build_umap_knn_graph(embedding, n_neighbors, metric="riemann", a=riemann_a, b=riemann_b)
    else:
        if use_umap_graph:
            T = build_umap_knn_graph(embedding, n_neighbors=n_neighbors)
        else:
            T = build_expr_knn_graph(adata.obsp["connectivities"])

    # Get region centroids in image space
    region_centroids = np.column_stack([
        region_props_df["centroid_x"].values,
        region_props_df["centroid_y"].values,
    ])

    # Compute cluster centroids in embedding space
    cluster_col = adata.obs["leiden"].astype(str).values
    selected_str = [str(c) for c in selected_clusters]
    merged_labels = sorted(set(selected_str), key=str)
    cluster_centroids_emb = _cluster_centroids(embedding, cluster_col, merged_labels)

    # Normalize for Hungarian assignment
    c_norm = _normalize_coords(cluster_centroids_emb)
    r_norm = _normalize_coords(region_centroids)

    # Hungarian assignment
    cost = cdist(c_norm, r_norm)
    row_ind, col_ind = linear_sum_assignment(cost)
    cluster_to_region = {
        merged_labels[ri]: int(region_props_df.iloc[ci]["label"])
        for ri, ci in zip(row_ind, col_ind)
    }

    # Get doublet mask if available
    doublet_mask = None
    if doublet_key in adata.obs:
        doublet_mask = adata.obs[doublet_key].values.astype(bool)

    # Diffuse embedding to image space (with doublet boundary placement)
    sel_mask = np.isin(cluster_col, selected_str)
    constrained = diffuse_embedding_to_image(
        embedding, T, region_centroids, cluster_col,
        cluster_to_region, sel_mask,
        n_iter=n_iter_diffusion, alpha=alpha, anchor_frac=anchor_frac,
        doublet_mask=doublet_mask,
    )

    info = {
        "cluster_to_region": cluster_to_region,
        "region_centroids": region_centroids,
        "cluster_centroids_embedding": cluster_centroids_emb,
        "used_riemann": use_riemann,
        "doublets_placed": doublet_mask.sum() if doublet_mask is not None else 0,
    }

    return constrained, info
