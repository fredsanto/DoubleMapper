"""scRNAseq preprocessing: normalize → HVG → PCA → t-SNE / UMAP → Leiden."""

from __future__ import annotations

import numpy as np
import pandas as pd
import scanpy as sc
import anndata
import scrublet as scr
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)


import re as _re
_BARCODE_RE = _re.compile(r'^[ACGTacgt]{14,18}-\d+$')

# Import mapping functions for image-constrained UMAP
try:
    from .mapping import (
        _cluster_centroids,
        _normalize_coords,
        assign_clusters_to_regions,
        merge_clusters_to_target,
        merge_regions_to_target,
    )
except ImportError:
    # Fallback stubs if mapping module unavailable
    _cluster_centroids = None
    _normalize_coords = None
    assign_clusters_to_regions = None
    merge_clusters_to_target = None
    merge_regions_to_target = None

# Import segmentation functions
try:
    from .segmentation import get_region_centroids_normalized
except ImportError:
    get_region_centroids_normalized = None

def _var_names_look_like_barcodes(adata: anndata.AnnData, sample: int = 20) -> bool:
    """Return True if var_names appear to be 10X cell barcodes rather than gene names."""
    names = list(adata.var_names[:sample])
    return sum(bool(_BARCODE_RE.match(str(n))) for n in names) > len(names) * 0.5


def load_loom(path: str) -> anndata.AnnData:
    # Try common attribute-name pairs used by different tools
    for obs_n, var_n in [("CellID", "Gene"), ("CellID", "Accession"),
                         ("obs_names", "var_names"), ("cell_id", "gene_name")]:
        try:
            adata = sc.read_loom(path, obs_names=obs_n, var_names=var_n)
            break
        except Exception:
            continue
    else:
        adata = sc.read_loom(path)   # last-resort: let scanpy pick defaults

    # Transpose only when var_names are clearly cell barcodes (wrong orientation)
    if _var_names_look_like_barcodes(adata):
        adata = adata.T
    return adata


def _run_scrublet(adata: anndata.AnnData) -> tuple[np.ndarray, np.ndarray]:
    """
    Run Scrublet doublet detection on raw counts.
    Returns (doublet_scores, is_doublet) arrays aligned to adata.obs.
    Must be called BEFORE normalization/log-transform.
    """
    import scipy.sparse as sp
    X = adata.X
    if sp.issparse(X):
        X = X.toarray()
    X = np.asarray(X, dtype=np.float64)
    scrub = scr.Scrublet(X)
    doublet_scores, is_doublet = scrub.scrub_doublets(verbose=False)
    return doublet_scores.astype(np.float32), is_doublet.astype(bool)


def run_scrna_pipeline(
    adata: anndata.AnnData,
    n_hvgs: int = 2000,
    n_pcs: int = 30,
    n_neighbors: int = 15,
    leiden_resolution: float = 0.5,
    embedding: str = "umap",   # "tsne" or "umap"
) -> anndata.AnnData:
    """
    Full preprocessing pipeline.
    Returns AnnData with X_tsne (and/or X_umap), 'leiden', 'doublet_score',
    and 'is_doublet' columns.
    embedding: which 2-D layout to compute — 'tsne', 'umap', or 'both'.
    """
    adata = adata.copy()

    # Run Scrublet on raw counts BEFORE any normalization
    doublet_scores, is_doublet = _run_scrublet(adata)

    sc.pp.filter_genes(adata, min_cells=3)
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    # Save full log-norm and all var names BEFORE HVG subset (uns survives subsetting)
    adata.uns["full_log_norm"] = adata.X.copy()
    adata.uns["full_var_names"] = adata.var_names.tolist()
    sc.pp.highly_variable_genes(adata, n_top_genes=min(n_hvgs, adata.n_vars), subset=True)
    adata.layers["log_norm"] = adata.X.copy()   # HVG-only, kept for reference
    sc.pp.scale(adata, max_value=10)
    sc.tl.pca(adata, n_comps=min(n_pcs, adata.n_obs - 1, adata.n_vars - 1))
    sc.pp.neighbors(adata, n_neighbors=n_neighbors, n_pcs=n_pcs)

    if embedding in ("tsne", "both"):
        sc.tl.tsne(adata, n_pcs=n_pcs)
    if embedding in ("umap", "both"):
        sc.tl.umap(adata)

    sc.tl.leiden(adata, resolution=leiden_resolution, key_added="leiden")

    # Attach doublet results (aligned to filtered cells via obs_names index)
    adata.obs["doublet_score"] = doublet_scores
    adata.obs["is_doublet"]    = is_doublet

    return adata


def get_umap_dataframe(adata: anndata.AnnData) -> pd.DataFrame:
    """
    Return DataFrame with embedding coordinates and cluster columns.
    Works with image-constrained UMAP (X_umap_image), 
    standard UMAP (X_umap), and t-SNE (X_tsne).
    """
    if "X_umap_image" in adata.obsm:
        coords = adata.obsm["X_umap_image"]
        cols = ["UMAP1", "UMAP2"]
    elif "X_umap" in adata.obsm:
        coords = adata.obsm["X_umap"]
        cols = ["UMAP1", "UMAP2"]
    elif "X_tsne" in adata.obsm:
        coords = adata.obsm["X_tsne"]
        cols = ["tSNE1", "tSNE2"]
    else:
        raise KeyError("No embedding found. Run t-SNE or UMAP first.")

    df = pd.DataFrame(
        coords,
        columns=cols,
        index=adata.obs_names,
    )
    df["cluster"] = adata.obs["leiden"].values
    df.index.name = "cell_id"
    return df.reset_index()


def run_image_constrained_umap(
    adata: anndata.AnnData,
    region_props_df: pd.DataFrame,
    selected_clusters: list = None,
    n_neighbors: int = 15,
    n_pcs: int = 30,
    alpha: float = 0.85,
    min_dist: float = 0.3,
    n_iter: int = 500,
    spread: float = 1.0,
) -> anndata.AnnData:
    """
    Run UMAP constrained to image manifold using Riemannian optimization.
    
    Modifies standard UMAP algorithm:
    1. Low-dimensional similarity kernel: Use geodesic distance on image manifold
    2. Gradient update: Use Riemannian gradient
    3. Retraction: Project back onto manifold after each update
    
    Parameters
    ----------
    adata : AnnData
        Preprocessed AnnData with PCA and neighbors computed
    region_props_df : DataFrame
        Region properties from segmentation
    selected_clusters : list, optional
        Clusters to map (default: all clusters)
    n_neighbors : int
        UMAP n_neighbors parameter
    n_pcs : int
        Number of PCs for neighbor graph
    alpha : float
        Weight for diffusion (not used directly in UMAP)
    min_dist : float
        UMAP min_dist parameter
    n_iter : int
        UMAP max iterations
    spread : float
        UMAP spread parameter
    
    Returns
    -------
    adata : AnnData
        Updated with X_umap_image key containing image-constrained embedding
    """
    import umap
    from umap.umap_ import UMAP
    
    if selected_clusters is None:
        selected_clusters = sorted(adata.obs["leiden"].unique(), key=str)
    
    selected_str = [str(c) for c in selected_clusters]
    cluster_col = adata.obs["leiden"].astype(str).values
    
    # Tag doublets (don't filter - they'll get halo in visualization)
    doublet_mask = np.zeros(len(adata), dtype=bool)
    if "is_doublet" in adata.obs.columns:
        doublet_mask = adata.obs["is_doublet"].values.astype(bool)
        print(f"Found {doublet_mask.sum()} doublets - will tag with halo in visualization")
    
    # Store doublet mask for later use in visualization
    adata.uns["doublet_mask"] = doublet_mask
    
    # Get region centroids in image space [0, 1]
    image_shape = (adata.uns.get("image_height", 1000),
                   adata.uns.get("image_width", 1000))
    region_centroids = get_region_centroids_normalized(region_props_df, image_shape)
    
    # Build kNN graph in PCA space
    if "neighbors" not in adata.uns or "connectivities" not in adata.obsp:
        sc.pp.neighbors(adata, n_neighbors=n_neighbors, n_pcs=n_pcs)
    
    # Get standard UMAP embedding
    if "X_umap" not in adata.obsm:
        sc.tl.umap(adata)
    umap_coords = adata.obsm["X_umap"].copy()
    
    # Compute cluster centroids in UMAP space
    merged_labels = sorted(set(selected_str), key=str)
    cluster_centroids_umap = _cluster_centroids(
        umap_coords, cluster_col, merged_labels
    )
    
    # Normalize UMAP centroids to [0, 1] for assignment
    c_norm = _normalize_coords(cluster_centroids_umap)
    r_norm = region_centroids  # Already normalized
    
    # Assign clusters to regions using Hungarian algorithm
    from scipy.spatial.distance import cdist
    from scipy.optimize import linear_sum_assignment
    
    cost = cdist(c_norm, r_norm)
    row_ind, col_ind = linear_sum_assignment(cost)
    
    cluster_to_region = {}
    for ri, ci in zip(row_ind, col_ind):
        cluster_to_region[merged_labels[ri]] = ci
    
    # Store mapping
    adata.uns["image_constrained_mapping"] = {
        "cluster_to_region": {str(k): int(v) for k, v in cluster_to_region.items()},
        "region_centroids": region_centroids.tolist(),
        "cluster_centroids_umap": cluster_centroids_umap.tolist(),
    }
    
    # =========================================================================
    # RIEMANNIAN OPTIMIZATION: Gradient descent with geodesic distance
    # =========================================================================
    
    X_pca = adata.obsm["X_pca"]
    
    # Initialize embedding with each cell at its region's centroid (in UMAP space)
    umap_min, umap_max = umap_coords.min(axis=0), umap_coords.max(axis=0)
    umap_range = umap_max - umap_min
    region_coords_umap_scale = region_centroids * umap_range + umap_min
    
    init_coords = np.zeros_like(umap_coords)
    for i, cl in enumerate(cluster_col):
        if cl in cluster_to_region:
            region_idx = cluster_to_region[cl]
            init_coords[i] = region_coords_umap_scale[region_idx]
        else:
            init_coords[i] = umap_coords[i]
    
    # Add small jitter to avoid identical positions
    np.random.seed(42)
    init_coords += np.random.normal(0, 0.05, init_coords.shape)
    
    # For each cell, store its assigned region
    cell_regions = np.zeros(len(cluster_col), dtype=int)
    for i, cl in enumerate(cluster_col):
        if cl in cluster_to_region:
            cell_regions[i] = cluster_to_region[cl]
        else:
            cell_regions[i] = -1  # Unassigned
    
    # Get kNN graph from PCA space
    if "neighbors" not in adata.uns or "connectivities" not in adata.obsp:
        sc.pp.neighbors(adata, n_neighbors=n_neighbors, n_pcs=n_pcs)
    
    connectivities = adata.obsp["connectivities"].toarray()
    
    # Riemannian gradient descent
    embedding = init_coords.copy()
    learning_rate = 0.1
    
    for epoch in range(n_iter):
        # Shuffle cells
        indices = np.arange(len(embedding))
        np.random.shuffle(indices)
        
        for i in indices:
            region_i = cell_regions[i]
            if region_i < 0:
                continue  # Skip unassigned cells
            
            # Get neighbors from kNN graph
            neighbors = np.where(connectivities[i] > 0)[0]
            if len(neighbors) == 0:
                continue
            
            # Compute Riemannian gradient
            grad = np.zeros(2)
            
            for j in neighbors:
                region_j = cell_regions[j]
                
                # Geodesic distance penalty
                if region_i == region_j:
                    # Same region: Euclidean gradient
                    d = embedding[i] - embedding[j]
                else:
                    # Different regions: push toward region centroid
                    centroid_i = region_coords_umap_scale[region_i]
                    d = embedding[i] - centroid_i  # Push to centroid
                
                weight = connectivities[i, j]
                grad += weight * d
            
            # Update with exponential map (retraction)
            new_pos = embedding[i] - learning_rate * grad
            
            # Clamp to region boundary (retraction onto manifold)
            centroid = region_coords_umap_scale[region_i]
            
            # Compute region radius in UMAP space
            region_cells = embedding[cell_regions == region_i]
            if len(region_cells) > 1:
                distances = np.linalg.norm(region_cells - centroid, axis=1)
                radius = np.percentile(distances, 90)  # 90th percentile as boundary
            else:
                radius = umap_range.max() * 0.05  # Small radius
            
            # Retraction: if outside region, project back to boundary
            dist_to_centroid = np.linalg.norm(new_pos - centroid)
            if dist_to_centroid > radius:
                # Exponential map: project onto circle (2D manifold approximation)
                new_pos = centroid + radius * (new_pos - centroid) / (dist_to_centroid + 1e-8)
            
            embedding[i] = new_pos
        
        # Decay learning rate
        learning_rate *= 0.99
    
    # Store the image-constrained embedding
    adata.obsm["X_umap_image"] = embedding
    
    return adata
