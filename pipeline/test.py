#!/usr/bin/env python3
"""scRNA-seq preprocessing: normalize → HVG → PCA → t-SNE / UMAP → Leiden.

Usage:
    python scrna_pipeline.py input.loom
    python scrna_pipeline.py input.loom --embedding both --out-prefix sample1
"""

from __future__ import annotations

import argparse
import warnings
import re as _re
from pathlib import Path

import anndata
import numpy as np
import pandas as pd
import scanpy as sc

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

_BARCODE_RE = _re.compile(r"^[ACGTacgt]{14,18}-\d+$")


def _var_names_look_like_barcodes(adata: anndata.AnnData, sample: int = 20) -> bool:
    """Return True if var_names appear to be 10X cell barcodes rather than gene names."""
    names = list(adata.var_names[:sample])
    if not names:
        return False
    return sum(bool(_BARCODE_RE.match(str(n))) for n in names) > len(names) * 0.5


def load_loom(path: str) -> anndata.AnnData:
    """Load a loom file, trying common attribute name conventions."""
    for obs_n, var_n in [
        ("CellID", "Gene"),
        ("CellID", "Accession"),
        ("obs_names", "var_names"),
        ("cell_id", "gene_name"),
    ]:
        try:
            adata = sc.read_loom(path, obs_names=obs_n, var_names=var_n)
            break
        except Exception:
            continue
    else:
        adata = sc.read_loom(path)  # last resort

    # Transpose only when var_names look like cell barcodes
    if _var_names_look_like_barcodes(adata):
        adata = adata.T

    return adata


def run_scrna_pipeline(
    adata: anndata.AnnData,
    n_hvgs: int = 2000,
    n_pcs: int = 30,
    n_neighbors: int = 15,
    leiden_resolution: float = 0.5,
    embedding: str = "tsne",  # "tsne", "umap", or "both"
) -> anndata.AnnData:
    """Full preprocessing pipeline."""
    adata = adata.copy()

    sc.pp.filter_cells(adata, min_genes=100)
    sc.pp.filter_genes(adata, min_cells=3)
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)

    # Save full log-normalized matrix and gene names before HVG selection
    adata.uns["full_var_names"] = adata.var_names.tolist()
    adata.layers["full_log_norm"] = adata.X.copy()

    sc.pp.highly_variable_genes(adata, n_top_genes=min(n_hvgs, adata.n_vars), subset=True)
    adata.layers["log_norm"] = adata.X.copy()

    sc.pp.scale(adata, max_value=10)

    max_pcs = min(n_pcs, adata.n_obs - 1, adata.n_vars - 1)
    if max_pcs < 2:
        raise ValueError(
            f"Not enough cells/genes after filtering to run PCA. "
            f"n_obs={adata.n_obs}, n_vars={adata.n_vars}"
        )

    sc.tl.pca(adata, n_comps=max_pcs)
    sc.pp.neighbors(adata, n_neighbors=n_neighbors, n_pcs=max_pcs)

    if embedding in ("tsne", "both"):
        sc.tl.tsne(adata, n_pcs=max_pcs)

    if embedding in ("umap", "both"):
        sc.tl.umap(adata)

    sc.tl.leiden(adata, resolution=leiden_resolution, key_added="leiden")
    return adata


def get_embedding_dataframe(adata: anndata.AnnData, embedding: str = "tsne") -> pd.DataFrame:
    """Return DataFrame with embedding coordinates and cluster labels."""
    if embedding == "tsne":
        key = "X_tsne"
        columns = ["tSNE1", "tSNE2"]
    elif embedding == "umap":
        key = "X_umap"
        columns = ["UMAP1", "UMAP2"]
    else:
        raise ValueError("embedding must be 'tsne' or 'umap'")

    if key not in adata.obsm:
        raise KeyError(f"{key} not found in adata.obsm")

    df = pd.DataFrame(adata.obsm[key], columns=columns, index=adata.obs_names)
    df["cluster"] = adata.obs["leiden"].astype(str).values
    df.index.name = "cell_id"
    return df.reset_index()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a basic scRNA-seq preprocessing pipeline on a loom file."
    )
    parser.add_argument("input_file", help="Input loom file")
    parser.add_argument(
        "--embedding",
        choices=["tsne", "umap", "both"],
        default="tsne",
        help="Which embedding(s) to compute",
    )
    parser.add_argument("--n-hvgs", type=int, default=2000, help="Number of HVGs")
    parser.add_argument("--n-pcs", type=int, default=30, help="Number of PCs")
    parser.add_argument("--n-neighbors", type=int, default=15, help="Number of neighbors")
    parser.add_argument(
        "--leiden-resolution",
        type=float,
        default=0.5,
        help="Leiden clustering resolution",
    )
    parser.add_argument(
        "--out-prefix",
        default=None,
        help="Prefix for output files (default: input filename without extension)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    input_path = Path(args.input_file)
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    out_prefix = args.out_prefix or input_path.stem

    print(f"[INFO] Loading: {input_path}")
    adata = load_loom(str(input_path))
    print(f"[INFO] Loaded AnnData with {adata.n_obs} cells and {adata.n_vars} genes")

    adata = run_scrna_pipeline(
        adata=adata,
        n_hvgs=args.n_hvgs,
        n_pcs=args.n_pcs,
        n_neighbors=args.n_neighbors,
        leiden_resolution=args.leiden_resolution,
        embedding=args.embedding,
    )

    print(f"[INFO] Processed AnnData: {adata.n_obs} cells, {adata.n_vars} HVGs")

    # Save AnnData
    h5ad_path = f"{out_prefix}.h5ad"
    adata.write(h5ad_path)
    print(f"[INFO] Saved processed AnnData to: {h5ad_path}")

    # Save embeddings
    if args.embedding in ("tsne", "both"):
        tsne_df = get_embedding_dataframe(adata, "tsne")
        tsne_csv = f"{out_prefix}_tsne_clusters.csv"
        tsne_df.to_csv(tsne_csv, index=False)
        print(f"[INFO] Saved t-SNE coordinates to: {tsne_csv}")

    if args.embedding in ("umap", "both"):
        umap_df = get_embedding_dataframe(adata, "umap")
        umap_csv = f"{out_prefix}_umap_clusters.csv"
        umap_df.to_csv(umap_csv, index=False)
        print(f"[INFO] Saved UMAP coordinates to: {umap_csv}")

    # Save quick plots
    if args.embedding in ("tsne", "both"):
        sc.pl.tsne(adata, color="leiden", show=False, save=f"_{out_prefix}_leiden_tsne.png")
        print(f"[INFO] Saved t-SNE plot to: figures/tsne_{out_prefix}_leiden_tsne.png")

    if args.embedding in ("umap", "both"):
        sc.pl.umap(adata, color="leiden", show=False, save=f"_{out_prefix}_leiden_umap.png")
        print(f"[INFO] Saved UMAP plot to: figures/umap_{out_prefix}_leiden_umap.png")


if __name__ == "__main__":
    main()
