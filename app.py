"""
scRNAseq → Histology Spatial Mapper
====================================
Streamlit app for mapping scRNAseq clusters onto a histological image
via diffusion on the UMAP manifold.

Usage:
    streamlit run app.py
"""

from __future__ import annotations

import io
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.colors as mcolors
import streamlit as st
from PIL import Image
from skimage import color as skcolor, segmentation as skseg

warnings.filterwarnings("ignore")

# ── Page config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="scRNAseq → Histology Mapper",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Session-state init ─────────────────────────────────────────────────────
_DEFAULTS = {
    "adata_proc": None,
    "umap_df": None,
    "selected_clusters": None,   # None = not yet confirmed
    "image_array": None,
    "region_labels": None,
    "region_props": None,
    "mapping_df": None,
}
for k, v in _DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v


# ── Colour palette ──────────────────────────────────────────────────────────
PALETTE = [
    "#1f77b4","#ff7f0e","#2ca02c","#d62728","#9467bd",
    "#8c564b","#e377c2","#7f7f7f","#bcbd22","#17becf",
    "#aec7e8","#ffbb78","#98df8a","#ff9896","#c5b0d5",
]

def _cluster_cmap(clusters):
    return {str(cl): PALETTE[i % len(PALETTE)] for i, cl in enumerate(sorted(clusters, key=str))}

def _region_cmap(region_labels):
    cmap = plt.cm.get_cmap("tab10", max(len(region_labels), 1))
    return {lbl: mcolors.to_hex(cmap(i)) for i, lbl in enumerate(region_labels)}


# ── Cached pipeline ─────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Running embedding + clustering (this may take ~1 min)…")
def _run_pipeline(path, n_hvgs, n_pcs, n_nbrs, res, embedding):
    from pipeline.scrna import load_loom, run_scrna_pipeline, get_umap_dataframe
    adata = load_loom(path)
    adata = run_scrna_pipeline(
        adata,
        n_hvgs=n_hvgs,
        n_pcs=n_pcs,
        n_neighbors=n_nbrs,
        leiden_resolution=res,
        embedding=embedding
    )
    umap_df = get_umap_dataframe(adata)
    return adata, umap_df


@st.cache_resource(show_spinner="Running image-constrained UMAP…")
def _run_image_constrained_umap(adata, region_props, selected_clusters, n_nbrs, n_pcs):
    """Run UMAP initialized with image region coordinates."""
    from pipeline.scrna import run_image_constrained_umap
    adata = run_image_constrained_umap(
        adata, region_props, selected_clusters,
        n_neighbors=n_nbrs, n_pcs=n_pcs
    )
    return adata


@st.cache_data(show_spinner="Segmenting image…")
def _run_segmentation(img_bytes, n_regions, compactness, method):
    from pipeline.segmentation import load_image, crop_to_tissue, segment_image
    image = load_image(io.BytesIO(img_bytes))
    image, bbox = crop_to_tissue(image, pad=10)   # auto-crop to tissue
    labels, props = segment_image(image, n_regions,
                                  compactness=compactness, method=method)
    return image, labels, props


# ── Place cells on histology image (uses pipeline.placement) ───────────────
def _place_cells_in_image(image, label_image, mapping_df, umap_df, color_map,
                          gene_expr=None, gene_name=None,
                          show_doublet_halo=True, point_size=20):
    """
    Render the histology with cells positioned by:
      - doublets on the shared border between their top-2 regions,
      - non-doublet anchors at region centroid,
      - remaining cells by graph diffusion.

    The (x, y) coordinates and placement_kind come from mapping_df.attrs,
    populated by step_mapping (which calls pipeline.placement.place_cells_in_image).
    """
    fig, ax = plt.subplots(figsize=(8, 8), facecolor="white")

    # Show the segmented histology
    label_rgb = skcolor.label2rgb(label_image, image, kind="overlay", bg_label=0, alpha=0.25)
    boundary = skseg.mark_boundaries(label_rgb, label_image, color=(0, 0, 0), mode="thick")
    ax.imshow(boundary)

    xy = mapping_df.attrs.get("image_xy", None)
    kind = mapping_df.attrs.get("placement_kind", None)
    if xy is None or kind is None:
        ax.text(0.5, 0.5, "No placement available — run Step 4.",
                transform=ax.transAxes, ha="center", va="center")
        ax.axis("off")
        return fig

    sel = mapping_df["region_label"].values >= 0

    if gene_expr is not None:
        # colour by gene expression for selected cells; greys for the rest
        sc = ax.scatter(xy[sel, 0], xy[sel, 1], c=gene_expr[sel],
                        cmap="viridis", s=point_size, alpha=0.85,
                        linewidths=0)
        cbar = plt.colorbar(sc, ax=ax, fraction=0.04, pad=0.02)
        cbar.set_label(f"{gene_name} expression", fontsize=9)
    else:
        cluster_col = mapping_df["cluster"].astype(str).values
        for cl in sorted(np.unique(cluster_col[sel]), key=str):
            m = sel & (cluster_col == cl)
            ax.scatter(xy[m, 0], xy[m, 1],
                       c=color_map.get(str(cl), "#999999"),
                       s=point_size, alpha=0.85, linewidths=0, label=str(cl))
        ax.legend(title="Cluster", bbox_to_anchor=(1.02, 1),
                  loc="upper left", fontsize=8, markerscale=1.2, framealpha=0.9)

    # Doublet halos
    if show_doublet_halo:
        doub = (kind == 3) | (kind == 4)
        if doub.any():
            ax.scatter(xy[doub, 0], xy[doub, 1],
                       s=point_size * 4, facecolors="none",
                       edgecolors="red", linewidths=1.2, alpha=0.9,
                       label="doublet")

    ax.set_title("Cells on Histology  (red halo = doublet on border)", fontsize=11)
    ax.axis("off")
    plt.tight_layout()
    return fig


# ── Overlay UMAP on image ───────────────────────────────────────────────────
def _overlay_umap_on_image(image, umap_coords, umap_df, color_col, color_map,
                            title="Cells on Image", highlight=None, point_size=15,
                            labels=None, props=None):
    """
    Overlay UMAP coordinates on the histological image.
    Shows segmented regions if labels are provided.
    """
    fig, ax = plt.subplots(figsize=(8, 8), facecolor="white")
    
    # Show segmented image with boundaries if available, otherwise original
    if labels is not None and props is not None:
        label_rgb = skcolor.label2rgb(labels, image, kind="overlay", bg_label=0)
        boundary  = skseg.mark_boundaries(label_rgb, labels, color=(0,0,0), mode="thick")
        ax.imshow(boundary)
        # Add region labels
        for _, row in props.iterrows():
            ax.text(row["centroid_x"], row["centroid_y"], str(int(row["label"])),
                     color="white", fontsize=10, ha="center", va="center",
                     fontweight="bold",
                     bbox=dict(boxstyle="round,pad=0.2", fc="black", alpha=0.6))
    else:
        ax.imshow((image * 255).astype(np.uint8))
    
    # Normalize UMAP coords to image space
    x_min, x_max = umap_coords[:, 0].min(), umap_coords[:, 0].max()
    y_min, y_max = umap_coords[:, 1].min(), umap_coords[:, 1].max()
    
    # Add padding
    x_pad = (x_max - x_min) * 0.05
    y_pad = (y_max - y_min) * 0.05
    
    # Scale to image coordinates
    img_h, img_w = image.shape[:2]
    x_scaled = (umap_coords[:, 0] - x_min + x_pad) / (x_max - x_min + 2*x_pad) * img_w
    y_scaled = (umap_coords[:, 1] - y_min + y_pad) / (y_max - y_min + 2*y_pad) * img_h
    
    groups = sorted(umap_df[color_col].unique(), key=str)
    for g in groups:
        mask = umap_df[color_col] == g
        col = color_map.get(str(g), "#999999")
        alpha = 0.9 if (highlight is None or str(g) in highlight) else 0.15
        size  = point_size if (highlight is None or str(g) in highlight) else point_size/2
        ax.scatter(x_scaled[mask], y_scaled[mask],
                   c=col, s=size, alpha=alpha, linewidths=0, label=str(g))
    
    ax.set_title(title, fontsize=12)
    ax.legend(title=color_col.replace("_", " ").title(),
              bbox_to_anchor=(1.02, 1), loc="upper left",
              markerscale=1.5, fontsize=8, framealpha=0.9)
    ax.axis("off")
    plt.tight_layout()
    return fig


# ── Segmented image on UMAP plane ─────────────────────────────────────────
def _segmented_on_umap(umap_coords, umap_df, mapping_df, image, labels, props,
                        color_map, title="Segmented Image on UMAP Plane"):
    """
    Show the segmented image regions on the UMAP plane.
    Maps region boundaries from image space to UMAP space and overlays cells.
    """
    from scipy.spatial import ConvexHull
    
    fig, ax = plt.subplots(figsize=(8, 8), facecolor="white")
    
    # Get region assignments for each cell
    cell_to_region = dict(zip(mapping_df["cell_id"], mapping_df["region_label"]))
    umap_df["region"] = umap_df["cell_id"].map(cell_to_region)
    
    # Plot cells colored by cluster
    clusters = sorted(umap_df["cluster"].unique(), key=str)
    for cl in clusters:
        mask = umap_df["cluster"] == cl
        col = color_map.get(str(cl), "#999999")
        ax.scatter(umap_coords[mask, 0], umap_coords[mask, 1],
                   c=col, s=15, alpha=0.7, linewidths=0, label=str(cl))
    
    # Overlay region boundaries in UMAP space
    region_labels_unique = [l for l in props["label"].unique() if l >= 0]
    
    for region_lbl in region_labels_unique:
        # Find cells in this region
        region_mask = umap_df["region"] == region_lbl
        if region_mask.sum() < 3:
            continue
        
        region_coords = umap_coords[region_mask]
        
        # Draw convex hull around cells in this region
        try:
            hull = ConvexHull(region_coords)
            hull_points = region_coords[hull.vertices]
            hull_points = np.append(hull_points, [hull_points[0]], axis=0)  # Close the polygon
            ax.plot(hull_points[:, 0], hull_points[:, 1], 'k-', linewidth=2, alpha=0.8)
            ax.fill(hull_points[:, 0], hull_points[:, 1], 'k', alpha=0.1)
        except:
            # If convex hull fails, just scatter the points
            pass
        
        # Add region label at centroid
        centroid_x = region_coords[:, 0].mean()
        centroid_y = region_coords[:, 1].mean()
        ax.text(centroid_x, centroid_y, str(int(region_lbl)),
                color="black", fontsize=12, ha="center", va="center",
                fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="black", alpha=0.8))
    
    ax.set_xlabel("UMAP1", fontsize=11)
    ax.set_ylabel("UMAP2", fontsize=11)
    ax.set_title(title, fontsize=12)
    ax.legend(title="Cluster", bbox_to_anchor=(1.02, 1), loc="upper left",
              markerscale=1.5, fontsize=8, framealpha=0.9)
    ax.set_facecolor("#f5f5f5")
    ax.grid(True, color="white", linewidth=0.8)
    plt.tight_layout()
    return fig


# ── UMAP figure (matplotlib, always visible) ────────────────────────────────
def _umap_fig(umap_df, color_col, color_map, title, highlight=None, xlabel="tSNE1", ylabel="tSNE2"):
    """Render embedding with matplotlib so it always shows regardless of Streamlit version."""
    # Detect actual embedding columns
    if "UMAP1" in umap_df.columns and "UMAP2" in umap_df.columns:
        x_col, y_col = "UMAP1", "UMAP2"
        if "tSNE" in xlabel:
            xlabel, ylabel = "UMAP1", "UMAP2"
    elif "tSNE1" in umap_df.columns and "tSNE2" in umap_df.columns:
        x_col, y_col = "tSNE1", "tSNE2"
    else:
        raise KeyError("No embedding columns found in dataframe")
    
    fig, ax = plt.subplots(figsize=(7, 5.5), facecolor="white")
    groups = sorted(umap_df[color_col].unique(), key=str)
    for g in groups:
        mask = umap_df[color_col] == g
        col = color_map.get(str(g), "#999999")
        alpha = 0.9 if (highlight is None or str(g) in highlight) else 0.15
        size  = 18  if (highlight is None or str(g) in highlight) else 8
        ax.scatter(umap_df.loc[mask, x_col], umap_df.loc[mask, y_col],
                   c=col, s=size, alpha=alpha, linewidths=0, label=str(g))
    ax.set_xlabel(xlabel, fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_title(title, fontsize=12)
    ax.legend(title=color_col.replace("_", " ").title(),
              bbox_to_anchor=(1.02, 1), loc="upper left",
              markerscale=1.5, fontsize=8, framealpha=0.9)
    ax.set_facecolor("#f5f5f5")
    ax.grid(True, color="white", linewidth=0.8)
    plt.tight_layout()
    return fig


# ── Step 1: Load Image ──────────────────────────────────────────────────────
def step_load_image():
    st.header("Step 1 — Load Histological Image")
    st.caption("The image defines the spatial manifold for constrained UMAP embedding.")

    with st.sidebar:
        st.subheader("Segmentation Parameters")
        n_regions   = st.slider("Number of regions", 2, 20, 10)
        compactness = st.slider("SLIC compactness", 1.0, 50.0, 15.0)
        seg_method  = st.radio("Method", ["slic", "watershed", "kmeans"])

    mode = st.radio("Image source", ["Use default tan1.jpg", "Upload image"], horizontal=True)
    img_bytes = None

    if mode == "Use default tan1.jpg":
        tan_path = "/home/fredsanto/UMAP_CONSTR/tan1.jpg"
        if os.path.exists(tan_path):
            with open(tan_path, "rb") as f:
                img_bytes = f.read()
            st.image(tan_path, caption="tan1.jpg", width=300)
        else:
            st.error("tan1.jpg not found.")
    else:
        up = st.file_uploader("Upload histological image", type=["jpg","jpeg","png","tiff"])
        if up:
            img_bytes = up.getvalue()
            st.image(img_bytes, caption=up.name, width=300)

    if img_bytes and st.button("Segment Image", type="primary"):
        st.session_state.image_array  = None
        st.session_state.region_labels = None
        st.session_state.region_props  = None
        st.session_state.mapping_df    = None
        try:
            image, labels, props = _run_segmentation(
                img_bytes, n_regions, compactness, seg_method
            )
            st.session_state.image_array   = image
            st.session_state.region_labels = labels
            st.session_state.region_props  = props
            n_act = props["label"].nunique()
            st.success(f"Image segmented into {n_act} regions.")
        except Exception as e:
            st.error(f"Segmentation failed: {e}")
            st.exception(e)

    if st.session_state.region_labels is not None:
        image  = st.session_state.image_array
        labels = st.session_state.region_labels
        props  = st.session_state.region_props

        col_a, col_b = st.columns(2)
        with col_a:
            st.subheader("Original")
            st.image((image * 255).astype(np.uint8), use_column_width=True)
        with col_b:
            st.subheader(f"Segmented ({props['label'].nunique()} regions)")
            label_rgb = skcolor.label2rgb(labels, image, kind="overlay", bg_label=0)
            boundary  = skseg.mark_boundaries(label_rgb, labels, color=(0,0,0), mode="thick")
            fig2, ax2 = plt.subplots(figsize=(5, 5))
            ax2.imshow(boundary)
            for _, row in props.iterrows():
                ax2.text(row["centroid_x"], row["centroid_y"], str(int(row["label"])),
                         color="white", fontsize=10, ha="center", va="center",
                         fontweight="bold",
                         bbox=dict(boxstyle="round,pad=0.2", fc="black", alpha=0.6))
            ax2.axis("off")
            st.pyplot(fig2)
            plt.close(fig2)


# ── Step 2: Load scRNAseq ────────────────────────────────────────────────────
def step_load():
    st.header("Step 2 — Load scRNAseq Data")

    # Check if image is loaded
    if st.session_state.region_props is None:
        st.warning("Please load and segment an image first (Step 1).")
        return

    with st.sidebar:
        st.subheader("scRNAseq Parameters")
        n_hvgs = st.slider("HVGs",        500,  5000, 2000, 100)
        n_pcs  = st.slider("PCs",          10,    50,   30,   5)
        n_nbrs = st.slider("Neighbors",     5,    50,   15,   5)
        res    = st.slider("Leiden res",  0.1,   2.0,  0.5, 0.05)
        embedding_type = st.selectbox(
            "Embedding",
            ["Standard UMAP", "Image-constrained UMAP", "t-SNE"],
            index=0,
            help="Standard UMAP + diffusion mapping (recommended): doublets are pinned to the "
                 "shared border between their two most-likely regions; other cells settle by "
                 "graph diffusion."
        )

    loom_dir   = "/home/fredsanto/UMAP_CONSTR"
    loom_files = sorted(f for f in os.listdir(loom_dir) if f.endswith(".loom"))

    col1, col2 = st.columns([2, 1])
    with col1:
        mode = st.radio("Input mode", ["Quick-select", "Upload file", "Enter path"],
                        horizontal=True)
        loom_path = None

        if mode == "Quick-select":
            chosen = st.selectbox("Select loom file", ["— select —"] + loom_files)
            if chosen != "— select —":
                loom_path = os.path.join(loom_dir, chosen)

        elif mode == "Upload file":
            up = st.file_uploader("Upload .loom", type=["loom"])
            if up:
                tmp = f"/tmp/{up.name}"
                with open(tmp, "wb") as f:
                    f.write(up.getbuffer())
                loom_path = tmp

        else:
            loom_path = st.text_input("Full path", value=os.path.join(loom_dir, loom_files[0]))
            if loom_path and not os.path.exists(loom_path):
                st.error("File not found.")
                loom_path = None

    with col2:
        st.markdown("&nbsp;")
        if loom_path:
            st.success(f"Ready: `{os.path.basename(loom_path)}`")

    if loom_path and st.button("Run Embedding + Clustering", type="primary"):
        # Clear downstream state
        for k in ["adata_proc","umap_df","selected_clusters",
                  "mapping_df"]:
            st.session_state[k] = None
        try:
            # For image-constrained UMAP, we need to pass region_props
            if embedding_type == "Image-constrained UMAP":
                from pipeline.scrna import load_loom, run_scrna_pipeline, get_umap_dataframe, run_image_constrained_umap
                adata = load_loom(loom_path)
                adata = run_scrna_pipeline(
                    adata,
                    n_hvgs=n_hvgs,
                    n_pcs=n_pcs,
                    n_neighbors=n_nbrs,
                    leiden_resolution=res,
                    embedding="umap"
                )
                # Run image-constrained UMAP
                adata = run_image_constrained_umap(
                    adata,
                    st.session_state.region_props,
                    None,
                    n_nbrs,
                    n_pcs
                )
                umap_df = get_umap_dataframe(adata)
            else:
                embedding = {"Standard UMAP": "umap", "t-SNE": "tsne"}.get(embedding_type, "umap")
                adata, umap_df = _run_pipeline(loom_path, n_hvgs, n_pcs, n_nbrs, res, embedding)
             
            st.session_state.adata_proc = adata
            st.session_state.umap_df    = umap_df
            st.session_state.embedding_type = embedding_type
            n_cl = umap_df["cluster"].nunique()
            st.success(f"Done — {adata.n_obs:,} cells, {n_cl} clusters")
        except Exception as e:
            st.error(f"Pipeline failed: {e}")
            st.exception(e)


# ── Step 3: Visualize cells on image + select clusters ──────────────────────
def step_cluster():
    st.header("Step 3 — Cells on Image Manifold + Cluster Selection")

    umap_df  = st.session_state.umap_df
    clusters = sorted(umap_df["cluster"].unique(), key=str)
    cmap     = _cluster_cmap(clusters)
    image    = st.session_state.image_array
    props    = st.session_state.region_props
    adata    = st.session_state.adata_proc
    embedding_type = st.session_state.get("embedding_type", "Standard UMAP")

    # Show cells projected on image if we have image-constrained UMAP
    if "X_umap_image" in adata.obsm:
        st.subheader("Cells Projected on Image Manifold (Image-Constrained UMAP)")
        emb_coords = adata.obsm["X_umap_image"]
        
        # Show overlay
        fig_overlay = _overlay_umap_on_image(
            image, emb_coords, umap_df, "cluster", cmap,
            title="Image-Constrained UMAP: Cells on Image",
            labels=st.session_state.region_labels,
            props=props
        )
        st.pyplot(fig_overlay)
        plt.close(fig_overlay)
        
        st.success("✅ Cells are already mapped onto the image manifold via image-constrained UMAP.")
        
        # For image-constrained UMAP, create mapping_df directly
        if st.session_state.mapping_df is None:
            # Build mapping_df from the embedding
            region_labels = np.zeros(len(umap_df), dtype=int) - 1
            cluster_col = umap_df["cluster"].astype(str).values
            
            # Get cluster to region mapping from adata.uns
            if "image_constrained_mapping" in adata.uns:
                cluster_to_region = adata.uns["image_constrained_mapping"]["cluster_to_region"]
                for i, cl in enumerate(cluster_col):
                    if cl in cluster_to_region:
                        region_labels[i] = cluster_to_region[cl]
            
            mapping_df = pd.DataFrame({
                "cell_id": umap_df["cell_id"],
                "cluster": umap_df["cluster"],
                "merged_cluster": umap_df["cluster"],
                "region_label": region_labels,
                "confidence": np.ones(len(umap_df), dtype=float),
            })
            st.session_state.mapping_df = mapping_df
        
        st.info("No additional mapping step needed - proceed to Results.")
        
    else:
        # Standard UMAP or t-SNE - show regular embedding plot
        col_plot, col_info = st.columns([3, 1])
        with col_plot:
            emb_type = embedding_type
            fig = _umap_fig(umap_df, "cluster", cmap,
                            f"{emb_type} —{len(clusters)} Leiden clusters",
                            highlight=[str(c) for c in clusters])
            st.pyplot(fig)
            plt.close(fig)

        with col_info:
            st.markdown("**Cluster sizes**")
            for cl in clusters:
                n = (umap_df["cluster"] == cl).sum()
                col = cmap[str(cl)]
                st.markdown(
                    f'<span style="color:{col}">■</span> Cluster {cl}: {n}',
                    unsafe_allow_html=True,
                )

    # Cluster selection (always show)
    st.divider()
    st.subheader("Select Clusters")
    selected = st.multiselect(
        "Select clusters to map (default: all)",
        options=clusters,
        default=clusters,
        format_func=lambda c: f"Cluster {c}  ({(umap_df['cluster']==c).sum()} cells)",
    )

    if not selected:
        st.warning("Select at least one cluster.")
        return

    st.info(f"{len(selected)} cluster(s) selected.")
    if st.button("Confirm selection", type="primary"):
        st.session_state.selected_clusters = [str(c) for c in selected]


# ── Step 4: Mapping ──────────────────────────────────────────────────────────
def step_mapping():
    st.header("Step 4 — Mapping: Clusters → Regions")

    # Check if required data is available
    if st.session_state.region_props is None:
        st.warning("Please complete Steps 1-3 first.")
        return
    
    adata    = st.session_state.adata_proc
    props    = st.session_state.region_props
    selected = st.session_state.selected_clusters

    n_sel     = len(selected)
    n_regions = props["label"].nunique()

    col1, col2 = st.columns(2)
    with col1:
        st.metric("Selected clusters", n_sel)
        st.metric("Image regions", n_regions)
        if n_sel < n_regions:
            st.info(f"n_clusters ({n_sel}) < n_regions ({n_regions}): "
                    f"the {n_regions-n_sel} closest image region pair(s) will be merged.")
        elif n_sel > n_regions:
            st.info(f"n_clusters ({n_sel}) > n_regions ({n_regions}): "
                    f"the {n_sel-n_regions} most similar cluster pair(s) will be merged.")

    with col2:
        with st.sidebar:
            st.subheader("Mapping Parameters")
            mapping_mode = st.radio(
                "Mapping mode",
                ["Diffusion mapping", "Image-constrained UMAP"],
                help="Diffusion: standard label propagation. Image-constrained UMAP: projects UMAP directly into image space."
            )

            if mapping_mode == "Diffusion mapping":
                use_umap_graph = st.radio("kNN graph", ["t-SNE 2D", "PCA expression"]) == "t-SNE 2D"
                n_nbrs      = st.slider("kNN neighbors", 5, 30, 15)
                anchor_frac = st.slider("Anchor fraction", 0.05, 0.50, 0.20)
                n_iter      = st.slider("Diffusion iterations", 5, 100, 30)
                alpha       = st.slider("Diffusion alpha", 0.5, 0.99, 0.85)

                with st.expander("Advanced: Riemann metric"):
                    use_riemann = st.checkbox("Use Riemann metric", value=False,
                                              help="Use d_kNN (shortest path on graph) instead of Euclidean distance",
                                              key="use_riemann")
                    riemann_a = st.slider("Riemann a parameter", 0.1, 10.0, 1.0, 0.1, key="riemann_a")
                    riemann_b = st.slider("Riemann b parameter", 0.1, 5.0, 1.0, 0.1, key="riemann_b")

                with st.expander("Doublet handling"):
                    place_doublets_boundary = st.checkbox("Place doublets at region boundaries", value=True,
                                                         help="Doublets are placed between regions to maximize correct placement probability",
                                                         key="place_doublets_boundary")
                    boundary_threshold = st.slider("Boundary distance", 0.1, 0.5, 0.3, 0.05, key="boundary_threshold")
            else:
                st.info("UMAP will be initialized with image region coordinates.")
                n_nbrs      = st.slider("kNN neighbors", 5, 30, 15)
                n_pcs       = st.slider("PCs for graph", 10, 50, 30, 5)
                umap_min_dist = st.slider("UMAP min_dist", 0.1, 0.99, 0.3, 0.1)
                umap_spread  = st.slider("UMAP spread", 0.5, 5.0, 1.0, 0.1)
                n_iter_umap  = st.slider("UMAP iterations", 100, 1000, 500, 50)

                with st.expander("Advanced: Riemann metric"):
                    use_riemann_umap = st.checkbox("Use Riemann metric", value=False,
                                                    help="Use graph distances for UMAP initialization",
                                                    key="use_riemann_umap")
                    riemann_a_umap = st.slider("Riemann a (UMAP)", 0.1, 10.0, 1.0, 0.1, key="riemann_a_umap")
                    riemann_b_umap = st.slider("Riemann b (UMAP)", 0.1, 5.0, 1.0, 0.1, key="riemann_b_umap")

    if st.button("Run mapping", type="primary"):
        if mapping_mode == "Diffusion mapping":
            with st.spinner("Running diffusion mapping…"):
                from pipeline.mapping import run_full_mapping
                from pipeline.placement import place_cells_in_image
                try:
                    use_riemann = st.session_state.get("use_riemann", False)
                    riemann_a = st.session_state.get("riemann_a", 1.0)
                    riemann_b = st.session_state.get("riemann_b", 1.0)
                    place_doublets = st.session_state.get("place_doublets_boundary", True)

                    # pick the right 2-D embedding key for the kNN graph
                    embedding_key = "X_umap" if "X_umap" in adata.obsm else "X_tsne"

                    mapping_df = run_full_mapping(
                        adata=adata,
                        selected_clusters=selected,
                        region_props_df=props,
                        use_umap_graph=use_umap_graph,
                        n_neighbors=n_nbrs,
                        anchor_frac=anchor_frac,
                        n_iter=n_iter,
                        alpha=alpha,
                        embedding_key=embedding_key,
                        use_riemann=use_riemann,
                        riemann_a=riemann_a,
                        riemann_b=riemann_b,
                    )

                    # Image-space placement:
                    #   - doublets → shared border between top-2 clusters' regions
                    #     (top-2 from kNN votes in expression space)
                    #   - non-doublet cells → random pixel inside their region,
                    #     diffused along the kNN graph, projected back to the
                    #     region mask every step
                    # Compose merge_map ∘ cluster_to_region so every *original*
                    # Leiden label resolves to a region, even after cluster merging.
                    merge_map = mapping_df.attrs.get("cluster_merge_map", {})
                    base_c2r = mapping_df.attrs["cluster_to_region"]
                    cluster_to_region = {
                        str(c): int(base_c2r.get(str(merge_map.get(str(c), str(c))), -1))
                        for c in set(adata.obs["leiden"].astype(str).values)
                    }
                    sel_mask = np.isin(
                        adata.obs["leiden"].astype(str).values,
                        [str(c) for c in selected],
                    )
                    emb_for_anchors = adata.obsm.get(
                        "X_umap", adata.obsm.get("X_tsne")
                    )
                    xy, kind, dbg = place_cells_in_image(
                        label_image=st.session_state.region_labels,
                        region_props_df=props,
                        cluster_col=adata.obs["leiden"].astype(str).values,
                        sel_mask=sel_mask,
                        doublet_mask=mapping_df.attrs["doublet_mask"],
                        embedding_coords=emb_for_anchors,
                        cluster_to_region=cluster_to_region,
                        transition_matrix=mapping_df.attrs["transition_matrix"],
                        # PCA-space connectivities → doublet top-2 cluster votes
                        expression_graph=adata.obsp.get("connectivities"),
                        anchor_frac=anchor_frac,
                        n_iter=max(40, n_iter),
                        alpha=min(alpha, 0.7),
                    )
                    mapping_df.attrs["image_xy"] = xy
                    mapping_df.attrs["placement_kind"] = kind
                    mapping_df.attrs["doublet_top2"] = dbg["doublet_top2"]

                    st.session_state.mapping_df = mapping_df
                    st.session_state.mapping_mode = "diffusion"
                    mapped = (mapping_df["region_label"] >= 0).sum()
                    n_doub = int(((kind == 3) | (kind == 4)).sum())
                    n_border = int((kind == 3).sum())
                    st.success(
                        f"Mapped {mapped:,} / {len(mapping_df):,} cells across {n_regions} regions. "
                        f"{n_border} doublets pinned to shared borders "
                        f"({n_doub - n_border} on own-region perimeter as fallback)."
                    )
                except Exception as e:
                    st.error(f"Mapping failed: {e}")
                    st.exception(e)
        else:
            with st.spinner("Running image-constrained UMAP…"):
                try:
                    # Get Riemann parameters
                    use_riemann_umap = st.session_state.get("use_riemann_umap", False)
                    riemann_a_umap = st.session_state.get("riemann_a_umap", 1.0)
                    riemann_b_umap = st.session_state.get("riemann_b_umap", 1.0)

                    adata = _run_image_constrained_umap(
                        adata, props, selected, n_nbrs, n_pcs
                    )
                    st.session_state.adata_proc = adata
                    st.session_state.mapping_mode = "image_constrained"

                    # Create a synthetic mapping_df from the image-constrained embedding
                    from pipeline.mapping import (
                        _cluster_centroids, _normalize_coords,
                        assign_clusters_to_regions
                    )
                    from scipy.spatial.distance import cdist
                    from scipy.optimize import linear_sum_assignment

                    embedding = adata.obsm["X_umap_image"]
                    cluster_col = adata.obs["leiden"].astype(str).values
                    merged_labels = sorted(set(selected), key=str)
                    cluster_centroids = _cluster_centroids(embedding, cluster_col, merged_labels)

                    # Get region centroids
                    region_centroids = np.column_stack([
                        props["centroid_x"].values,
                        props["centroid_y"].values,
                    ])

                    # Hungarian assignment
                    c_norm = _normalize_coords(cluster_centroids)
                    r_norm = _normalize_coords(region_centroids)
                    cost = cdist(c_norm, r_norm)
                    row_ind, col_ind = linear_sum_assignment(cost)

                    cluster_to_region = {}
                    for ri, ci in zip(row_ind, col_ind):
                        cluster_to_region[str(merged_labels[ri])] = int(props.iloc[ci]["label"])

                    # Build mapping_df
                    import pandas as pd
                    N = len(cluster_col)
                    region_labels = np.full(N, -1, dtype=int)
                    confidence = np.ones(N, dtype=float)

                    for cl, region_lbl in cluster_to_region.items():
                        mask = cluster_col == cl
                        region_labels[mask] = region_lbl

                    mapping_df = pd.DataFrame({
                        "cell_id": adata.obs_names,
                        "cluster": cluster_col,
                        "merged_cluster": cluster_col,
                        "region_label": region_labels,
                        "confidence": confidence,
                    })

                    st.session_state.mapping_df = mapping_df
                    st.success(f"Image-constrained UMAP complete. Embedded {N:,} cells into {n_regions} image regions.")
                except Exception as e:
                    st.error(f"Image-constrained UMAP failed: {e}")
                    st.exception(e)


# ── Step 5: Results ──────────────────────────────────────────────────────────
def step_viz():
    st.header("Step 5 — Results & Visualization")
    
    umap_df    = st.session_state.umap_df
    mapping_df = st.session_state.mapping_df
    image      = st.session_state.image_array
    labels_img = st.session_state.region_labels
    props      = st.session_state.region_props
    adata      = st.session_state.adata_proc
    mapping_mode = st.session_state.get("mapping_mode", "diffusion")
    
    clusters    = sorted(umap_df["cluster"].unique(), key=str)
    cl_cmap     = _cluster_cmap(clusters)
    region_list = sorted(props["label"].unique())
    
    # Gene expression selector
    st.subheader("Gene Expression Coloring")
    gene_list = list(adata.var_names)
    selected_gene = st.selectbox("Select gene to color cells by expression", 
                                    ["None"] + gene_list)
    
    # Get gene expression if selected
    gene_expr = None
    if selected_gene != "None":
        try:
            gene_expr = adata[:, selected_gene].X
            if hasattr(gene_expr, 'toarray'):
                gene_expr = gene_expr.toarray().flatten()
            else:
                gene_expr = gene_expr.flatten()
            st.success(f"Gene {selected_gene} expression loaded.")
        except Exception as e:
            st.warning(f"Could not load gene expression: {e}")
            gene_expr = None

    merged = umap_df.merge(
        mapping_df[["cell_id", "cluster", "region_label", "confidence"]],
        on="cell_id", how="left",
    )
    merged["region_label"] = merged["region_label"].fillna(-1).astype(int)

    col_umap, col_hist = st.columns(2)

    # ── LEFT: Embedding coloured by cluster or gene expression ──────
    with col_umap:
        # Get embedding
        if "X_umap_image" in adata.obsm:
            emb = adata.obsm["X_umap_image"]
            emb_name = "Image-Constrained UMAP"
        elif "X_umap" in adata.obsm:
            emb = adata.obsm["X_umap"]
            emb_name = "Standard UMAP"
        elif "X_tsne" in adata.obsm:
            emb = adata.obsm["X_tsne"]
            emb_name = "t-SNE"
        else:
            emb = None
        
        if emb is not None:
            if selected_gene != "None" and gene_expr is not None:
                # Color by gene expression
                st.subheader(f"{emb_name} — {selected_gene} expression")
                fig_u, ax_u = plt.subplots(figsize=(7, 5.5), facecolor="white")
                scatter = ax_u.scatter(emb[:, 0], emb[:, 1],
                                    c=gene_expr, cmap="viridis", 
                                    s=15, alpha=0.8, linewidths=0)
                plt.colorbar(scatter, ax=ax_u, label=f"{selected_gene} expression")
                ax_u.set_xlabel("UMAP1", fontsize=11)
                ax_u.set_ylabel("UMAP2", fontsize=11)
                ax_u.set_title(f"{emb_name} — {selected_gene}", fontsize=12)
                ax_u.set_facecolor("#f5f5f5")
                ax_u.grid(True, color="white", linewidth=0.8)
                plt.tight_layout()
                st.pyplot(fig_u)
                plt.close(fig_u)
            else:
                # Color by cluster
                st.subheader(f"{emb_name} — cluster colours")
                fig_u, ax_u = plt.subplots(figsize=(7, 5.5), facecolor="white")
                for cl in clusters:
                    mask = umap_df["cluster"] == cl
                    col = cl_cmap.get(str(cl), "#999999")
                    ax_u.scatter(emb[mask, 0], emb[mask, 1],
                                c=col, s=18, alpha=0.9, linewidths=0, label=str(cl))
                ax_u.set_xlabel("UMAP1", fontsize=11)
                ax_u.set_ylabel("UMAP2", fontsize=11)
                ax_u.set_title(emb_name, fontsize=12)
                ax_u.legend(title="Cluster", bbox_to_anchor=(1.02, 1), loc="upper left",
                           markerscale=1.5, fontsize=8, framealpha=0.9)
                ax_u.set_facecolor("#f5f5f5")
                ax_u.grid(True, color="white", linewidth=0.8)
                plt.tight_layout()
                st.pyplot(fig_u)
                plt.close(fig_u)

    # ── RIGHT: histology + cells inside regions ─────────────────────────────
    with col_hist:
        st.subheader("Cells placed in histological regions")
        fig_h = _place_cells_in_image(
            image, labels_img, mapping_df, umap_df, cl_cmap,
            gene_expr=gene_expr,
            gene_name=selected_gene if selected_gene != "None" else None,
        )
        st.pyplot(fig_h)
        plt.close(fig_h)

    # ── NEW: UMAP coordinates overlaid on original image ─────────────────
    st.subheader("UMAP Coordinates on Original Image")
    
    # Get embedding coordinates
    if "X_umap_image" in adata.obsm:
        emb_coords = adata.obsm["X_umap_image"]
        emb_title = "Image-Constrained UMAP on Image"
    elif "X_umap" in adata.obsm:
        emb_coords = adata.obsm["X_umap"]
        emb_title = "Standard UMAP on Image"
    else:
        emb_coords = None
        st.info("No UMAP embedding found for overlay.")
    
    if emb_coords is not None:
        fig_overlay = _overlay_umap_on_image(
            image, emb_coords, umap_df, "cluster", cl_cmap,
            title=emb_title,
            highlight=[str(c) for c in (st.session_state.selected_clusters or [])],
            labels=labels_img,
            props=props
        )
        st.pyplot(fig_overlay)
        plt.close(fig_overlay)
    
    # ── NEW: Segmented image regions on UMAP plane ────────────────
    st.subheader("Segmented Regions on UMAP Plane")
    
    # Use the appropriate embedding
    if "X_umap_image" in adata.obsm:
        emb_coords = adata.obsm["X_umap_image"]
    elif "X_umap" in adata.obsm:
        emb_coords = adata.obsm["X_umap"]
    else:
        emb_coords = None
    
    if emb_coords is not None and mapping_df is not None:
        fig_seg_umap = _segmented_on_umap(
            emb_coords, umap_df, mapping_df, image, labels_img, props,
            cl_cmap, title="Segmented Image Mapped to UMAP Plane"
        )
        st.pyplot(fig_seg_umap)
        plt.close(fig_seg_umap)
    else:
        st.info("Need both embedding and mapping to show segmented regions on UMAP.")

    # ── Summary table ──────────────────────────────────────────────────────
    st.subheader("Summary")
    summary = (
        mapping_df[mapping_df["region_label"] >= 0]
        .groupby(["region_label", "cluster"])
        .agg(n_cells=("cell_id", "count"), mean_conf=("confidence", "mean"))
        .reset_index()
        .sort_values(["region_label", "n_cells"], ascending=[True, False])
    )
    summary["region_label"] = summary["region_label"].apply(lambda x: f"R{int(x)}")
    st.dataframe(summary, use_column_width=True)

    # ── Downloads ──────────────────────────────────────────────────────────
    c1, c2 = st.columns(2)
    with c1:
        st.download_button("⬇ Download mapping CSV",
                           mapping_df.to_csv(index=False).encode(),
                           "cluster_region_mapping.csv", "text/csv")
    with c2:
        buf = io.BytesIO()
        fig_h2 = _place_cells_in_image(
            image, labels_img, mapping_df, umap_df, cl_cmap,
            gene_expr=gene_expr,
            gene_name=selected_gene if selected_gene != "None" else None,
        )
        fig_h2.savefig(buf, format="png", dpi=150, bbox_inches="tight")
        buf.seek(0)
        plt.close(fig_h2)
        st.download_button("⬇ Download annotated image",
                           buf.getvalue(), "histology_mapped.png", "image/png")


# ── Sidebar progress ─────────────────────────────────────────────────────────
def _sidebar_progress():
    with st.sidebar:
        st.markdown("---")
        st.subheader("Progress")
        steps = [
            ("Load image",       st.session_state.region_props is not None),
            ("Load scRNAseq",    st.session_state.adata_proc is not None),
            ("Select clusters",  st.session_state.selected_clusters is not None),
            ("Run mapping",      st.session_state.mapping_df is not None),
            ("View results",     st.session_state.mapping_df is not None),
        ]
        for label, done in steps:
            icon = "✅" if done else "○"
            st.markdown(f"{icon} {label}")


# ── Main ─────────────────────────────────────────────────────────────────────
def main():
    st.title("scRNAseq → Histology Mapper")
    st.caption("Image-constrained UMAP: projecting gene-expression onto histological image manifolds.")
    _sidebar_progress()

    # Step 1: Load and segment image (defines the spatial manifold)
    step_load_image()

    # Step 2: Load scRNA-seq data (embedding can be constrained to image)
    if st.session_state.region_props is not None:
        st.divider()
        step_load()

    # Step 3: Visualize cells on manifold + select clusters
    if st.session_state.adata_proc is not None:
        st.divider()
        step_cluster()

    # Step 4: Mapping (skip if image-constrained UMAP already mapped cells)
    if st.session_state.selected_clusters is not None:
        adata = st.session_state.adata_proc
        # Skip mapping step if using image-constrained UMAP (already mapped)
        if "X_umap_image" in adata.obsm and st.session_state.mapping_df is not None:
            pass  # Already have mapping from image-constrained UMAP
        else:
            st.divider()
            step_mapping()

    # Step 5: Visualization (only after clusters confirmed)
    if st.session_state.mapping_df is not None and st.session_state.selected_clusters is not None:
        st.divider()
        step_viz()


if __name__ == "__main__":
    main()
