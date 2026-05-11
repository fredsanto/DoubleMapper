"""Histological image segmentation into N spatial regions."""

from __future__ import annotations

import io
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.cluster import KMeans, MiniBatchKMeans
from skimage import color, filters, morphology, measure, segmentation, graph as skgraph


def crop_to_tissue(image: np.ndarray, pad: int = 10) -> tuple[np.ndarray, tuple]:
    """
    Crop image to the bounding box of the tissue (non-white) area.

    Returns:
        cropped : float32 RGB array (H', W', 3)
        bbox    : (r0, r1, c0, c1) of the crop in the original image
    """
    mask = _tissue_mask(image)
    rows = np.where(mask.any(axis=1))[0]
    cols = np.where(mask.any(axis=0))[0]
    if len(rows) == 0 or len(cols) == 0:
        return image, (0, image.shape[0], 0, image.shape[1])
    r0 = max(0, rows[0]  - pad)
    r1 = min(image.shape[0], rows[-1] + pad)
    c0 = max(0, cols[0]  - pad)
    c1 = min(image.shape[1], cols[-1] + pad)
    return image[r0:r1, c0:c1], (r0, r1, c0, c1)


def load_image(source) -> np.ndarray:
    """Load image from file path, bytes, or PIL Image. Returns float32 RGB (H, W, 3)."""
    if isinstance(source, np.ndarray):
        img = source
    elif isinstance(source, (str, bytes, io.BytesIO)):
        img = np.array(Image.open(source).convert("RGB"))
    else:
        img = np.array(Image.open(source).convert("RGB"))
    return img.astype(np.float32) / 255.0


def _tissue_mask(image: np.ndarray, white_thresh: float = 0.85) -> np.ndarray:
    """
    Binary mask of tissue (non-white-background) pixels.
    Histological slides have white/near-white background; tissue is darker/coloured.
    """
    gray = color.rgb2gray(image)
    # Tissue = pixels darker than white_thresh OR with noticeable colour saturation
    hsv  = color.rgb2hsv(image)
    sat  = hsv[..., 1]  # saturation
    mask = (gray < white_thresh) | (sat > 0.10)
    mask = morphology.remove_small_holes(mask, area_threshold=200)
    mask = morphology.remove_small_objects(mask, min_size=200)
    return mask


def segment_image(
    image: np.ndarray,
    n_target_regions: int,
    compactness: float = 15.0,
    method: str = "slic",
) -> tuple[np.ndarray, pd.DataFrame]:
    """
    Segment image into approximately n_target_regions tissue regions.

    Returns:
        labels  : int32 (H, W), values 1..N_actual (0 = background)
        props_df: DataFrame with columns [label, area, centroid_y, centroid_x]
    """
    tissue_mask = _tissue_mask(image)
    n_tissue = tissue_mask.sum()

    if n_tissue == 0:
        raise ValueError("No tissue detected in image. Try lowering the white threshold.")

    if method == "slic":
        labels = _slic_segment(image, tissue_mask, n_target_regions, compactness)
    elif method == "watershed":
        labels = _watershed_segment(image, tissue_mask, n_target_regions)
    else:
        labels = _kmeans_segment(image, tissue_mask, n_target_regions)

    # Post-process: remove tiny islands < 0.3% of tissue
    min_size = max(50, int(n_tissue * 0.003))
    labels   = _clean_labels(labels, min_size)

    # Compute region properties
    props = measure.regionprops_table(
        labels,
        properties=("label", "area", "centroid"),
    )
    props_df = pd.DataFrame(props)
    props_df.rename(
        columns={"centroid-0": "centroid_y", "centroid-1": "centroid_x"},
        inplace=True,
    )
    return labels, props_df


def _slic_segment(
    image: np.ndarray,
    tissue_mask: np.ndarray,
    n_target: int,
    compactness: float,
) -> np.ndarray:
    """
    SLIC on the whole image (low compactness for colour-driven segmentation),
    then keep only tissue-overlapping superpixels and merge small ones.
    """
    # Over-segment the full image
    n_init = max(n_target * 8, 40)
    slic_labels = segmentation.slic(
        image,
        n_segments=n_init,
        compactness=max(compactness * 0.3, 3.0),
        sigma=1.0,
        start_label=1,
        enforce_connectivity=True,
    )

    # Zero-out background superpixels (those with < 30% tissue overlap)
    props = measure.regionprops_table(
        slic_labels,
        intensity_image=tissue_mask.astype(np.uint8),
        properties=("label", "area", "mean_intensity"),
    )
    df = pd.DataFrame(props)
    background_labels = df.loc[df["mean_intensity"] < 0.30, "label"].values
    tissue_slic = slic_labels.copy()
    for bl in background_labels:
        tissue_slic[tissue_slic == bl] = 0

    # Relabel
    tissue_slic = measure.label(tissue_slic > 0, connectivity=2)

    n_current = len(np.unique(tissue_slic[tissue_slic > 0]))
    if n_current <= n_target:
        # Not enough tissue superpixels — fall back to k-means
        return _kmeans_segment(image, tissue_mask, n_target)

    # RAG-merge down to n_target
    rag = skgraph.rag_mean_color(image, tissue_slic)
    for thresh in np.linspace(0.005, 0.6, 80):
        merged = skgraph.cut_threshold(tissue_slic, rag, thresh)
        n_merged = len(np.unique(merged[tissue_mask]))
        if n_merged <= n_target:
            return merged.astype(np.int32)

    return tissue_slic.astype(np.int32)


def _watershed_segment(
    image: np.ndarray,
    tissue_mask: np.ndarray,
    n_target: int,
) -> np.ndarray:
    """Compact watershed using SLIC markers."""
    gray     = color.rgb2gray(image)
    gradient = filters.sobel(gray)
    markers  = segmentation.slic(
        image, n_segments=n_target, compactness=20.0,
        start_label=1,
    )
    labels = segmentation.watershed(gradient, markers=markers, mask=tissue_mask)
    return labels.astype(np.int32)


def _kmeans_segment(
    image: np.ndarray,
    tissue_mask: np.ndarray,
    n_target: int,
    seed: int = 42,
) -> np.ndarray:
    """
    K-means on (y_norm, x_norm, R, G, B) feature space for tissue pixels.
    Produces spatially compact, colour-coherent regions.
    """
    H, W = image.shape[:2]
    ys, xs = np.where(tissue_mask)
    if len(ys) == 0:
        return np.zeros((H, W), dtype=np.int32)

    # Feature: normalised spatial coords + colour
    feats = np.column_stack([
        ys / H,
        xs / W,
        image[ys, xs, 0],
        image[ys, xs, 1],
        image[ys, xs, 2],
    ])
    n_clusters = min(n_target, len(ys))
    km = MiniBatchKMeans(n_clusters=n_clusters, n_init=5, random_state=seed)
    cluster_ids = km.fit_predict(feats) + 1  # labels 1..K

    labels = np.zeros((H, W), dtype=np.int32)
    labels[ys, xs] = cluster_ids
    return labels


def _clean_labels(labels: np.ndarray, min_size: int) -> np.ndarray:
    """Remove regions smaller than min_size pixels and relabel contiguously."""
    result = np.zeros_like(labels)
    new_id = 1
    for lbl in np.unique(labels):
        if lbl == 0:
            continue
        region = labels == lbl
        if region.sum() >= min_size:
            result[region] = new_id
            new_id += 1
    return result


def get_region_centroids_normalized(props_df: pd.DataFrame, image_shape: tuple) -> np.ndarray:
    """
    Returns (N, 2) array of region centroids normalized to [0,1]^2.
    Column order: [x_norm, y_norm].
    """
    H, W = image_shape[:2]
    x_norm = props_df["centroid_x"].values / W
    y_norm = props_df["centroid_y"].values / H
    return np.column_stack([x_norm, y_norm])
