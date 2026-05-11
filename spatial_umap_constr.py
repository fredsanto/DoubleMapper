import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk
import scanpy as sc
import matplotlib.pyplot as plt
import os


def compute_umap(adata, outdir):
    sc.pp.normalize_total(adata)
    sc.pp.log1p(adata)
    sc.pp.highly_variable_genes(adata, n_top_genes=2000)
    adata = adata[:, adata.var.highly_variable]

    sc.pp.scale(adata)
    sc.tl.pca(adata)
    sc.pp.neighbors(adata)
    sc.tl.umap(adata)
    sc.tl.leiden(adata, key_added="cluster")

    # save UMAP
    fig = sc.pl.umap(adata, color="cluster", return_fig=True, show=False)
    path = os.path.join(outdir, "umap.png")
    fig.savefig(path, dpi=200)
    plt.close(fig)

    return adata, path


def launch_cluster_gui(adata, umap_path):
    root = tk.Tk()
    root.title("Cluster Selection")

    # ===== IMAGE DISPLAY =====
    img = Image.open(umap_path)
    img = img.resize((600, 500))
    tk_img = ImageTk.PhotoImage(img)

    label_img = tk.Label(root, image=tk_img)
    label_img.pack()

    # ===== CLUSTER CHECKBOXES =====
    clusters = sorted(adata.obs["cluster"].astype(str).unique())

    vars_dict = {}
    frame = tk.Frame(root)
    frame.pack()

    tk.Label(frame, text="Select clusters:").pack()

    for cl in clusters:
        var = tk.BooleanVar(value=True)
        chk = tk.Checkbutton(frame, text=f"Cluster {cl}", variable=var)
        chk.pack(anchor="w")
        vars_dict[cl] = var

    selected_clusters = []

    # ===== BUTTON =====
    def validate():
        for cl, var in vars_dict.items():
            if var.get():
                selected_clusters.append(cl)
        root.destroy()

    btn = ttk.Button(root, text="Continue", command=validate)
    btn.pack(pady=10)

    root.mainloop()

    return selected_clusters


# =========================================================
# MAIN PIPELINE
# =========================================================

def run_pipeline(input_file, outdir):

    os.makedirs(outdir, exist_ok=True)

    # LOAD DATA
    if input_file.endswith(".loom"):
        adata = sc.read_loom(input_file)
    elif input_file.endswith(".h5ad"):
        adata = sc.read_h5ad(input_file)
    else:
        raise ValueError("Unsupported file")

    # COMPUTE UMAP
    adata, umap_path = compute_umap(adata, outdir)

    # GUI
    selected = launch_cluster_gui(adata, umap_path)

    print("\nSelected clusters:", selected)

    return selected


# =========================================================
# RUN
# =========================================================

if __name__ == "__main__":
    run_pipeline("your_file.loom", "results")
