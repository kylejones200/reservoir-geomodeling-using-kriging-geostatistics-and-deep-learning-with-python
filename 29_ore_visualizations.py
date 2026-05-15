import logging

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

"""
Blog 29: Ore Body Geomodeling - Visualization Generator
Generates grade comparison and block model slices
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.neighbors import KDTree
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

np.random.seed(42)
logger.info("Blog 29: Ore Body Geomodeling - Visualizations")


# ============================================================================
# Generate Synthetic Drillhole Data
# ============================================================================
logger.info("\nGenerating synthetic drillhole data...")


n_holes = 100
n_samples_per_hole = 30

synthetic_samples = []
for hole in range(n_holes):
    # Random hole location in 2km x 2km area
    e_base = 400000 + np.random.uniform(0, 2000)
    n_base = 7500000 + np.random.uniform(0, 2000)
    rl_base = 300 + np.random.normal(0, 10)

    for sample in range(n_samples_per_hole):
        depth = sample * 5  # 5m intervals

        # Synthetic grade with spatial correlation
        dist_to_center = np.sqrt((e_base - 401000) ** 2 + (n_base - 7501000) ** 2)
        grade_base = 2.0 * np.exp(-dist_to_center / 500) + 0.3
        grade = grade_base * (1 + 0.3 * np.sin(depth / 20)) + np.random.normal(0, 0.2)
        grade = np.clip(grade, 0.01, 10.0)

        synthetic_samples.append(
            {
                "hole_id": f"DDH{hole:03d}",
                "easting": e_base + np.random.normal(0, 2),
                "northing": n_base + np.random.normal(0, 2),
                "rl": rl_base,
                "depth_mid": depth,
                "z": rl_base - depth,
                "grade": grade,
            }
        )

samples = pd.DataFrame(synthetic_samples)
logger.info(f"✓ Generated {len(samples):,} synthetic samples")

# ============================================================================
# IDW Interpolation Function
# ============================================================================


def idw_interpolate(coords, values, query, k=16, power=2.0):
    tree = KDTree(coords)
    dists, idx = tree.query(query, k=min(k, len(coords)))
    w = 1.0 / np.maximum(dists, 1e-9) ** power
    w /= w.sum(axis=1, keepdims=True)
    return (values[idx] * w).sum(axis=1)



def main():
    # ============================================================================
    # Prepare Data and Train Model
    # ============================================================================
    logger.info("Preparing features and training model...")

    P = samples[["easting", "northing", "z"]].values
    V = samples["grade"].values

    # Normalize coordinates
    scaler = StandardScaler()
    coords_norm = scaler.fit_transform(P)

    # Local density
    tree = KDTree(P)
    dists_nn, _ = tree.query(P, k=9)
    nn_dist = dists_nn[:, -1]

    # Depth
    depth = -samples["z"].values

    # Polynomial features
    poly = PolynomialFeatures(degree=2, include_bias=False)
    coords_poly = poly.fit_transform(samples[["easting", "northing"]])

    X_features = np.column_stack([coords_norm, nn_dist, depth, coords_poly[:, 3:]])

    # Compute residuals (simplified: use approximate IDW)
    idw_at_samples = idw_interpolate(P, V, P, k=16)
    residuals = V - idw_at_samples

    # Train model
    model = GradientBoostingRegressor(
        n_estimators=100, max_depth=4, learning_rate=0.05, random_state=42
    )
    model.fit(X_features, residuals)
    logger.info("✓ Model trained")

    # ============================================================================
    # Generate Block Model Grid
    # ============================================================================
    logger.info("Generating block model grid...")

    nx, ny, nz = 40, 40, 10
    gx = np.linspace(P[:, 0].min(), P[:, 0].max(), nx)
    gy = np.linspace(P[:, 1].min(), P[:, 1].max(), ny)
    gz = np.linspace(P[:, 2].min(), P[:, 2].max(), nz)

    G = np.stack(np.meshgrid(gx, gy, gz, indexing="ij"), axis=-1).reshape(-1, 3)

    # IDW baseline
    logger.info("Computing IDW baseline...")
    idw_grid = idw_interpolate(P, V, G, k=16)

    # ML fusion
    logger.info("Computing ML fusion...")
    G_norm = scaler.transform(G)
    dists_grid, _ = tree.query(G, k=9)
    nn_grid = dists_grid[:, -1]
    depth_grid = -G[:, 2]
    poly_grid = poly.transform(G[:, :2])
    X_grid = np.column_stack([G_norm, nn_grid, depth_grid, poly_grid[:, 3:]])

    ml_resid = model.predict(X_grid)
    fusion_grid = idw_grid + ml_resid

    logger.info(f"✓ Predicted {len(G):,} block grades")

    # ============================================================================
    # Visualization 1: Horizontal Slice Comparison
    # ============================================================================
    logger.info("\nGenerating grade comparison slice...")

    # Select mid-depth slice
    z_mid = np.median(gz)
    z_idx = np.abs(G[:, 2] - z_mid) < (gz[1] - gz[0]) / 2

    slice_x = G[z_idx, 0]
    slice_y = G[z_idx, 1]
    slice_idw = idw_grid[z_idx]
    slice_fusion = fusion_grid[z_idx]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # IDW grades
    sc1 = axes[0].scatter(
        slice_x,
        slice_y,
        c=slice_idw,
        s=30,
        cmap="YlOrRd",
        vmin=0,
        vmax=3,
        edgecolors="black",
        linewidth=0.3,
    )
    axes[0].set_title("IDW Grade (Baseline)", fontsize=12, pad=15)
    axes[0].set_xlabel("Easting (m)", fontsize=11)
    axes[0].set_ylabel("Northing (m)", fontsize=11)
    axes[0].set_aspect("equal")
    cbar1 = plt.colorbar(sc1, ax=axes[0], label="Grade (g/t Au)")
    cbar1.ax.tick_params(labelsize=9)

    # ML Fusion grades
    sc2 = axes[1].scatter(
        slice_x,
        slice_y,
        c=slice_fusion,
        s=30,
        cmap="YlOrRd",
        vmin=0,
        vmax=3,
        edgecolors="black",
        linewidth=0.3,
    )
    axes[1].set_title("ML Fusion Grade", fontsize=12, pad=15)
    axes[1].set_xlabel("Easting (m)", fontsize=11)
    axes[1].set_ylabel("Northing (m)", fontsize=11)
    axes[1].set_aspect("equal")
    cbar2 = plt.colorbar(sc2, ax=axes[1], label="Grade (g/t Au)")
    cbar2.ax.tick_params(labelsize=9)

    # Remove spines
    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.suptitle(f"Horizontal Slice at Z ≈ {z_mid:.0f}m", fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig("29_ore_grade_comparison.png", dpi=300, bbox_inches="tight")
    plt.close()
    logger.info("✓ Grade comparison saved")

    # ============================================================================
    # Visualization 2: Grade Distribution Histogram
    # ============================================================================
    logger.info("Generating grade distribution comparison...")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    # Left: Histograms overlaid
    ax1 = axes[0]
    ax1.hist(
        idw_grid,
        bins=40,
        alpha=0.6,
        color="black",
        edgecolor="black",
        linewidth=0.5,
        label="IDW Baseline",
    )
    ax1.hist(
        fusion_grid,
        bins=40,
        alpha=0.6,
        color="black",
        edgecolor="black",
        linewidth=0.5,
        label="ML Fusion",
    )

    ax1.set_xlabel("Grade (g/t Au)", fontsize=11)
    ax1.set_ylabel("Block Count", fontsize=11)
    ax1.set_title("Grade Distribution Comparison", fontsize=12, pad=15)
    ax1.legend(loc="upper right", frameon=False, fontsize=10)

    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.spines["left"].set_position(("outward", 5))
    ax1.spines["bottom"].set_position(("outward", 5))
    # Right: Summary statistics
    ax2 = axes[1]

    stats_data = {
        "IDW": [idw_grid.mean(), idw_grid.std(), idw_grid.min(), idw_grid.max()],
        "ML Fusion": [
            fusion_grid.mean(),
            fusion_grid.std(),
            fusion_grid.min(),
            fusion_grid.max(),
        ],
    }
    stats_labels = ["Mean", "Std Dev", "Min", "Max"]

    x = np.arange(len(stats_labels))
    width = 0.35

    bars1 = ax2.bar(
        x - width / 2,
        stats_data["IDW"],
        width,
        label="IDW",
        color="black",
        edgecolor="black",
        linewidth=1,
        alpha=0.85,
    )
    bars2 = ax2.bar(
        x + width / 2,
        stats_data["ML Fusion"],
        width,
        label="ML Fusion",
        color="black",
        edgecolor="black",
        linewidth=1,
        alpha=0.85,
    )

    ax2.set_ylabel("Grade (g/t Au)", fontsize=11)
    ax2.set_title("Grade Statistics Comparison", fontsize=12, pad=15)
    ax2.set_xticks(x)
    ax2.set_xticklabels(stats_labels, fontsize=10)
    ax2.legend(loc="upper left", frameon=False, fontsize=10)

    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.spines["left"].set_position(("outward", 5))
    ax2.spines["bottom"].set_position(("outward", 5))
    plt.tight_layout()
    plt.savefig("29_ore_grade_distribution.png", dpi=300, bbox_inches="tight")
    plt.close()
    logger.info("✓ Grade distribution saved")

    # ============================================================================
    # Summary Statistics
    # ============================================================================
    logger.info("=== All visualizations generated successfully! ===")
    logger.info("\nFiles created:")
    logger.info("  - 29_ore_grade_comparison.png")
    logger.info("  - 29_ore_grade_distribution.png")

    logger.info("\nBlock Model Statistics:")
    logger.info(f"  Total blocks: {len(G):,}")
    logger.info(f"  Grid dimensions: {nx} × {ny} × {nz}")

    logger.info("\nIDW Baseline:")
    logger.info(f"  Mean grade: {idw_grid.mean():.3f} g/t")
    logger.info(f"  Std dev: {idw_grid.std():.3f} g/t")
    logger.info(f"  Min grade: {idw_grid.min():.3f} g/t")
    logger.info(f"  Max grade: {idw_grid.max():.3f} g/t")

    logger.info("\nML Fusion:")
    logger.info(f"  Mean grade: {fusion_grid.mean():.3f} g/t")
    logger.info(f"  Std dev: {fusion_grid.std():.3f} g/t")
    logger.info(f"  Min grade: {fusion_grid.min():.3f} g/t")
    logger.info(f"  Max grade: {fusion_grid.max():.3f} g/t")

    logger.info("\nKey Insight:")
    logger.info(
        f"  ML fusion preserves {(fusion_grid.std() / idw_grid.std() - 1) * 100:.1f}% more variance"
    )
    logger.info("  This better captures high-grade zones that IDW over-smooths")


if __name__ == "__main__":
    main()
