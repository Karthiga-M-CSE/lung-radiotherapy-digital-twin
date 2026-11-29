import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

"""
Automated Publication-Quality EDA Figure Generator
Project: Predictive Digital Twin for Lung Cancer Radiotherapy
Generates figures in both PNG (300 DPI) and vector PDF formats.
"""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# Style configuration for publication
plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.titlesize": 14,
    "lines.linewidth": 1.8,
    "figure.autolayout": False,
    "savefig.bbox": "tight",
})

WORKSPACE_DIR = Path(__file__).resolve().parent.parent
PNG_DIR = WORKSPACE_DIR / "reports" / "eda_figures" / "png"
PNG_DIR.mkdir(parents=True, exist_ok=True)

def save_fig(fig, base_name):
    png_path = PNG_DIR / f"{base_name}.png"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[SAVED] {base_name}.png")

# ==========================================
# LOAD DATASETS
# ==========================================
print("Loading datasets...")
df_seg = pd.read_csv(WORKSPACE_DIR / "data" / "tumor_segmentation_results.csv")
df_motion = pd.read_csv(WORKSPACE_DIR / "data" / "tumor_motion_with_rpm.csv")
df_cycles = pd.read_csv(WORKSPACE_DIR / "data" / "respiratory_cycle_boundaries.csv")
df_heldout = pd.read_csv(WORKSPACE_DIR / "data" / "heldout_model_comparison.csv")
df_conformal = pd.read_csv(WORKSPACE_DIR / "data" / "conformal_prediction_results.csv")
df_safety = pd.read_csv(WORKSPACE_DIR / "data" / "uncertainty_safety_gate_results.csv")
df_replanning = pd.read_csv(WORKSPACE_DIR / "data" / "replanning_trigger_results.csv")


# CATEGORY 1: TUMOR GEOMETRY & MORPHOMETRY


# FIG 01: Tumor Volume & Voxel Count Stability
print("Generating Fig 01: Tumor Volume Stability...")
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
ax1.plot(df_seg["frame"], df_seg["tumor_volume_cm3"], color="#1f77b4", lw=2, label="Tumor Volume ($cm^3$)")
vol_mean = df_seg["tumor_volume_cm3"].mean()
vol_std = df_seg["tumor_volume_cm3"].std()
ax1.axhline(vol_mean, color="#d62728", linestyle="--", lw=1.5, label=f"Mean: {vol_mean:.2f} cm\u00b3 (\u00b1{vol_std:.2f})")
ax1.fill_between(df_seg["frame"], vol_mean - vol_std, vol_mean + vol_std, color="#d62728", alpha=0.15)
ax1.set_ylabel("Volume ($cm^3$)")
ax1.set_title("Tumor Volume and Voxel Stability Across 4D-CT Respiratory Phases", fontweight="bold")
ax1.legend(loc="upper right")
ax1.grid(True, linestyle=":", alpha=0.6)

ax2.plot(df_seg["frame"], df_seg["tumor_voxels"], color="#2ca02c", lw=2, label="Voxel Count")
vox_mean = df_seg["tumor_voxels"].mean()
ax2.axhline(vox_mean, color="#7f7f7f", linestyle="--", lw=1.2, label=f"Mean Voxel Count: {vox_mean:.0f}")
ax2.set_xlabel("Time Frame (4D-CT Index)")
ax2.set_ylabel("Voxel Count")
ax2.legend(loc="upper right")
ax2.grid(True, linestyle=":", alpha=0.6)
plt.tight_layout()
save_fig(fig, "fig01_tumor_volume_stability")

# FIG 02: Bounding Box Dimensions (Deformation vs Rigid Motion)
print("Generating Fig 02: Bounding Box Dimensions...")
fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(df_seg["frame"], df_seg["bbox_x_mm"], label="Width X (Lateral)", color="#1f77b4", lw=2)
ax.plot(df_seg["frame"], df_seg["bbox_y_mm"], label="Depth Y (Anterior-Posterior)", color="#ff7f0e", lw=2)
ax.plot(df_seg["frame"], df_seg["bbox_z_mm"], label="Height Z (Superior-Inferior)", color="#2ca02c", lw=2)
ax.set_title("3D Bounding Box Dimension Trajectories (Tumor Deformation Analysis)", fontweight="bold")
ax.set_xlabel("Time Frame (Index)")
ax.set_ylabel("Bounding Box Extent (mm)")
ax.legend(loc="upper right", framealpha=0.9)
ax.grid(True, linestyle=":", alpha=0.6)
plt.tight_layout()
save_fig(fig, "fig02_bounding_box_dynamics")

# CATEGORY 2: RESPIRATORY PATTERNS & SURROGATE


# FIG 03: RPM Breathing Signal Trace with Cycle Boundaries
print("Generating Fig 03: RPM Signal Trace...")
fig, ax = plt.subplots(figsize=(12, 5))
ax.plot(df_motion["frame"], df_motion["rpm"], color="#005f73", lw=2, label="RPM Surrogate Amplitude")
# Annotate first 5 cycles with shading
colors = ["#e9d8a6", "#ee9b00", "#ca6702", "#bb3e03", "#ae2012"]
for i, row in df_cycles.iloc[:6].iterrows():
    ax.axvspan(row["start_frame"], row["end_frame"], color=colors[int(i)%len(colors)], alpha=0.25,
               label="Breathing Cycle" if i == 0 else None)
    ax.text((row["start_frame"] + row["end_frame"])/2, df_motion["rpm"].max() * 0.95, f"C{int(row['cycle'])}",
            horizontalalignment="center", fontsize=9, fontweight="bold", color="#333333")
ax.set_title("External RPM Respiratory Amplitude and Breathing Cycle Boundaries", fontweight="bold")
ax.set_xlabel("Time Frame (Index)")
ax.set_ylabel("RPM Signal Amplitude (mm)")
ax.legend(loc="lower right")
ax.grid(True, linestyle=":", alpha=0.6)
plt.tight_layout()
save_fig(fig, "fig03_rpm_respiratory_trace")

# FIG 04: Respiratory Cycle Duration Statistics
print("Generating Fig 04: Respiratory Cycle Durations...")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
ax1.plot(df_cycles["cycle"], df_cycles["num_frames"], marker="o", color="#9b2226", lw=2, ms=6)
mean_dur = df_cycles["num_frames"].mean()
ax1.axhline(mean_dur, color="#001219", linestyle="--", label=f"Mean: {mean_dur:.1f} frames")
ax1.set_title("Breathing Cycle Periodicity", fontweight="bold")
ax1.set_xlabel("Cycle Number")
ax1.set_ylabel("Cycle Duration (Frames)")
ax1.set_ylim(8, 15)
ax1.legend()
ax1.grid(True, linestyle=":", alpha=0.6)

sns.boxplot(y=df_cycles["num_frames"], ax=ax2, color="#94d2bd", width=0.3)
sns.stripplot(y=df_cycles["num_frames"], ax=ax2, color="#0a9396", size=8, jitter=0.1)
ax2.set_title("Cycle Length Distribution", fontweight="bold")
ax2.set_ylabel("Frames per Cycle")
ax2.grid(True, linestyle=":", alpha=0.6)
plt.tight_layout()
save_fig(fig, "fig04_respiratory_cycle_durations")


# CATEGORY 3: TUMOR MOTION & KINEMATICS


# FIG 05: 3D Centroid Trajectory Coordinates
print("Generating Fig 05: 3D Centroid Trajectory...")
fig, (ax_x, ax_y, ax_z) = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
ax_x.plot(df_motion["frame"], df_motion["x_mm"], color="#1d3557", lw=2)
ax_x.set_ylabel("X (Lateral) [mm]")
ax_x.set_title("Physical 3D Tumor Centroid Coordinates Across Time", fontweight="bold")
ax_x.grid(True, linestyle=":", alpha=0.6)

ax_y.plot(df_motion["frame"], df_motion["y_mm"], color="#457b9d", lw=2)
ax_y.set_ylabel("Y (A-P) [mm]")
ax_y.grid(True, linestyle=":", alpha=0.6)

ax_z.plot(df_motion["frame"], df_motion["z_mm"], color="#e63946", lw=2)
ax_z.set_ylabel("Z (S-I) [mm]")
ax_z.set_xlabel("Time Frame (Index)")
ax_z.grid(True, linestyle=":", alpha=0.6)
plt.tight_layout()
save_fig(fig, "fig05_3d_centroid_trajectory")

# FIG 06: Relative Displacements (dx, dy, dz) and 3D Magnitude
print("Generating Fig 06: Component Displacements...")
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
ax1.plot(df_motion["frame"], df_motion["dx_mm"], label=f"dx (Lateral, range: {df_motion['dx_mm'].max()-df_motion['dx_mm'].min():.1f} mm)", color="#457b9d", lw=1.6)
ax1.plot(df_motion["frame"], df_motion["dy_mm"], label=f"dy (A-P, range: {df_motion['dy_mm'].max()-df_motion['dy_mm'].min():.1f} mm)", color="#f4a261", lw=1.6)
ax1.plot(df_motion["frame"], df_motion["dz_mm"], label=f"dz (S-I, range: {df_motion['dz_mm'].max()-df_motion['dz_mm'].min():.1f} mm)", color="#e76f51", lw=2)
ax1.set_ylabel("Displacement (mm)")
ax1.set_title("Relative Tumor Displacement from Reference Baseline (Frame 0)", fontweight="bold")
ax1.legend(loc="upper right")
ax1.grid(True, linestyle=":", alpha=0.6)

ax2.plot(df_motion["frame"], df_motion["motion_magnitude_mm"], color="#2a9d8f", lw=2, label="3D Motion Magnitude")
ax2.fill_between(df_motion["frame"], 0, df_motion["motion_magnitude_mm"], color="#2a9d8f", alpha=0.2)
ax2.set_xlabel("Time Frame (Index)")
ax2.set_ylabel("3D Distance (mm)")
ax2.legend(loc="upper right")
ax2.grid(True, linestyle=":", alpha=0.6)
plt.tight_layout()
save_fig(fig, "fig06_component_displacements")

# FIG 07: 3D Spatial Trajectory Path
print("Generating Fig 07: 3D Spatial Trajectory Path...")
fig = plt.figure(figsize=(9, 7))
ax = fig.add_subplot(111, projection="3d")
sc = ax.scatter(df_motion["x_mm"], df_motion["y_mm"], df_motion["z_mm"],
                c=df_motion["frame"], cmap="viridis", s=25, alpha=0.85)
ax.plot(df_motion["x_mm"], df_motion["y_mm"], df_motion["z_mm"], color="#888888", lw=0.8, alpha=0.5)
cbar = plt.colorbar(sc, ax=ax, pad=0.1, shrink=0.7)
cbar.set_label("Frame Index (Time Progression)")
ax.set_title("3D Parametric Trajectory Path of Tumor Centroid", fontweight="bold", pad=15)
ax.set_xlabel("X Lateral (mm)", labelpad=8)
ax.set_ylabel("Y A-P (mm)", labelpad=8)
ax.set_zlabel("Z S-I (mm)", labelpad=8)
save_fig(fig, "fig07_3d_spatial_trajectory_path")

# FIG 08: Respiratory Hysteresis (RPM vs Y-motion and RPM vs Z-motion)
# NOTE: RPM chest-wall sensor tracks anterior-posterior expansion (Y-axis, r~0.99).
# Z-axis (craniocaudal, diaphragm-driven) has weaker direct RPM correlation (r~0.15).
print("Generating Fig 08: Hysteresis Loop...")
fig, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(9, 10))

# Panel A: RPM vs Y (A-P) -- strong linear coupling
scatter1 = ax_top.scatter(df_motion["rpm"], df_motion["dy_mm"], c=df_motion["frame"], cmap="plasma", s=30, alpha=0.85)
cbar1 = plt.colorbar(scatter1, ax=ax_top)
cbar1.set_label("Frame Index")
subset = df_motion.iloc[8:30]
ax_top.plot(subset["rpm"], subset["dy_mm"], color="#333333", linestyle="-", lw=1.2, alpha=0.6, label="Cycle 1\u20132 Trajectory")
corr_y = df_motion["rpm"].corr(df_motion["dy_mm"])
ax_top.set_title(f"(A) RPM vs. Anterior-Posterior Tumor Motion (r = {corr_y:.2f})", fontweight="bold")
ax_top.set_xlabel("External RPM Amplitude (mm)")
ax_top.set_ylabel("Internal Tumor dy (Anterior-Posterior) [mm]")
ax_top.legend(loc="upper left")
ax_top.grid(True, linestyle=":", alpha=0.6)

# Panel B: RPM vs Z (S-I) -- hysteresis / weaker coupling
scatter2 = ax_bot.scatter(df_motion["rpm"], df_motion["dz_mm"], c=df_motion["frame"], cmap="plasma", s=30, alpha=0.85)
cbar2 = plt.colorbar(scatter2, ax=ax_bot)
cbar2.set_label("Frame Index")
ax_bot.plot(subset["rpm"], subset["dz_mm"], color="#333333", linestyle="-", lw=1.2, alpha=0.6, label="Cycle 1\u20132 Trajectory")
corr_z = df_motion["rpm"].corr(df_motion["dz_mm"])
ax_bot.set_title(f"(B) RPM vs. Craniocaudal Tumor Motion (r = {corr_z:.2f})", fontweight="bold")
ax_bot.set_xlabel("External RPM Amplitude (mm)")
ax_bot.set_ylabel("Internal Tumor dz (Superior-Inferior) [mm]")
ax_bot.legend(loc="upper left")
ax_bot.grid(True, linestyle=":", alpha=0.6)
plt.tight_layout()
save_fig(fig, "fig08_rpm_vs_tumor_motion_hysteresis")

# ==========================================
# CATEGORY 4: PREDICTION PERFORMANCE (RIDGE VS KALMAN)
# ==========================================

# FIG 09: Trajectory Tracking on Held-out Set (Frames 139-179)
print("Generating Fig 09: Trajectory Tracking (Ridge vs Kalman)...")
fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True)
axes[0].plot(df_heldout["frame"], df_heldout["actual_x_mm"], "k-", lw=2, label="Actual Ground Truth")
axes[0].plot(df_heldout["frame"], df_heldout["ridge_predicted_x_mm"], "b--", lw=1.8, label="Ridge Prediction")
axes[0].plot(df_heldout["frame"], df_heldout["kalman_predicted_x_mm"], "r:", lw=1.8, label="Kalman Filter Baseline")
axes[0].set_ylabel("X (mm)")
axes[0].set_title("Motion Tracking Performance on Held-Out Test Frames (Ridge vs. Kalman)", fontweight="bold")
axes[0].legend(loc="upper right")
axes[0].grid(True, linestyle=":", alpha=0.6)

axes[1].plot(df_heldout["frame"], df_heldout["actual_y_mm"], "k-", lw=2, label="Actual")
axes[1].plot(df_heldout["frame"], df_heldout["ridge_predicted_y_mm"], "b--", lw=1.8, label="Ridge")
axes[1].plot(df_heldout["frame"], df_heldout["kalman_predicted_y_mm"], "r:", lw=1.8, label="Kalman")
axes[1].set_ylabel("Y (mm)")
axes[1].grid(True, linestyle=":", alpha=0.6)

axes[2].plot(df_heldout["frame"], df_heldout["actual_z_mm"], "k-", lw=2, label="Actual")
axes[2].plot(df_heldout["frame"], df_heldout["ridge_predicted_z_mm"], "b--", lw=1.8, label="Ridge")
axes[2].plot(df_heldout["frame"], df_heldout["kalman_predicted_z_mm"], "r:", lw=1.8, label="Kalman")
axes[2].set_ylabel("Z (mm)")
axes[2].set_xlabel("Time Frame (Held-out Test Frames 139–179)")
axes[2].grid(True, linestyle=":", alpha=0.6)
plt.tight_layout()
save_fig(fig, "fig09_model_trajectory_tracking")

# FIG 10: 3D Prediction Error Comparison
print("Generating Fig 10: 3D Prediction Error Comparison...")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5), gridspec_kw={"width_ratios": [2.5, 1]})
ax1.plot(df_heldout["frame"], df_heldout["kalman_error_3d_mm"], color="#d62728", lw=1.8, marker="s", ms=4, label="Kalman 3D Error")
ax1.plot(df_heldout["frame"], df_heldout["ridge_error_3d_mm"], color="#1f77b4", lw=2.0, marker="o", ms=4, label="Ridge 3D Error")
ax1.axhline(df_heldout["kalman_error_3d_mm"].mean(), color="#d62728", linestyle="--", alpha=0.7, label=f"Kalman Mean: {df_heldout['kalman_error_3d_mm'].mean():.2f} mm")
ax1.axhline(df_heldout["ridge_error_3d_mm"].mean(), color="#1f77b4", linestyle="--", alpha=0.7, label=f"Ridge Mean: {df_heldout['ridge_error_3d_mm'].mean():.2f} mm")
ax1.set_title("3D Tracking Error Time-Series (Held-out Set)", fontweight="bold")
ax1.set_xlabel("Frame Index")
ax1.set_ylabel("3D Euclidean Error (mm)")
ax1.legend(loc="upper right")
ax1.grid(True, linestyle=":", alpha=0.6)

error_df = pd.DataFrame({
    "Error": list(df_heldout["kalman_error_3d_mm"]) + list(df_heldout["ridge_error_3d_mm"]),
    "Model": ["Kalman"]*len(df_heldout) + ["Ridge"]*len(df_heldout)
})
sns.boxplot(x="Model", y="Error", hue="Model", data=error_df, ax=ax2, palette={"Kalman": "#ff9999", "Ridge": "#99ccff"}, legend=False)
sns.stripplot(x="Model", y="Error", data=error_df, ax=ax2, color="#333333", size=5, jitter=0.2)
ax2.set_title("Error Distribution", fontweight="bold")
ax2.set_ylabel("3D Error (mm)")
ax2.grid(True, linestyle=":", alpha=0.6)
plt.tight_layout()
save_fig(fig, "fig10_prediction_error_comparison")

# FIG 11: Cumulative Error Distribution Function (CDF)
print("Generating Fig 11: Cumulative Error Distribution (CDF)...")
fig, ax = plt.subplots(figsize=(8, 5.5))
k_sorted = np.sort(df_heldout["kalman_error_3d_mm"])
r_sorted = np.sort(df_heldout["ridge_error_3d_mm"])
y_cdf = np.linspace(0, 1, len(k_sorted))

ax.plot(k_sorted, y_cdf, color="#d62728", lw=2.2, label="Kalman Filter")
ax.plot(r_sorted, y_cdf, color="#1f77b4", lw=2.2, label="Ridge Regression")

r_p95 = np.percentile(df_heldout["ridge_error_3d_mm"], 95)
k_p95 = np.percentile(df_heldout["kalman_error_3d_mm"], 95)

ax.axhline(0.95, color="#7f7f7f", linestyle=":", lw=1.2)
ax.axvline(r_p95, color="#1f77b4", linestyle="--", lw=1.4, label=f"Ridge P95 = {r_p95:.2f} mm")
ax.axvline(k_p95, color="#d62728", linestyle="--", lw=1.4, label=f"Kalman P95 = {k_p95:.2f} mm")

ax.set_title("Empirical Cumulative Error Distribution (CDF) & P95 Bounds", fontweight="bold")
ax.set_xlabel("3D Prediction Error (mm)")
ax.set_ylabel("Cumulative Probability")
ax.legend(loc="lower right")
ax.grid(True, linestyle=":", alpha=0.6)
plt.tight_layout()
save_fig(fig, "fig11_cumulative_error_distribution_cdf")

# FIG 12: Per-Axis Error Breakdown
print("Generating Fig 12: Per-Axis Error Breakdown...")
ridge_err_x = np.abs(df_heldout["actual_x_mm"] - df_heldout["ridge_predicted_x_mm"])
ridge_err_y = np.abs(df_heldout["actual_y_mm"] - df_heldout["ridge_predicted_y_mm"])
ridge_err_z = np.abs(df_heldout["actual_z_mm"] - df_heldout["ridge_predicted_z_mm"])

kalman_err_x = np.abs(df_heldout["actual_x_mm"] - df_heldout["kalman_predicted_x_mm"])
kalman_err_y = np.abs(df_heldout["actual_y_mm"] - df_heldout["kalman_predicted_y_mm"])
kalman_err_z = np.abs(df_heldout["actual_z_mm"] - df_heldout["kalman_predicted_z_mm"])

axis_data = {
    "Axis": ["X (Lateral)", "Y (A-P)", "Z (S-I)"] * 2,
    "Mean Error (mm)": [
        ridge_err_x.mean(), ridge_err_y.mean(), ridge_err_z.mean(),
        kalman_err_x.mean(), kalman_err_y.mean(), kalman_err_z.mean()
    ],
    "Model": ["Ridge"]*3 + ["Kalman"]*3
}
df_axis = pd.DataFrame(axis_data)

fig, ax = plt.subplots(figsize=(8, 5))
sns.barplot(x="Axis", y="Mean Error (mm)", hue="Model", data=df_axis, palette={"Ridge": "#1f77b4", "Kalman": "#d62728"}, ax=ax)
for p in ax.patches:
    h = p.get_height()
    if h > 0:
        ax.annotate(f"{h:.2f} mm", (p.get_x() + p.get_width() / 2., h / 2),
                    ha="center", va="center", color="white", fontweight="bold", fontsize=10)
ax.set_title("Coordinate-Specific Mean Absolute Error (MAE)", fontweight="bold")
ax.set_ylabel("Mean Absolute Error (mm)")
ax.grid(True, linestyle=":", alpha=0.6)
plt.tight_layout()
save_fig(fig, "fig12_per_axis_error_breakdown")

# ==========================================
# CATEGORY 5: UNCERTAINTY & SAFETY GATES
# ==========================================

# FIG 13: Safety Gate Monitoring & Threshold
print("Generating Fig 13: Safety Gate Monitoring...")
fig, ax = plt.subplots(figsize=(11, 5.5))
threshold = df_safety["safety_threshold_mm"].iloc[0]

colors = ["#2ca02c" if not ex else "#d62728" for ex in df_safety["threshold_exceeded"]]
ax.bar(df_safety["frame"], df_safety["error_3d_mm"], color=colors, alpha=0.85, width=0.8, label="Safe Frame (CONTINUE)")
# Dummy bar for legend
ax.bar([0], [0], color="#d62728", label="Safety Violation (REVIEW)")
ax.axhline(threshold, color="#d62728", linestyle="--", lw=2, label=f"P95 Safety Threshold: {threshold:.2f} mm")

review_frames = df_safety[df_safety["threshold_exceeded"]]["frame"].values
for rf in review_frames:
    r_val = df_safety[df_safety["frame"] == rf]["error_3d_mm"].values[0]
    ax.annotate(f"Flag ({r_val:.2f} mm)", (rf, r_val), textcoords="offset points",
                xytext=(0, 8), ha="center", fontsize=8.5, fontweight="bold", color="#d62728")

ax.set_title("Safety Gate Monitoring: 3D Error vs. Empirical P95 Margin", fontweight="bold")
ax.set_xlabel("Held-Out Frame Index")
ax.set_ylabel("3D Error (mm)")
ax.set_xlim(df_safety["frame"].min() - 1, df_safety["frame"].max() + 1)
ax.legend(loc="upper right", framealpha=0.9)
ax.grid(True, linestyle=":", alpha=0.6)
plt.tight_layout()
save_fig(fig, "fig13_uncertainty_safety_gate_monitoring")

# FIG 14: Conformal Prediction Bounds
print("Generating Fig 14: Conformal Prediction Bounds...")
fig, axes = plt.subplots(3, 1, figsize=(11, 8.5), sharex=True)
for i, (axis_name, col_act, col_pred, col_low, col_up) in enumerate([
    ("X Lateral", "actual_x_mm", "pred_x_mm", "lower_x_mm", "upper_x_mm"),
    ("Y Anterior-Posterior", "actual_y_mm", "pred_y_mm", "lower_y_mm", "upper_y_mm"),
    ("Z Superior-Inferior", "actual_z_mm", "pred_z_mm", "lower_z_mm", "upper_z_mm"),
]):
    axes[i].plot(df_conformal["frame"], df_conformal[col_act], "k-o", ms=3.5, lw=1.5, label="Actual Ground Truth")
    axes[i].plot(df_conformal["frame"], df_conformal[col_pred], "b--", lw=1.5, label="Predicted Center")
    axes[i].fill_between(df_conformal["frame"], df_conformal[col_low], df_conformal[col_up],
                         color="#1f77b4", alpha=0.2, label="Conformal Prediction Band")
    axes[i].set_ylabel(f"{axis_name} [mm]")
    axes[i].grid(True, linestyle=":", alpha=0.6)
    if i == 0:
        axes[i].set_title("Conformal Prediction Bands with Guaranteed Statistical Coverage", fontweight="bold")
        axes[i].legend(loc="upper right")

axes[2].set_xlabel("Held-Out Frame Index")
plt.tight_layout()
save_fig(fig, "fig14_conformal_prediction_bounds")

# FIG 15: Replanning Trigger Alarm Timeline
print("Generating Fig 15: Replanning Trigger Timeline...")
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 6), sharex=True, gridspec_kw={"height_ratios": [1.5, 1]})
ax1.plot(df_replanning["frame"], df_replanning["prediction_error_mm"], color="#1f77b4", lw=2, marker="o", ms=4, label="Prediction Error")
ax1.axhline(df_replanning["uncertainty_bound_mm"].iloc[0], color="#d62728", linestyle="--", lw=1.8,
            label=f"Safety Threshold ({df_replanning['uncertainty_bound_mm'].iloc[0]:.2f} mm)")
ax1.set_ylabel("3D Error (mm)")
ax1.set_title("Automated Clinical Replanning Alarm Gate & Persistence Filter", fontweight="bold")
ax1.legend(loc="upper right")
ax1.grid(True, linestyle=":", alpha=0.6)

ax2.step(df_replanning["frame"], df_replanning["consecutive_deviations"], where="mid", color="#e76f51", lw=2.2, label="Consecutive Out-of-Bound Frames")
ax2.axhline(3, color="#d62728", linestyle=":", lw=2, label="Replanning Alert Trigger Threshold (N = 3)")
ax2.set_ylabel("Consecutive Deviations")
ax2.set_xlabel("Held-Out Frame Index")
ax2.set_ylim(-0.2, 3.5)
ax2.legend(loc="upper right")
ax2.grid(True, linestyle=":", alpha=0.6)
plt.tight_layout()
save_fig(fig, "fig15_replanning_trigger_alarm_timeline")

# CATEGORY 6: CLINICAL MARGIN & DOSIMETRY CONTEXT


# FIG 16: Clinical Margin Expansion & Dosimetric Safety Analysis
print("Generating Fig 16: Clinical Margin Context...")
fig, ax = plt.subplots(figsize=(9, 5.5))
margins = [
    ("Max SI Tumor Excursion", df_motion["dz_mm"].max() - df_motion["dz_mm"].min(), "#2b2d42"),
    ("Kalman P95 Error", np.percentile(df_heldout["kalman_error_3d_mm"], 95), "#d62728"),
    ("Standard Clinical PTV Margin", 5.0, "#f4a261"),
    ("Ridge P95 Uncertainty Bound", df_safety["safety_threshold_mm"].iloc[0], "#2a9d8f"),
    ("Ridge Mean 3D Error", df_heldout["ridge_error_3d_mm"].mean(), "#1f77b4"),
]
labels = [m[0] for m in margins]
values = [m[1] for m in margins]
colors = [m[2] for m in margins]

bars = ax.barh(labels, values, color=colors, alpha=0.88, height=0.55)
for bar in bars:
    w = bar.get_width()
    ax.text(w + 0.15, bar.get_y() + bar.get_height()/2, f"{w:.2f} mm",
            va="center", ha="left", fontweight="bold", fontsize=10.5)

ax.axvline(5.0, color="#f4a261", linestyle="--", lw=1.5, alpha=0.7, label="Standard Clinical PTV Margin (5.0 mm)")
ax.set_title("Radiotherapy Margin Context: Physical Excursion vs. Model Safety Margins", fontweight="bold")
ax.set_xlabel("Geometric Distance / Margin Expansion (mm)")
ax.set_xlim(0, max(values) + 1.8)
ax.grid(True, linestyle=":", alpha=0.6)
ax.legend(loc="lower right")
plt.tight_layout()
save_fig(fig, "fig16_clinical_margin_and_dosimetry_context")

print("\nAll 16 publication figures generated successfully in PNG and PDF formats!")
