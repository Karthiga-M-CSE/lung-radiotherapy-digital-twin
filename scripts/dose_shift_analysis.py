import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pydicom
import numpy as np

import os
from pathlib import Path

from src.config import RTSTRUCT_FILE, RTDOSE_FILE
from src.utils.logging import get_logger

logger = get_logger("dose_shift_analysis")

sfile = RTSTRUCT_FILE
dfile = RTDOSE_FILE

if not Path(sfile).exists() or not Path(dfile).exists():
    print("=" * 60)
    print("DOSIMETRIC SHIFT ANALYSIS - DICOM INPUT REQUIRED")
    print("=" * 60)
    print(f"RTSTRUCT Path : {sfile} (Exists: {Path(sfile).exists()})")
    print(f"RTDOSE Path   : {dfile} (Exists: {Path(dfile).exists()})")
    print("\nTo specify DICOM inputs, set the environment variables:")
    print("  set RTSTRUCT_PATH=<path_to_rtstruct.dcm>")
    print("  set RTDOSE_PATH=<path_to_rtdose.dcm>")
    print("\nSkipping dosimetric calculation as sample DICOM files are not present.")
    print("=" * 60)
    raise SystemExit(0)

S = pydicom.dcmread(str(sfile))
D = pydicom.dcmread(str(dfile))

dose = D.pixel_array.astype(float) * float(D.DoseGridScaling)

print("Dose array shape:", dose.shape)
print("Dose maximum:", dose.max(), "Gy")

roi = next(
    x for x in S.ROIContourSequence
    if x.ReferencedROINumber == 3
)

origin = np.array(D.ImagePositionPatient, dtype=float)

sx = float(D.PixelSpacing[0])
sy = float(D.PixelSpacing[1])

def polygon_inside(rows, cols, shape):

    rmin = max(0, int(np.floor(rows.min())))
    rmax = min(shape[0] - 1, int(np.ceil(rows.max())))

    cmin = max(0, int(np.floor(cols.min())))
    cmax = min(shape[1] - 1, int(np.ceil(cols.max())))

    rr, cc = np.meshgrid(
        np.arange(rmin, rmax + 1),
        np.arange(cmin, cmax + 1),
        indexing="ij"
    )

    inside = np.zeros(rr.shape, dtype=bool)

    j = len(rows) - 1

    for i in range(len(rows)):

        condition = (
            ((rows[i] > rr) != (rows[j] > rr))
            &
            (
                cc
                <
                (cols[j] - cols[i])
                * (rr - rows[i])
                / (rows[j] - rows[i] + 1e-12)
                + cols[i]
            )
        )

        inside ^= condition

        j = i

    return rr, cc, inside

mask = np.zeros(dose.shape, dtype=bool)

for contour in roi.ContourSequence:

    points = np.array(
        contour.ContourData,
        dtype=float
    ).reshape(-1, 3)

    z = points[0, 2]

    z_index = int(round(z - origin[2]))

    if z_index < 0 or z_index >= dose.shape[0]:
        continue

    cols = (points[:, 0] - origin[0]) / sx
    rows = (points[:, 1] - origin[1]) / sy

    rr, cc, inside = polygon_inside(
        rows,
        cols,
        dose.shape[1:]
    )

    mask[z_index, rr, cc] |= inside

def dose_stats(test_mask):

    values = dose[test_mask]

    if len(values) == 0:
        return None

    return {
        "voxels": len(values),
        "mean": values.mean(),
        "D95": np.percentile(values, 5),
        "max": values.max()
    }

baseline = dose_stats(mask)

print()
print("========================================")
print("BASELINE CTV_1")
print("========================================")

print("CTV voxels :", baseline["voxels"])
print("Dmean      :", round(baseline["mean"], 4), "Gy")
print("D95        :", round(baseline["D95"], 4), "Gy")
print("Dmax       :", round(baseline["max"], 4), "Gy")

def shift_mask(mask, dx_mm, dy_mm, dz_mm):

    dx = int(round(dx_mm / sx))
    dy = int(round(dy_mm / sy))
    dz = int(round(dz_mm))

    shifted = np.zeros_like(mask)

    z_src_start = max(0, -dz)
    z_src_end = min(mask.shape[0], mask.shape[0] - dz)

    y_src_start = max(0, -dy)
    y_src_end = min(mask.shape[1], mask.shape[1] - dy)

    x_src_start = max(0, -dx)
    x_src_end = min(mask.shape[2], mask.shape[2] - dx)

    z_dst_start = max(0, dz)
    z_dst_end = min(mask.shape[0], mask.shape[0] + dz)

    y_dst_start = max(0, dy)
    y_dst_end = min(mask.shape[1], mask.shape[1] + dy)

    x_dst_start = max(0, dx)
    x_dst_end = min(mask.shape[2], mask.shape[2] + dx)

    if (
        z_src_end > z_src_start
        and y_src_end > y_src_start
        and x_src_end > x_src_start
    ):

        shifted[
            z_dst_start:z_dst_end,
            y_dst_start:y_dst_end,
            x_dst_start:x_dst_end
        ] = mask[
            z_src_start:z_src_end,
            y_src_start:y_src_end,
            x_src_start:x_src_end
        ]

    return shifted

shifts = [0, 1, 2, 3, 3.68, 4]

print()
print("========================================")
print("POSITIVE X SHIFT")
print("========================================")

print("Shift(mm)   Dmean(Gy)   D95(Gy)   Dmax(Gy)")

for s in shifts:

    shifted = shift_mask(mask, s, 0, 0)

    stats = dose_stats(shifted)

    print(
        f"{s:8.2f}   "
        f"{stats['mean']:10.4f}   "
        f"{stats['D95']:8.4f}   "
        f"{stats['max']:8.4f}"
    )

print()
print("========================================")
print("POSITIVE Y SHIFT")
print("========================================")

print("Shift(mm)   Dmean(Gy)   D95(Gy)   Dmax(Gy)")

for s in shifts:

    shifted = shift_mask(mask, 0, s, 0)

    stats = dose_stats(shifted)

    print(
        f"{s:8.2f}   "
        f"{stats['mean']:10.4f}   "
        f"{stats['D95']:8.4f}   "
        f"{stats['max']:8.4f}"
    )

print()
print("========================================")
print("POSITIVE Z SHIFT")
print("========================================")

print("Shift(mm)   Dmean(Gy)   D95(Gy)   Dmax(Gy)")

for s in shifts:

    shifted = shift_mask(mask, 0, 0, s)

    stats = dose_stats(shifted)

    print(
        f"{s:8.2f}   "
        f"{stats['mean']:10.4f}   "
        f"{stats['D95']:8.4f}   "
        f"{stats['max']:8.4f}"
    )

print()
print("========================================")
print("EXPERIMENT COMPLETE")
print("========================================")
