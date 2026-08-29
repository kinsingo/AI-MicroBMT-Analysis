#!/usr/bin/env python3
"""Render the classification fixed-N Figure with the shared publication style.

Run ``analyze_s6_concurrency.py`` first.  This script treats its audited
``classification_s6_workload.csv`` as a read-only plotting source and replaces
only the manuscript Figure assets in ``outputs``.  It does not recompute S6.
"""

from __future__ import annotations

import hashlib
import itertools
import platform
import re
import struct
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parents[1]

from microbmt_analysis.config import (  # noqa: E402
    ACCELERATOR_COLORS,
    ACCELERATOR_DISPLAY_NAMES,
    ACCELERATOR_MARKERS,
    ALL_ACCELERATORS,
)


OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "derived" / "concurrency"
FIGURE_DIR = PROJECT_ROOT / "artifacts" / "figures"
AUDIT_DIR = PROJECT_ROOT / "artifacts" / "audits"
SOURCE_PATH = OUTPUT_DIR / "classification_s6_workload.csv"
PDF_PATH = FIGURE_DIR / "classification_fixed_n_224.pdf"
PNG_PATH = FIGURE_DIR / "classification_fixed_n_224.png"
PLOT_DATA_PATH = OUTPUT_DIR / "classification_fixed_n_224_plot_data.csv"
REPORT_PATH = AUDIT_DIR / "classification_fixed_n_224_visual_audit.md"

DEVICE_ORDER = list(ALL_ACCELERATORS)
DEVICE_LABELS = dict(ACCELERATOR_DISPLAY_NAMES)
DEVICE_COLORS = dict(ACCELERATOR_COLORS)
DEVICE_MARKERS = dict(ACCELERATOR_MARKERS)
MODEL_ORDER = ["mobilenetv2_w1_0", "resnet50_w1_0", "resnet101_w1_0"]
MODEL_LABELS = {
    "mobilenetv2_w1_0": "MobileNetV2",
    "resnet50_w1_0": "ResNet-50",
    "resnet101_w1_0": "ResNet-101",
}
FIXED_N = [2, 3, 4, 8]
CURVE_N = [1, 2, 3, 4, 8]
KEY = ["accelerator_type", "benchmark_model", "N"]


class FigureValidationError(RuntimeError):
    """Raised when the plotting source or rendered asset is inconsistent."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise FigureValidationError(message)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_and_audit() -> pd.DataFrame:
    require(SOURCE_PATH.is_file(), f"Missing plotting source: {SOURCE_PATH}")
    frame = pd.read_csv(SOURCE_PATH)
    required = {
        "task",
        "resolution",
        "accelerator_type",
        "benchmark_model",
        "model_label",
        "N",
        "status",
        "point_origin",
        "throughput_1_derived",
        "throughput_n_measured",
        "throughput_offline",
        "growth_g",
    }
    require(required.issubset(frame.columns), f"Plot source lacks columns: {sorted(required - set(frame.columns))}")
    require(len(frame) == 84, f"Expected 84 fixed-N cells, found {len(frame)}")
    require(frame["task"].eq("Classification").all(), "Plot source mixes another task")
    require(frame["resolution"].eq(224).all(), "Plot source contains a non-224 result")
    require(frame["status"].eq("scored").all(), "A classification Figure cell is not scored")
    require(
        frame["point_origin"].eq("measured_fixed_n").all(),
        "A fixed-N Figure cell is not a measured fixed-N result",
    )

    for column in ["N", "throughput_1_derived", "throughput_n_measured", "throughput_offline", "growth_g"]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
        require(frame[column].notna().all(), f"Missing/non-numeric {column}")
        require(np.isfinite(frame[column].to_numpy(dtype=float)).all(), f"Non-finite {column}")
    require(
        (frame[["throughput_1_derived", "throughput_n_measured", "throughput_offline", "growth_g"]] > 0)
        .all()
        .all(),
        "A plotted throughput/growth value is non-positive",
    )

    require(not frame.duplicated(KEY).any(), "Duplicate device/model/N plotting cell")
    expected = pd.DataFrame(
        itertools.product(DEVICE_ORDER, MODEL_ORDER, FIXED_N), columns=KEY
    )
    audit = expected.merge(frame[KEY], on=KEY, how="outer", indicator=True, validate="one_to_one")
    require(audit["_merge"].eq("both").all(), f"Fixed-N matrix mismatch: {audit['_merge'].value_counts().to_dict()}")

    for (device, model), group in frame.groupby(["accelerator_type", "benchmark_model"]):
        require(group["throughput_1_derived"].nunique() == 1, f"Q(1) changes across N: {device}, {model}")
        require(group["throughput_offline"].nunique() == 1, f"Offline changes across N: {device}, {model}")
    growth_check = frame["throughput_n_measured"] / frame["throughput_1_derived"]
    require(
        np.allclose(frame["growth_g"], growth_check, rtol=1e-10, atol=1e-10),
        "G(N) differs from Q(N)/Q(1)",
    )
    return frame


def build_plot_data(frame: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for device in DEVICE_ORDER:
        for model in MODEL_ORDER:
            group = frame[
                (frame["accelerator_type"] == device)
                & (frame["benchmark_model"] == model)
            ].sort_values("N")
            q1 = float(group.iloc[0]["throughput_1_derived"])
            offline = float(group.iloc[0]["throughput_offline"])
            rows.append(
                {
                    "accelerator_type": device,
                    "publication_label": DEVICE_LABELS[device],
                    "benchmark_model": model,
                    "model_label": MODEL_LABELS[model],
                    "endpoint": "N=1 (derived from latency)",
                    "plot_x": 1.0,
                    "N": 1,
                    "throughput_sps": q1,
                    "growth_g": 1.0,
                }
            )
            for _, source in group.iterrows():
                rows.append(
                    {
                        "accelerator_type": device,
                        "publication_label": DEVICE_LABELS[device],
                        "benchmark_model": model,
                        "model_label": MODEL_LABELS[model],
                        "endpoint": f"N={int(source['N'])} (measured)",
                        "plot_x": float(source["N"]),
                        "N": int(source["N"]),
                        "throughput_sps": float(source["throughput_n_measured"]),
                        "growth_g": float(source["growth_g"]),
                    }
                )
            rows.append(
                {
                    "accelerator_type": device,
                    "publication_label": DEVICE_LABELS[device],
                    "benchmark_model": model,
                    "model_label": MODEL_LABELS[model],
                    "endpoint": "Offline (measured; disconnected)",
                    "plot_x": 9.55,
                    "N": np.nan,
                    "throughput_sps": offline,
                    "growth_g": np.nan,
                }
            )
    result = pd.DataFrame(rows)
    require(len(result) == 7 * 3 * 6, "Plot-data expansion should contain 126 rows")
    return result


def set_publication_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 7.2,
            "axes.labelsize": 7.7,
            "axes.titlesize": 8.3,
            "xtick.labelsize": 6.8,
            "ytick.labelsize": 6.8,
            "legend.fontsize": 6.5,
            "lines.linewidth": 1.20,
            "lines.markersize": 3.3,
            "axes.linewidth": 0.65,
            "pdf.fonttype": 42,
            "pdf.compression": 0,
            "ps.fonttype": 42,
            "savefig.dpi": 300,
            "savefig.facecolor": "white",
        }
    )


def device_legend() -> list[Line2D]:
    handles = [
        Line2D(
            [0],
            [0],
            color=DEVICE_COLORS[device],
            marker=DEVICE_MARKERS[device],
            markeredgecolor="white",
            markeredgewidth=0.35,
            linewidth=1.35,
            label=DEVICE_LABELS[device],
        )
        for device in DEVICE_ORDER
    ]
    return [handles[index] for index in [0, 4, 1, 5, 2, 6, 3]]


def plot_figure(plot_data: pd.DataFrame) -> None:
    set_publication_style()
    figure, axes = plt.subplots(2, 3, figsize=(7.25, 4.75), sharex="row", sharey="row")

    throughput_min = float(plot_data["throughput_sps"].min())
    throughput_max = float(plot_data["throughput_sps"].max())
    growth_max = max(8.0, float(plot_data["growth_g"].max(skipna=True)))

    for column, model in enumerate(MODEL_ORDER):
        top = axes[0, column]
        bottom = axes[1, column]
        subset = plot_data[plot_data["benchmark_model"] == model]

        for device in DEVICE_ORDER:
            values = subset[subset["accelerator_type"] == device]
            fixed = values[values["N"].notna()].sort_values("plot_x")
            offline = values[values["N"].isna()]
            require(len(fixed) == 5 and len(offline) == 1, f"Expanded Figure data incomplete: {device}, {model}")
            common = {
                "color": DEVICE_COLORS[device],
                "marker": DEVICE_MARKERS[device],
                "markeredgecolor": "white",
                "markeredgewidth": 0.3,
                "zorder": 3,
            }
            top.plot(fixed["plot_x"], fixed["growth_g"], **common)
            bottom.plot(fixed["plot_x"], fixed["throughput_sps"], **common)
            bottom.scatter(
                offline["plot_x"],
                offline["throughput_sps"],
                s=16,
                color=DEVICE_COLORS[device],
                marker=DEVICE_MARKERS[device],
                edgecolors="white",
                linewidths=0.3,
                zorder=4,
            )

        top.plot(CURVE_N, CURVE_N, color="#555555", linestyle="--", linewidth=1.0, zorder=2)
        bottom.axvline(8.78, color="#A8A8A8", linestyle="--", linewidth=0.7, zorder=1)
        for row, axis in enumerate((top, bottom)):
            axis.grid(axis="y", color="#D2D2D2", linewidth=0.45, alpha=0.78, zorder=0)
            axis.spines[["top", "right"]].set_visible(False)
            panel = chr(ord("a") + row * 3 + column)
            axis.text(
                0.025,
                0.96,
                f"({panel})",
                transform=axis.transAxes,
                ha="left",
                va="top",
                fontweight="bold",
                fontsize=7.4,
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.72, "pad": 0.8},
                zorder=5,
            )
        top.set_title(MODEL_LABELS[model], pad=3.5, fontweight="bold")
        bottom.set_xlabel("Concurrent inputs, $N$")
        bottom.set_xticks([1, 2, 3, 4, 8, 9.55], labels=["1", "2", "3", "4", "8", "Off"])

    axes[0, 0].set_xlim(0.7, 8.25)
    axes[0, 0].set_ylim(0.0, growth_max * 1.04)
    axes[1, 0].set_xlim(0.7, 9.85)
    axes[1, 0].set_yscale("log")
    axes[1, 0].set_ylim(10 ** (np.floor(np.log10(throughput_min)) - 0.08), 10 ** (np.ceil(np.log10(throughput_max)) + 0.08))
    axes[0, 0].set_ylabel(r"Throughput growth, $G(N)$")
    axes[1, 0].set_ylabel("Aggregate throughput (samples/s)")
    axes[0, 0].text(
        0.025,
        0.84,
        "dashed: ideal $G=N$",
        transform=axes[0, 0].transAxes,
        fontsize=6.0,
        color="#444444",
        ha="left",
        va="top",
    )
    axes[1, 0].text(
        0.97,
        0.06,
        "Offline is disconnected",
        transform=axes[1, 0].transAxes,
        fontsize=5.8,
        color="#555555",
        ha="right",
        va="bottom",
    )

    figure.legend(
        handles=device_legend(),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        ncol=4,
        frameon=False,
        columnspacing=1.2,
        handlelength=1.8,
        handletextpad=0.4,
    )
    figure.subplots_adjust(
        left=0.085, right=0.995, bottom=0.095, top=0.825, wspace=0.09, hspace=0.17
    )
    figure.savefig(
        PDF_PATH,
        bbox_inches="tight",
        pad_inches=0.025,
        metadata={"Creator": "AI-MicroBMT analysis", "CreationDate": None, "ModDate": None},
    )
    figure.savefig(PNG_PATH, bbox_inches="tight", pad_inches=0.025, dpi=300)
    plt.close(figure)


def png_dimensions(path: Path) -> tuple[int, int]:
    with path.open("rb") as handle:
        header = handle.read(24)
    require(header[:8] == b"\x89PNG\r\n\x1a\n", f"Not a PNG: {path}")
    return struct.unpack(">II", header[16:24])


def render_audit() -> tuple[int, int]:
    payload = PDF_PATH.read_bytes()
    require(b"/Subtype /Image" not in payload, "PDF contains a raster image XObject")
    require(b"/FontFile2" in payload, "PDF does not contain an embedded TrueType font")
    require(b"/Subtype /Type3" not in payload, "PDF contains a Type-3 font")
    width, height = png_dimensions(PNG_PATH)
    require(width >= 2000, f"300 dpi review image is unexpectedly narrow: {width}px")
    return width, height


def write_report(source: pd.DataFrame, plot_data: pd.DataFrame) -> None:
    width, height = render_audit()
    labels = [DEVICE_LABELS[device] for device in DEVICE_ORDER]
    forbidden = ["M4 Core", "M4 CoreML EP"]
    require(not any(term in labels for term in forbidden), "Historical device abbreviation remains")
    lines = [
        "# Classification fixed-N publication Figure audit",
        "",
        "## Source audit",
        "",
        f"- `{SOURCE_PATH.name}`: 84 scored cells; SHA-256 `{sha256(SOURCE_PATH)}`.",
        "- Matrix: 7 deployment stacks × 3 models × 4 measured fixed-N levels at 224×224; no missing or duplicate cell.",
        "- For every device/model, Q(1) and Offline throughput are invariant across the four source rows.",
        "- `G(N)=Q(N)/Q(1)` was independently recomputed and matches the stored value.",
        "- The expanded plotting table contains 126 endpoints: N=1, N=2/3/4/8, and one disconnected Offline point for every device/model.",
        "",
        "## Style and rendering audit",
        "",
        "- Device order, exact publication names, colors, and markers match `analysis_config.py` and the S3 resolution Figure.",
        "- Panels (a)–(c) show G(N); panels (d)–(f) show raw aggregate throughput on a shared log scale.",
        "- Offline is separated by a vertical dashed line and is not connected to N=8.",
        "- The PDF contains no raster image XObject, embeds a TrueType font, and contains no Type-3 font.",
        f"- The PNG is {width}×{height} pixels and was exported at 300 dpi.",
        "",
        "## Output provenance",
        "",
        f"- `{PLOT_DATA_PATH.name}`: SHA-256 `{sha256(PLOT_DATA_PATH)}`.",
        f"- `{PDF_PATH.name}`: SHA-256 `{sha256(PDF_PATH)}`.",
        f"- `{PNG_PATH.name}`: SHA-256 `{sha256(PNG_PATH)}`.",
        f"- Script: `{Path(__file__).name}`; SHA-256 `{sha256(Path(__file__))}`.",
        f"- Python `{platform.python_version()}`; matplotlib `{matplotlib.__version__}`; pandas `{pd.__version__}`; numpy `{np.__version__}`.",
    ]
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    source = load_and_audit()
    plot_data = build_plot_data(source)
    plot_data.to_csv(PLOT_DATA_PATH, index=False, float_format="%.12g")
    plot_figure(plot_data)
    write_report(source, plot_data)
    print(f"Wrote {PDF_PATH}")
    print(f"Wrote {PNG_PATH}")
    print(f"Wrote {PLOT_DATA_PATH}")
    print(f"Wrote {REPORT_PATH}")


if __name__ == "__main__":
    main()
