# Single-column typography refinement

The two PDF figures retain the CAS manuscript column width, 83.737 mm. Following feedback that the first single-column version gave too much space to text, the main font sizes are reduced by about 12–14% and the plot panels are enlarged within the same canvas.

| Text | Previous single-column version | Refined version |
|---|---:|---:|
| Ticks, legend, fixed-N explanatory notes | 7 pt | 6 pt |
| Axis labels | 8 pt | 7 pt |
| Model titles | 8.5 pt | 7.5 pt |
| Panel labels | 7.5 pt | 6.5 pt |

Mathematical scripts use their normal smaller sizes, 4.2–4.9 pt. The requested reference, `combined_accuracy_analysis.png`, has effective 4.08 pt ticks, 4.37 pt cell annotations and 5.25 pt axis/colorbar labels at the same column width. These reference sizes were calculated from the 2262-pixel, 300-dpi export and verified by reproducing the PNG pixel-for-pixel from its renderer. The refined PDFs use a modest reduction while retaining larger text than that reference.

Both legends now use three columns and three rows. Tighter margins and spacing allow the curves to occupy more of the figure:

| Figure | Panel width increase | Panel height increase | Panel area increase | Unchanged canvas |
|---|---:|---:|---:|---|
| Resolution scaling | 9.61% | 13.64% | 24.57% | 83.737 × 99.06 mm |
| Fixed-N classification | 8.84% | 15.74% | 25.97% | 83.737 × 101.6 mm |

The six-panel structure, all seven device labels, plotted values, colors, marker shapes, line widths and axis limits remain. Resolution labels show 48, 224 and 448; intermediate 112/336 tick marks remain, and all 26 measured resolutions are plotted. Fixed-N retains all N labels, disconnected Offline points and the explanatory footer.

## Validation

- Inspected the final PDFs at 144 dpi (475 pixels across a column) and high resolution, alongside the previous single-column PDFs and the requested accuracy reference. The smaller text remains readable and the larger panels make the curves easier to inspect. Independent visual review found no clipping or text collisions.
- PDF text bounding-box checks found no out-of-page spans or intersections wider than 0.3 pt and taller than 0.5 pt. All six panel labels and seven device names are present. Exact text sizes, margins and final PDF hashes are recorded in `single_column_typography_metrics.json`.
- Both PDFs are single-page vector graphics with embedded TrueType fonts; no raster image XObjects or Type-3 fonts.
- Executed the original Git HEAD renderer, the previous single-column renderer and the refined renderer with identical data. All 1,188 resolution line coordinates, 231 fixed-N line coordinates and 21 Offline points match exactly, as do all axis scales and limits. Panel dimensions were measured from the Matplotlib axes. See `single_column_artist_data_comparison.json`.
- All 51 pre-existing artifact CSV files remain byte-identical after regeneration. Numerical golden values are unchanged; updated PDF hashes retain both previous versions' hashes for provenance.

Final checks: `scripts/verify_artifacts.py` PASS; `python -m pytest`: 10 passed; `shasum -a 256 -c expected/checksums.sha256`: both PDFs OK.

## Manuscript use

Use `\includegraphics[width=\columnwidth]{...}` inside `figure`. At the manuscript's current `0.48\textwidth` inclusion, the difference is only 0.37% (a 6 pt label becomes 5.98 pt). The manuscript source was not modified.

The companion `single_column_typography_review.pdf` compares the previous single-column version with this refinement at equal physical width. Print at 100% for a physical-size comparison. This is a PDF rendering check, not a printer proof or full manuscript recompile. Review files are historical snapshots retained in `expected/typography_review/`, outside the generated `artifacts/` tree, so `reproduce_all.py --clean` preserves them. Source hashes and validation counts describe the typography review at the time it was performed; subsequent non-rendering edits may change source hashes. The final PDF and PNG figures regenerate from source.
