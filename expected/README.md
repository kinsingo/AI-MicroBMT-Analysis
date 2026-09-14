# Manuscript golden references

This directory records the expected outputs for the five data-derived figures
and five data-derived tables in the final compile-target JPDC manuscript. It
does not cover the three conceptual figures or the three manually authored
tables (literature comparison, device metadata, and UDS definitions).

## Files

- `manuscript_values.json` is the authoritative, machine-readable manifest. It
  records manuscript labels, public-repository artifact paths, full-precision
  values where available, manuscript display strings, rounding rules, figure
  structure, and known provenance mismatches. The submitted PDF reviewed on
  2026-09-14 is identified by title and SHA-256 in `generated_from.submitted_pdf_review`;
  the original 2026-08-29 numerical snapshot remains recorded separately.
- `checksums.sha256` records the deterministic single-column PDF render
  snapshot. This typography revision replaces the earlier two-column hashes;
  numerical golden values and panel/data contracts are unchanged.

Run the checksum check from the repository root:

```bash
shasum -a 256 -c expected/checksums.sha256
```

The two enforced PDF references are single-page vector assets:

| Manuscript label | Artifact | SHA-256 validation | Media box (pt) |
|---|---|---:|---:|
| `fig:resolution_scaling_combined` | `artifacts/figures/resolution_scaling_combined.pdf` | exact | 237.3643325718 × 280.8 |
| `fig:classification_fixed_n_224` | `artifacts/figures/classification_fixed_n_224.pdf` | exact | 237.3643325718 × 288.0 |

Both PDFs are 83.737 mm wide, with 6 pt ticks/legends, 7 pt axis labels,
7.5 pt model titles, and 6.5 pt panel labels. Math superscripts/subscripts
use the usual smaller size. Include at `\columnwidth` in a single `figure`.
The previous PDF hashes are retained as `previous_two_column_sha256` in the
JSON manifest for provenance.

The historical visual comparison and typography metrics are preserved in
[`typography_review/`](typography_review/), outside the generated artifact tree.

## Why three figure hashes are not enforced

The activation speedup, activation accuracy, and detection radar analyses have
traceable input/output data and reconstructed publication renderers. They
reproduce the manuscript filename, plotted values, structure, and pixel
dimensions, but not the publication PNGs byte-for-byte because the historical
final renderer source was absent:

- the two activation outputs are generated at 2261×2355 and 2262×2356;
- the radar is generated as `combined_radar_chart_log10_single_column.png` at
  4320×2423, with missing measurements retained as NA in plot data and mapped
  to the radial origin only for rendering.

For these figures, the JSON manifest therefore uses
`structural_golden_source`. Validation should compare panel count, category
sets, metric definitions, and exported plot data. The recorded PNG hashes and
dimensions are informational references to the manuscript snapshot, not
pass/fail checks. They are intentionally absent from `checksums.sha256`.

## Table comparison

Generated CSVs should be parsed rather than compared byte-for-byte. Compare
numeric values to the `full` fields using an absolute tolerance of `1e-9`, then
apply the table-specific `display_rounding` rule and compare the resulting
strings with `display` fields. Integer case counts are exact. The
scenario-dependence CSV is intentionally display-ready at one decimal; its
full-precision medians are checked in `scenario_common_set_audit.json`.

The intended display-ready table schemas are:

| Label | Artifact columns |
|---|---|
| `tab:case_breakdown_67` | `Accelerator,C1,C2,C3,C4` |
| `tab:scenario_dependence` | `Accelerator,SingleStreamSpeedup,OfflineSpeedup` |
| `tab:uds_winner_summary` | `Profile,Input,BaseWinner,BaseScore,BaseWeights,ExtendedWinner,ExtendedScore,ExtendedWeights` |
| `tab:uds_subscores_summary` | `Device,S1,S2,S3,S4,S5,S6,S7,S8` |
| `tab:det_case_summary` | `Device,S1,S2,S4,S5,S6,C1,C2,C3,C4` |

## Known manuscript mismatch

`tab:scenario_dependence` (Table 5 in the submitted PDF) reproduces a strict
56-model common set: each model has matched Single-Stream and Offline
measurements for the Apple M4 CPU reference and all six non-CPU targets.
Section 4.2.2 on page 9 introduces the results using the 67-model suite without
identifying this subset. The current caption no longer states 67, but it does
not identify the 56-model population either. The manuscript discussion and
caption should name the common set. Numerical values are unchanged.

This directory contains no raw benchmark records, account information, host
paths, or other personal data.
