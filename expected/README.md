# Manuscript golden references

This directory records the expected outputs for the five data-derived figures
and five data-derived tables in the final compile-target JPDC manuscript. It
does not cover the three conceptual figures or the three manually authored
tables (literature comparison, device metadata, and UDS definitions).

## Files

- `manuscript_values.json` is the authoritative, machine-readable manifest. It
  records manuscript labels, public-repository artifact paths, full-precision
  values where available, manuscript display strings, rounding rules, figure
  structure, and known provenance mismatches.
- `checksums.sha256` contains only assets for which the current source output
  and manuscript asset are byte-identical.

Run the checksum check from the repository root:

```bash
shasum -a 256 -c expected/checksums.sha256
```

The two enforced PDF references are single-page vector assets:

| Manuscript label | Artifact | SHA-256 validation | Media box (pt) |
|---|---|---:|---:|
| `fig:resolution_scaling_combined` | `artifacts/figures/resolution_scaling_combined.pdf` | exact | 518.2905123965 × 333.65 |
| `fig:classification_fixed_n_224` | `artifacts/figures/classification_fixed_n_224.pdf` | exact | 509.4380066888 × 333.95 |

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

`tab:scenario_dependence` is the one unresolved semantic discrepancy. Its
displayed values exactly match a strict 56-model common set: every included
model has matched Single-Stream and Offline measurements for the Apple M4 CPU
reference and all six non-CPU targets. The manuscript caption currently says
“over 67 models.” The values must not be described as 67-model medians unless
the computation and table are changed accordingly.

This directory contains no raw benchmark records, account information, host
paths, or other personal data.
