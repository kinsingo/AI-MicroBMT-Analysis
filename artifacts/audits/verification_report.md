# AI-MicroBMT artifact verification

Overall status: **PASS**

- Input manifest: 38 files / 2608 rows PASS
- fig:activation_speedup: structural/dimension PASS (2261x2355)
- fig:activation_accuracy: structural/dimension PASS (2262x2356)
- fig:resolution_scaling_combined: exact SHA-256 PASS
- fig:classification_fixed_n_224: exact SHA-256 PASS
- fig:combined_radar_chart_log10: structural/dimension PASS (4320x2423)
- tab:case_breakdown_67: values PASS
- tab:scenario_dependence: 56-model values and mismatch disclosure PASS
- tab:uds_winner_summary: winners, scores, and weights PASS
- tab:uds_subscores_summary: S1--S8 and N/A policy PASS
- tab:det_case_summary: components and cases PASS
- Public-tree safety scan: 150 files, 0 findings PASS

## Declared manuscript issue

The scenario-dependence values are reproduced from the 56-model strict common set. The current manuscript caption says 67 models and must be corrected before release.
