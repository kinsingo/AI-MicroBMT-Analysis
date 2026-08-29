# Classification fixed-N publication Figure audit

## Source audit

- `classification_s6_workload.csv`: 84 scored cells; SHA-256 `50970784eb506c7607710da757d0cfc14e24a09bdb602a296ea748f1663e44d8`.
- Matrix: 7 deployment stacks × 3 models × 4 measured fixed-N levels at 224×224; no missing or duplicate cell.
- For every device/model, Q(1) and Offline throughput are invariant across the four source rows.
- `G(N)=Q(N)/Q(1)` was independently recomputed and matches the stored value.
- The expanded plotting table contains 126 endpoints: N=1, N=2/3/4/8, and one disconnected Offline point for every device/model.

## Style and rendering audit

- Device order, exact publication names, colors, and markers match `analysis_config.py` and the S3 resolution Figure.
- Panels (a)–(c) show G(N); panels (d)–(f) show raw aggregate throughput on a shared log scale.
- Offline is separated by a vertical dashed line and is not connected to N=8.
- The PDF contains no raster image XObject, embeds a TrueType font, and contains no Type-3 font.
- The PNG is 2122×1390 pixels and was exported at 300 dpi.

## Output provenance

- `classification_fixed_n_224_plot_data.csv`: SHA-256 `ac074bb6e6efa4bff31ce9576628bd6dd6f0d77d0665a9139ef98ff5d6eee714`.
- `classification_fixed_n_224.pdf`: SHA-256 `bc1921aeede06650b9997e82054b2e783a87b455ccd529dad8c4ead45af40174`.
- `classification_fixed_n_224.png`: SHA-256 `7f38132c62524d7ae1112b97e2c72d342042d48a837032c706beba9a48bd81b0`.
- Script: `fixed_n_figure.py`; SHA-256 `e674dd0ed177fb98f799f98a8844b9be44c7ef0b8fe8d903e3c1e9f7ade372f3`.
- Python `3.14.2`; matplotlib `3.11.1`; pandas `3.0.5`; numpy `2.4.6`.
