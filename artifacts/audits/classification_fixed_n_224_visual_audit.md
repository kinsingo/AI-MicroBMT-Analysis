# Classification fixed-N publication Figure audit

## Source audit

- `classification_s6_workload.csv`: 84 scored cells; SHA-256 `50970784eb506c7607710da757d0cfc14e24a09bdb602a296ea748f1663e44d8`.
- Matrix: 7 deployment stacks × 3 models × 4 measured fixed-N levels at 224×224; no missing or duplicate cell.
- For every device/model, Q(1) and Offline throughput are invariant across the four source rows.
- `G(N)=Q(N)/Q(1)` was independently recomputed and matches the stored value.
- The expanded plotting table contains 126 endpoints: N=1, N=2/3/4/8, and one disconnected Offline point for every device/model.

## Style and rendering audit

- Exact publication names, colors, and markers match `config.py` and the S3 resolution Figure.
- Panels (a)–(c) show G(N); panels (d)–(f) show raw aggregate throughput on a shared log scale.
- Offline is separated by a vertical dashed line and is not connected to N=8.
- The fixed PDF canvas is 83.737 mm wide, matching the CAS manuscript column; no tight bounding-box resize is applied.
- At column width, tick labels, the three-column device legend, and footer are 6 pt; axis labels are 7 pt, model titles 7.5 pt, and panel labels 6.5 pt.
- Tighter margins and spacing make each graph panel about 9% wider and 16% taller than the initial single-column typography revision, with the same PDF canvas.
- A shared x-axis label and wrapped y-axis labels reserve space for six panels; the footer preserves the ideal-growth and disconnected-Offline explanations.
- Curve and marker sizes are reduced with the canvas so their printed weight stays close to the previous figure after column-width scaling.
- The PDF contains no raster image XObject, embeds a TrueType font, and contains no Type-3 font.
- The PNG is 989×1200 pixels and was exported at 300 dpi.

## Output provenance

- `classification_fixed_n_224_plot_data.csv`: SHA-256 `ac074bb6e6efa4bff31ce9576628bd6dd6f0d77d0665a9139ef98ff5d6eee714`.
- `classification_fixed_n_224.pdf`: SHA-256 `e2a6203ab95d6c2214f7e104cdd70cba25873de300e12b3a0481ccf035dd050e`.
- `classification_fixed_n_224.png`: SHA-256 `e3c299132fbfe468b6466c2db5c7e4f70bad3ff12b84a08aacd87524d23b30b6`.
- Script: `fixed_n_figure.py`; SHA-256 `bf1199a3193ab16c69614bcb2807be6ea8edb5b914f5e30e34ed4b58e1b8054c`.
- Python `3.14.2`; matplotlib `3.11.1`; pandas `3.0.5`; numpy `2.4.6`.
