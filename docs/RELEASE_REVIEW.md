# Reproduction review

The common gate admits 300 of 402 classification deployments. Of the 56 classification models measured on all six stacks in both Single-Stream and Offline, 31 pass the gate on every stack. Detection has 17 jointly measured and 11 jointly feasible models. The common fixed-N scores use three classification models and four detection models. Conditional scores use the full fixed-N suite for each task. [Feasibility counts](../artifacts/revision/tables/case_breakdown_67.csv) · [Scenario comparison](../artifacts/revision/tables/scenario_dependence.csv)

For S6, divide the mean Offline throughput across the common models by each stack's vendor-reported peak TOPS. Normalize these ratios by the highest value in the task. Apple supplies the classification reference of 69.959808 images/s/TOPS and ARIES the detection reference of 5.321972 images/s/TOPS. The hardware metadata records vendor precision and sparsity conditions. The component files identify the reference device, denominator, raw ratio and any capping applied to conditional scores. [Classification](../artifacts/revision/uds/component_scores.csv) · [Detection](../artifacts/revision/uds/detection_component_scores.csv)

## Classification decisions

| Priority | Selected stack | Margin over runner-up | First after a single weight change |
|---|---|---:|---:|
| Accuracy | Mobilint-ARIES | 0.0014 | 7/12 |
| Latency | Apple M4 ANE | 0.0442 | 12/12 |
| Throughput | Apple M4 ANE | 0.0072 | 9/12 |
| Concurrency | Mobilint-ARIES | 0.0377 | 12/12 |

The baseline winner retained first place in 40 of 48 single-weight comparisons and 98 of 104 comparisons under alternative feasibility thresholds. Excluding each stack in turn and recomputing the shared models and normalization bounds gives 24 comparisons. In four cases, the excluded stack was the baseline winner. It remained first in 17 of the other 20 cases. [Decisions](../artifacts/revision/tables/classification_profile_decisions.csv) · [Sensitivity](../artifacts/revision/uds/sensitivity.csv)

The [post hoc analysis](../artifacts/revision/uds/posthoc_profile_sensitivity.csv) holds S1–S4 at 10%, 10%, 20% and 10%. The three rows marked `canonical` give the results for the S5/S6 splits of 25/25, 30/20 and 35/15 percent. They select Apple M4 ANE, DeepX M1 and Mobilint-ARIES, respectively. Each split also has 12 single-weight perturbations, separate from the four declared profiles.

The packaged figures use the manuscript renderings. A fresh run may render fonts and spacing differently. Compare the [plot data](../artifacts/revision/audits/) and [quantitative checks](../expected/revision_contract.json) when reproducing the analysis.
