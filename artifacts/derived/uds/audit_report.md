# S1--S8 profile audit

## Input and mapping

- S6 uses MobileNetV2, ResNet-50, and ResNet-101 at the classification canonical input.
- Each S6 is the equal mean of capped parallel efficiency over 3 models x N={2,3,4,8} (12 cells per target).
- The 224x224 matrix is complete: 7 targets x 3 models x 4 fixed-N levels = 84 intended cells.
- All 84 cells have positive throughput, quality at least 15%, and pass the same-stack/same-model relative quality-drop tolerance of 4.0%; no zero penalty or NE case is present.
- S6 is calculated from raw Q(N) and Single-Stream latency, cross-checked against the long-form efficiency field, and independently matched to the shared S6 audit.
- Legacy peak-compute S6 is copied without numerical change to new S7.
- Legacy power S7 is copied without numerical change to new S8.
- The component report retains six accelerator candidates using measured S1--S6, including Apple M4 ANE; ANE S7/S8 remain N/A.
- Paired Base and Extended profiles both compare the same five candidates with defined S7 and S8. Apple's M4 announcement reports 38 TOPS without stating precision, and no cross-device-comparable vendor-rated ANE-only power value is available under the stated normalization rule.

## Classification S6 (224x224)

| Target | S6 |
|---|---:|
| Apple M4 ANE | 0.3026 |
| Apple M4 CPU | 0.6886 |
| DeepX M1 | 0.6213 |
| Hailo-8 | 0.5156 |
| Mobilint-ARIES | 0.6014 |
| Qualcomm QCS6490 | 0.2097 |
| RTX PRO 6000 Max-Q | 0.7582 |

## Paired decision profiles

All weights sum to 1.00 and no single weight exceeds 0.30. Every Extended vector applies the same mapping to its paired Base vector: 0.8 x (S1--S6) plus 0.10 for S7 and 0.10 for S8. Both columns use the same five-candidate cohort, so their paired comparison holds the candidate set fixed.

| Profile | Input | Base winner (runner-up; margin) | Extended winner (runner-up; margin) |
|---|---|---|---|
| Accuracy-first | Variable | Mobilint-ARIES 0.768 (DeepX M1 0.753; 0.016) | DeepX M1 0.802 (Mobilint-ARIES 0.744; 0.059) |
| Accuracy-first | Fixed | RTX PRO 6000 Max-Q 0.845 (Mobilint-ARIES 0.740; 0.105) | DeepX M1 0.731 (Mobilint-ARIES 0.721; 0.011) |
| Latency-first | Variable | Mobilint-ARIES 0.686 (RTX PRO 6000 Max-Q 0.653; 0.032) | DeepX M1 0.716 (Mobilint-ARIES 0.678; 0.038) |
| Latency-first | Fixed | RTX PRO 6000 Max-Q 0.787 (Mobilint-ARIES 0.704; 0.082) | Mobilint-ARIES 0.693 (DeepX M1 0.687; 0.005) |
| Throughput-first | Variable | Mobilint-ARIES 0.692 (RTX PRO 6000 Max-Q 0.662; 0.030) | DeepX M1 0.716 (Mobilint-ARIES 0.683; 0.033) |
| Throughput-first | Fixed | RTX PRO 6000 Max-Q 0.796 (Mobilint-ARIES 0.711; 0.085) | Mobilint-ARIES 0.698 (DeepX M1 0.688; 0.010) |
| Concurrency-first | Variable | RTX PRO 6000 Max-Q 0.697 (Mobilint-ARIES 0.684; 0.013) | DeepX M1 0.724 (Mobilint-ARIES 0.676; 0.048) |
| Concurrency-first | Fixed | RTX PRO 6000 Max-Q 0.807 (Mobilint-ARIES 0.716; 0.091) | Mobilint-ARIES 0.702 (DeepX M1 0.694; 0.007) |

These weights are declared from deployment priorities and a uniform Base-to-Extended mapping; they are not selected independently for a desired winner.

## Local weight sensitivity

For every active component, its baseline weight is changed by -20% and +20%, then all weights are renormalized.

- Winner retained: 202/208 (97.1%).
- Exact top-two set retained: 203/208 (97.6%).
- Base (five candidates): winner 87/88, exact top-two 83/88; Extended (five candidates): winner 115/120, exact top-two 120/120.

## Feasibility-threshold sensitivity

S1, S2, S4, S5, S7, and S8 are evaluated for tau_acc={2,4,6}%, theta={0.8,1.0,1.2}, and A_min={10,15,20}. S3 remains resolution-only, and S6 remains fixed because its same-stack quality rule is unchanged. The canonical point is excluded from the retention denominator.

- Winner retained: 380/416 (91.3%).
- Exact top-two set retained: 404/416 (97.1%).
- Winner changes across the declared profiles: 36; exact top-two-set changes: 12.
- Base (five candidates): winner 199/208, exact top-two 196/208; Extended (five candidates): winner 181/208, exact top-two 208/208.
- A_min={10,15,20} does not change the feasible set for these logged outcomes; the reported counts are grid evaluations, not statistically independent trials.
- The canonical component path agrees with the independently generated component inputs within 2e-8.

## Bounded-grid audit

An exhaustive 0.05 weight grid (sum=1, each weight <=0.30) over the five-candidate extended-component matrix was used only as an audit against forcing a desired winner.

- Hailo-8 wins 28/315918 grid points, with a maximum margin of 0.0074; this narrow boundary is not robust enough for a headline profile.
- Qualcomm QCS6490 wins 0 grid points. It is component-wise dominated by DeepX M1 in this specific matrix: True.
- Therefore the profile examples do not manipulate weights to manufacture one winner per device.

## Interpretation cautions

- S6 is subset-conditioned; scores using another model set must not be compared as if they used the same diagnostic.
- S7 mixes precision-appropriate vendor peak figures (RTX FP32 versus NPU INT8) and is only an explicitly qualified diagnostic.
- S8 uses the existing vendor/TDP or board-limit metadata rather than direct task-energy measurement.
- The profile candidate set and software stacks must be reported with the score; none of these rows is a universal hardware leaderboard.
