# Submitted-paper and public-artifact review

Reviewed on 2026-09-14 against the author's submitted `MicroBMT.pdf` (15 pages),
the public JPDC repository, and the earlier PACT preparation repository.

## Repository and manuscript identity

The submitted PDF cites **https://github.com/kinsingo/AI-MicroBMT-Analysis** on
pages 2 and 14. That public repository uses `main` as its default branch. Its
review starting point was commit `82d05e8af81b71abec3fb75528c065e2f989df89`.
The PACT preparation reference is
[`kinsingo/AI-MicroBMT` at `910d653a3b03fb6ec2ba12108dc371d28c84b7ea`](https://github.com/kinsingo/AI-MicroBMT/tree/910d653a3b03fb6ec2ba12108dc371d28c84b7ea).

The submitted title is **Deployment-Aware Benchmarking of Commercial Edge AI
Accelerator Stacks**. AI-MicroBMT remains the framework name. The title and author
order in [CITATION.cff](../CITATION.cff) now match page 1. The citation identifies
a submitted manuscript, with no assigned DOI or claim of journal publication.
The reviewed PDF's SHA-256 is
`5792b0577f880532cc5c6ef5fca61e962d65458e4c2c9ea7847eeeb2416118b0`;
this identifier is also recorded in
[the golden manifest](../expected/manuscript_values.json). The PDF itself is not
redistributed by this repository.

## Numerical coverage and record counts

The artifact reproduces the five data-derived figures and five data-derived
tables. The remaining figures and tables are conceptual or manually curated.

| Submitted PDF | Repository result |
|---|---|
| Figure 4 | Activation Single-Stream speedup |
| Figure 5 | Activation relative quality loss |
| Figure 6 | Resolution scaling and Offline/Single-Stream gain |
| Figure 7 | Classification fixed-N growth and throughput |
| Figure 8 | Detection Single-Stream/Offline throughput radar |
| Table 4 | Classification C1–C4 outcomes over 67 intended models |
| Table 5 | Scenario medians over the 56-model strict common set |
| Table 6 | Detection components and C1–C4 outcomes |
| Table 7 | Classification S1–S8 components and N/A entries |
| Table 8 | Profile-conditioned UDS winners, scores, and weights |

The five reproduced tables agree with the submitted PDF's displayed values.
The figure checks enforce the plotted data and declared rendering contracts;
they do not establish byte identity with the complete submitted PDF.

| Measurement group | Retained rows | Rows counted in the paper |
|---|---:|---:|
| Classification base/activation, two scenarios | 910 | 910 |
| Classification resolution, two scenarios | 1,092 | 1,092 |
| Classification fixed-N | 252 | 84 at 224×224 |
| Detection base, two scenarios | 234 | 234 |
| Detection fixed-N | 120 | 120 |
| Total | **2,608** | **2,440** |

The extra 168 rows are classification fixed-N measurements at 112 and 448.
They remain available as logged provenance; the canonical classification S6
uses 224. The 38 compact measurement files and their hashes are unchanged.

## Improvements included in this revision

- Added the [JPDC evaluation guide](EVALUATION_GUIDE.md), adapting the earlier
  acquisition workflow with the submitted datasets, warmups, scenario semantics,
  quality gates, field mappings, and campaign provenance requirements.
- Added [version-pinned deployment references](DEPLOYMENT_REFERENCES.md), with
  documented dependency, version, coverage, and redistribution limits. The old
  converter is not imported: it lacks detection/N fields and sends non-Single-
  Stream records to Offline output.
- Corrected the manuscript title, author order, repository identity, and the
  description of the Table 5 population ambiguity.
- Retained the existing single-column Figure 6/7 refinements and numerical
  golden results. Historical typography review snapshots now live in
  [expected/typography_review](../expected/typography_review/) and survive a
  clean regeneration.
- Fixed stale validation status: a failed verification writes FAIL; a new
  reproduction invalidates previous run/verification reports. Unsupported
  figure-validation modes are rejected instead of passing silently.
- Added regression checks and a CI matrix for Ubuntu Python 3.11/3.14 and
  macOS Python 3.14. Exact PDF SHA-256 contracts remain enforced.

## Remaining manuscript and execution-provenance limits

**Table 5 population.** Section 4.2.2, page 9 discusses the 67-model suite just
before presenting medians actually computed over 56 models. The current caption
does not state 67, but also does not identify the subset. The repository's
membership lists and audit make the denominator explicit. Suggested manuscript
wording is:

> Median classification speedup relative to Apple M4 CPU over the strict common
> set of 56 models with matched Single-Stream and Offline measurements on the
> CPU reference and all six non-CPU targets.

Use that population in the associated discussion as well. No missing deployment
is converted into a fabricated zero-valued measurement to obtain these medians.

**Hardware execution.** The public artifact supports reproducible analysis of
the logged results. It does not contain a complete, versioned execution snapshot
for every JPDC classification, detection, and fixed-N measurement. Source-model
and compiled-artifact hashes, calibration/query membership, per-run stack
options, and the proprietary/external HAL and SDK packages are not recoverable
from the compact CSVs. Historical examples cannot fill those gaps by inference.
Hardware runs and authenticated application downloads were not executed in this
review. The deployment reference document records the concrete source findings.

The Data availability statement on page 14 currently mentions deployment
scripts and measurement manifests without distinguishing their scope. Until a
complete historical execution snapshot is supplied, wording consistent with
the available public material would be:

> Analysis code, compact measurement CSVs, and file-level provenance manifests
> are available at https://github.com/kinsingo/AI-MicroBMT-Analysis. The repository
> includes a data-collection guide and links to historical backend integration
> examples. Hardware execution additionally requires the AI-BMT distribution,
> models, datasets, vendor toolchains, and campaign-specific deployment records.
> The platform is available at https://www.ai-bmt.com.

**Reuse terms.** The existing code and data terms retain all rights reserved.
The repository is publicly viewable, but it does not yet carry an approved
open-source/open-data license. External vendor code and packages are not
relicensed by this artifact.

## Validation evidence

Run the [quick start](../README.md#quick-start) from a clean checkout. The
[generated verification report](../artifacts/audits/verification_report.md)
records input integrity, five figure contracts, five table contracts, missing-
value policies, and the public-tree scan. The analysis run manifest records
software versions and output hashes. GitHub Actions records the status for
each tested operating system and Python version on the pushed commit.

Local review passed clean regeneration, all manuscript checks, both exact PDF
hashes, and 15 tests, including deliberately corrupted-input failure cases.
These checks establish analysis consistency; they do not certify the missing
historical hardware execution environment or resolve the manuscript wording.
