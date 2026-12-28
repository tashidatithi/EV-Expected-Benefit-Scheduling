# Residential EV charging under uncertain departures

This package accompanies *Expected-Benefit Scheduling for Residential Electric Vehicle Charging Under Uncertain Departure Times and Shared Power Constraints*. Release **1.0.0** includes a notebook with cleared outputs, an equivalent Python script and the study’s aggregate results. The analysis replays historical sessions against recorded-energy proxy targets known at plug-in. Neither actual requested energy nor measured feeder capacities were available.

## Check the included results

Run the commands below in the repository root in a clean environment. The archived results were produced with Python 3.13.18 and the versions listed in requirements.txt. For Python 3.12, substitute requirements-py312.txt in the first command. The second environment was tested with Python 3.12.16.

```shell
python -m pip install -r requirements.txt
python verify_results.py
```

This checks the included results without downloading data. It verifies cohort counts, peak power, selected policy and history comparisons, horizon contrasts and ranks, site-level sign flips and the hindsight lower bounds. Keep Python assertions enabled. To check a new full run, give the checker the path of its extracted output directory as the first argument.

## Reproduce the paper from source data

Place these original files in the working directory, keeping their filenames. The analysis uses two public data releases by Åse Lekang Sørensen, both under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

1. [Mendeley Data, v1, 2021](https://doi.org/10.17632/jbks2rcwyj.1) — download the complete archive as `jbks2rcwyj-1.zip`. Keep the ZIP intact.
2. [Zenodo, v2, 2024](https://doi.org/10.5281/zenodo.13896176) — download `Dataset1_charging_reports.csv`.

The raw files are omitted. See `results/run_metadata.json` for the SHA-256 values of the inputs used for this revision. A fresh download of an archive can have different ZIP metadata. Check the contents and release version before interpreting a difference.

```shell
python run_study.py
```

Alternatively, open `EV_Charging_Experiments_Fixed.ipynb` in Jupyter or Colab with the corresponding dependencies and run all cells from the top. In Colab, upload both files when prompted. With only the ZIP, the notebook attempts to retrieve the CSV from Zenodo. Leave MODE at "raw" with RUN_EXTRAS and RUN_BENCHMARK enabled. Allow several minutes on CPU. Each run writes an EV_revision_ directory with a UTC timestamp and a matching ZIP. Copy the output ZIP out of an ephemeral notebook environment before the session ends.

The optional "archives" mode uses the authors' previous Stage 5 and 6 result ZIPs, with optional Stage 3, 4, 7 and 8 archives. It cross-checks previously reported summaries. New simulations and the linear programme require raw mode. The archive files are unnecessary for the default workflow.

To compare a new run with all 31 shipped CSV files, use the following command from the repository root. Replace RUN_DIRECTORY with the new timestamped directory name.

    python verify_results.py RUN_DIRECTORY

The checker compares the tables at an absolute tolerance of 1e-7. The input hashes and software versions appear in results/run_metadata.json. PDF bytes can differ with plotting library versions.

## Where to find the results

| Manuscript item | Source in results/ | Interpretation |
| --- | --- | --- |
| Table 1 | Literature in the manuscript | Method comparison |
| Table 2, Sections 3 and 4.1 | source_audit.csv, coverage.csv, development_coverage.csv, development_summary.csv, development_weight_tuning.csv | Site exclusions, chronological splits and development tuning |
| Table 3 | all_policies.csv, all_policies_by_site.csv | Use the six named primary policies. The files also contain variants. external_summary.csv covers the original four. |
| Table 4 and Figure 3 | paired_site_inference.csv | Filter policy to Expected benefit. Differences equal policy minus reference. Lower values favour the policy. |
| Figure 4 | site_differences.csv, leave_one_site_out.csv | Site influence for the original comparison |
| Figure 5 | sensitivity.csv | Four power limits crossed with three target levels |
| Table 5 | delay_horizons.csv, development_horizons.csv | Each horizon competes with the same five alternatives. Rank one is best. |
| Table 6 | ablation_summary.csv, history_variants.csv, all_policies.csv | Variant minus the 60-minute rule. exploratory_differences.csv also uses alternative minus full scheduler. |
| Table 7 | benchmark_summary.csv, gap_summary.csv, hindsight_site_bounds.csv | Expanded cohort includes unfinished requests at the cutoff. |

Use full precision for contrasts before rounding. The paired bootstrap resamples 11 sites with replacement 4,000 times using seed 42. The pooled estimate weights arrivals equally. The exact sign-flip calculation uses the equally weighted site mean. Treat the additional policies, history variants and delay horizons as exploratory. The original 60-minute delay remains the primary specification.

## Code map

- Section 1 defines and tests the scheduler. Sections 2–4 load the data, audit overlap, tune the development rule and run the original comparisons.
- Sections 5–7 check earlier reported values, resample sites, analyse influence and draw the original plots. 
- Section 8 solves the hindsight linear programme. Section 9 adds Dynamic EED, estimated least laxity and five delay horizons. Section 10 varies the estimation of historical probabilities.
- Sections 11–12 compute ranks, confidence intervals and sign flips, update Figure 3 with the new comparators and export the full results.
- Run `python study_design.py` to generate the study diagram for Figure 1. Figure 2 is a conceptual illustration in the separate LaTeX package. Figures 3–5 appear in the figures directory of each complete run.

## Attribution and reuse

Cite the version of this software you ran and the two original data releases listed above. See CITATION.cff for the software authors and version. Any software licence in this repository applies to the code. The original datasets retain their own terms. The CSVs and plots in results/ summarise transformed data from the two releases. The analysis excludes the shared location, splits records chronologically and simulates alternative schedules. The repository omits the raw data and individual driver identifiers.

The authors used OpenAI’s ChatGPT for assistance with code review, simulation and statistical programming, running analyses and figure preparation.
