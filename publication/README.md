# Completed PHY4270 project archive

## Final deliverables

- [Final Report PDF](final-report/PHY4270_Final_Report.pdf)
- [Final Presentation PDF and cover preview](presentation/README.md)
- [Final file checksums](final-release.json)

The public report omits the student number and repairs an evidence hyperlink. The academic content matches the submitted report.

## Research evidence

The [report evidence index](report-evidence/README.md) maps the original report comparisons to figures, tables, plotting tools and verification roles.

The [Senior Project presentation](presentation/README.md) summarizes the research. The [December 2026 evidence update](research-update-2026-12-04/README.md) includes the 15-temperature scan, matched global-attention comparisons, and stepwise MH results on the 16 × 16 lattice. The [December manifest](december-2026-manifest.json) records file hashes for this release.

This catalog preserves the earlier public exports, including the package prepared on 2026-10-29 from analyses completed through 2026-10-21. Later report displays live in `report-evidence/`; they do not replace these historical files or turn distinct experimental stages into a single comparison.

## Shared-temperature and preceding studies

| Public files | Scope |
|---|---|
| [shared_nelson.csv](results/shared_nelson.csv), [JSON](results/shared_nelson.json), [efficiency](figures/shared_nelson_efficiency.png), [physics](figures/shared_nelson_physics.png) | Shared free/Nelson seed-11 pair, three training temperatures; includes recorded model costs |
| [multitemperature_efficiency.csv](results/multitemperature_efficiency.csv), [original display](figures/multitemperature_efficiency.png) | Same frozen pair, 12 finite temperatures, 4,096 candidates per arm on one 1,035-step full mesh |
| [mh_observables.csv](results/mh_observables.csv), [diagnostic JSON](results/mh_observables.json), [physics](figures/mh_observables.png) | Saved MH-chain energy, vortex density and radial susceptibility; both arms, adverse diagnostics and block-length sensitivity |
| [raw / MH comparison](figures/raw_mh_observables.png), [low-temperature detail](figures/mh_low_temperature.png) | Supplementary generator diagnostics; raw bias is retained |
| [path_steps_2000.csv](results/path_steps_2000.csv), [figure](figures/path_steps_2000.png) | 21 fixed-model generation-step settings, three earlier seeds, through `N=2000`; no retraining |
| [three_temperatures.csv](results/three_temperatures.csv), [figure](figures/three_temperatures.png) | Nine separately trained single-temperature models; not a three-seed Nelson replication |

The [October 4 × 4 study](../docs/public/progress.md) explains budgets, normalization and uncertainty. Complete-sampler physics uses MH-corrected records, including rejection repeats. Raw proposals characterize the generator. Higher acceptance or candidate-weight ESS/n does not establish a speedup.

## Original baseline and historical references

| Public files | Scope |
|---|---|
| [training_budget.csv](results/training_budget.csv), [JSON](results/training_budget.json), [figure](figures/training_budget.png) | 27 seed/budget/generation-step settings, including unfavorable outcomes and failed screening |
| [generation_steps.csv](results/generation_steps.csv), [JSON](results/generation_steps.json), [figure](figures/generation_steps.png) | Three 5,000-update models at 32/64/128 generation steps |
| [sticking_mechanism.json](results/sticking_mechanism.json), [figure](figures/sticking_mechanism.png) | Recorded 12,406-rejection case, replay checks and limits |
| [Wolff gallery](figures/reference_multitemperature.png), [statistics](figures/reference_statistics.png), [FM / Wolff comparison](figures/legacy_fm_wolff.png) | Historical **32 × 32** reference scan and supervised flow-matching baseline |

PDF copies remain where the original analyses generated them. See the [baseline guide](../docs/public/results.md) and [historical method guide](../docs/public/legacy.md) for context.

## Versions, integrity and reproduction

- [manifest.json](manifest.json) covers this historical curated package and an explicit implementation-file list. Figure copies and unchanged tables retain their bytes. CSV column removal and JSON field selection are marked as **derived public exports**, with source and output hashes.
- [report-evidence/manifest.json](report-evidence/manifest.json) separately fingerprints the later report files. Its [index](report-evidence/README.md#verification-and-reproduction) distinguishes hash checks, public-table redraws, saved-array replay and terminal-result verification.
- Use a Git commit permalink when citing a fixed version. New report layouts do not silently revise the measurements or the earlier export package. Packaging and hash verification do not recompute physical results.

From the repository root, check the historical curated package without the research archive:

```bash
python scripts/build_publication.py --check
```

With its pinned source summaries restored locally, `python scripts/build_publication.py --check-sources` also verifies source hashes and reproducible projections. `python scripts/build_publication.py` rebuilds that package and refuses to overwrite conflicting files; it does not build the later report additions.

The clone contains compact tables, selected displayed spin records and plotting tools. Full candidate banks, checkpoints, Wolff datasets and execution logs remain in the research archive. Original chain replay and full analysis regeneration require those omitted inputs and a compatible environment. Complete intermediate trajectories were not retained in the endpoint/weight archives. For new baseline experiments, use the [root instructions](../README.md#run-a-new-baseline).
