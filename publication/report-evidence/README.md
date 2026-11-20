# Report evidence index

This evidence index accompanies the undergraduate Senior Project Report and covers the **4 × 4** shared free/Nelson results and selected **16 × 16** scaling checks. These paired comparisons use training seed 11. The [method](../../docs/public/method.md) explains the algorithm. The [historical export catalog](../README.md) preserves the preceding studies.

## Main comparison on 4 × 4

| Evidence files | Role and interpretation |
|---|---|
| [Three-temperature table](../results/shared_nelson.csv), [costs and reference summaries](../results/shared_nelson.json) | Original shared-model evaluation at the three training temperatures; distinct from the later frozen-model scan |
| [Twelve-temperature table](../results/multitemperature_efficiency.csv), [ascending efficiency figure](figures/l4_efficiency_ascending.pdf), [plotting tool](tools/plot_l4_efficiency_ascending.py) | Full table has 12 finite temperatures. The report display uses the ten saved points from `0.87` to `2.0`, with a low-temperature inset. |
| [Post-MH table](../results/mh_observables.csv), [estimates and diagnostics](../results/mh_observables.json), [ascending physics figure](figures/l4_physics_ascending.png) | Energy per bond, vortex density and radial susceptibility versus same-size Wolff references; pointwise 95% block-bootstrap intervals. JSON retains both arms, warnings and block-length sensitivity. |
| [Seven-temperature gallery](figures/l4_nelson_wolff_seven_temperature_gallery.pdf), [displayed spin records](l4_gallery_records.json), [plotting tool](tools/plot_seven_temperature_gallery.py) | 28 saved configurations selected with a fixed seed from the first two chains of each sampler; angles in radians, row-column order. The estimates use the full saved record sets. |
| [Seven-temperature means figure](figures/l4_nelson_wolff_seven_temperature_means.pdf), [configuration dispersion](l4_configuration_dispersion.csv), [plotting tool](tools/plot_seven_temperature_means.py) | Mean vortex-pair count and energy per bond, with uncertainty intervals and Nelson–Wolff differences. CSV standard deviations describe variation across configurations. The plotted intervals describe uncertainty in the mean. |
| [Raw / MH / Wolff figure](../figures/raw_mh_observables.png), [low-temperature detail](../figures/mh_low_temperature.png) | Supplementary checks of generator bias and the MH-corrected sampler; raw remains distinct from the complete algorithm's output |

The frozen scan uses **4,096 candidates** and **4 × 895 = 3,580 retained MH records** per model and finite temperature. Retained records include rejection repeats. Wolff contributes **16,384 records** per temperature. Temperatures share path prefixes from the same frozen models. Candidate-weight ESS/n measures weight concentration, and observable-chain ESS estimates effective information from the retained chain. Full equilibration and BKT scaling remain open.

## Scaling and rejection diagnostics on 16 × 16

| Evidence files | Role and verification scope |
|---|---|
| [Initial scaling table](l16_initial_33288.csv) | Six shared-model settings at the three training temperatures, with physical estimates, budgets and all recorded screening warnings |
| [Follow-up comparison table](l16_followups.csv) | Focused Nelson training-grid comparison at `T=0.92` and separate legacy controls at `T=1.0`; each row labels saved-array replay or terminal-result verification |
| [Nelson training-grid figure (Figure 10)](figures/l16_nelson_grid.pdf), [plotting tool](tools/plot_l16_nelson_grid.py) | Two audited rows compare 32 and 256 training steps, both evaluated with 512 generation steps. Acceptance improves from 4.50% to 10.11%. Physical validation remains open. |
| [Legacy weight-tail table](l16_legacy_weight_tail.csv) | Candidate-bank log-weight sample variance (`ddof=1`), maximum/top-ten normalized weight shares, importance ESS, acceptance counts and longest rejection runs for 38799 versus 39662. The observed sample variance decreases and the largest weight shares increase. |
| [Legacy rejection episodes](l16_legacy_rejection_episodes.csv), [replay figure](figures/l16_rejections.pdf) | Selected `T=1.0` episodes, including 736 consecutive rejections reproduced using saved candidate weights and decision uniforms; read beside the weight-tail table |

The focused Nelson and legacy comparisons differ in method and temperature. The legacy controls share an original three-layer baseline. Run 39982's ESS fraction retains terminal-summary precision. The table distinguishes verified terminal readbacks from saved-array replay. Reliable equilibrium sampling at this size remains open.

The [older Wolff gallery](../figures/reference_multitemperature.png) and [statistics](../figures/reference_statistics.png) describe a separate **32 × 32** reference scan. The sampler comparisons above use separate, size-matched Wolff records.

## Verification and reproduction

| Check or material | What it establishes |
|---|---|
| [This directory's manifest](manifest.json) | SHA-256 fingerprints of the selected public files; file integrity, not a fresh scientific audit |
| Public CSV/JSON and plotting tools above | Numerical inputs and code for selected figure redraws; drawing a figure does not rerun training or sampling |
| Saved-array replay labels | Historical replay of MH decisions and retained states from candidate weights and uniforms; not independent reconstruction of all transition densities from full saved trajectories |
| Terminal-result labels | Checked returned summaries and arithmetic; raw-array replay was not available for those rows |
| Research archive, kept outside Git | Full candidate/chain banks, checkpoints and execution logs required for historical replay and full analysis regeneration |

The [parent publication manifest](../manifest.json) covers the earlier curated exports, including the underlying 4 × 4 numerical summaries. `python scripts/build_publication.py --check` checks that package; it does not check this separate report-evidence manifest. Synthetic tests validate software behavior, not physical equilibration.

To redraw the figures with published tools, install the project requirements and Matplotlib, then run from the repository root:

```bash
python publication/report-evidence/tools/plot_l4_efficiency_ascending.py
python publication/report-evidence/tools/plot_seven_temperature_gallery.py
python publication/report-evidence/tools/plot_seven_temperature_means.py
python publication/report-evidence/tools/plot_l16_nelson_grid.py
```

These tools use the public tables or selected spin records. They do not provide a clean-clone replay of the omitted full historical sample banks. The ascending physics and rejection figures are supplied artifacts; no redraw tool for them is included here. For a stable citation, use this index and its files at a fixed Git commit.
