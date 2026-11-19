# Evaluation settings and data provenance

This index accompanies the undergraduate Senior Project Report. The files cover the frozen `4 × 4` Nelson and free evaluation, the matched Wolff references, and selected `16 × 16` scaling diagnostics. Training seed 11 applies to these paired comparisons. Run tables document finite evaluations and should be read alongside the [method](../../docs/public/method.md).

## Shared-temperature 4 × 4 evaluation

| Evidence | Contents |
|---|---|
| [Three-temperature comparison](../results/shared_nelson.csv) | Shared Nelson and free model summaries at the three training temperatures |
| [Twelve-temperature efficiency table](../results/multitemperature_efficiency.csv) and [ascending display](figures/l4_efficiency_ascending.pdf) | Actual retained MH acceptance and candidate importance ESS per candidate. The display focuses on the ten saved temperatures from `0.87` to `2.0`. |
| [Post-MH estimates](../results/mh_observables.json) and [ascending display](figures/l4_physics_ascending.png) | Saved Nelson and same-size Wolff observables with pointwise block-bootstrap intervals |
| [Gallery](figures/l4_nelson_wolff_seven_temperature_gallery.pdf) and [displayed spin records](l4_gallery_records.json) | Twenty-eight saved configurations, selected by fixed seed from the first two chains of each sampler at the seven figure temperatures. Angles are in radians and stored in row-column order. |
| [Seven-temperature means](figures/l4_nelson_wolff_seven_temperature_means.pdf) and [configuration dispersion](l4_configuration_dispersion.csv) | Vortex-pair counts and energy per bond. Plot intervals describe uncertainty in each mean. CSV standard deviations describe variation across individual configurations. |

The frozen comparison has 4,096 candidates and 3,580 retained MH records per model and temperature. Retained records include rejection repeats. Wolff contributes 16,384 records per temperature. The selected gallery records illustrate individual spin fields. The estimates use the full retained record sets.

## 16 × 16 scaling checks

| Evidence | Contents |
|---|---|
| [Initial scaling evaluation](l16_initial_33288.csv) | Six shared-model settings with observables, budgets, and all recorded screen warnings |
| [Follow-up controls](l16_followups.csv) | Focused Nelson training-grid comparison at `T = 0.92` and the separate legacy series at `T = 1.0`. Each row states its verification scope. |
| [Rejection episodes](l16_legacy_rejection_episodes.csv) and [replay figure](figures/l16_rejections.pdf) | Selected runs at `T = 1.0`, including the 736-attempt episode reproduced by replaying saved candidate weights and decision uniforms |

The focused Nelson comparison and the legacy controls use different methods and temperatures. The original three-layer baseline is shared across the legacy controls. For the eight-layer run 39982, the published ESS fraction retains the precision of the terminal summary. Saved-array replay was available for the rows marked as such. Terminal-result rows represent the verified readbacks and have a narrower verification scope. The larger-lattice results support the measured finite-run limitations reported in the study.

The [historical Wolff gallery](../figures/reference_multitemperature.png) and [historical statistics](../figures/reference_statistics.png) show a separate `32 × 32` reference scan. The [artifact manifest](manifest.json) records SHA-256 fingerprints for the files in this index. The three plotting scripts in [tools](tools/) read the public tables or selected spin records. Full candidate banks, checkpoints, and execution logs are preserved in the research archive.
