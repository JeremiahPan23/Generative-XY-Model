# December 2026 research update: additional 16-by-16 evaluations

These tables document existing results used in the revised Senior Project Report. They supplement the [public evidence index](../report-evidence/README.md). No new training, sampling or scientific audit was performed for this export.

| Table | Contents |
|---|---|
| [Low-temperature scan](l16_low_temperature_scan_36640.csv) | All 15 measured temperatures from job 36640; counts, candidate weights, rejection runs, warning counts and all three physical point estimates for SPS and Wolff |
| [Matched attention efficiency](l16_matched_attention_efficiency.csv) | CNN32, mixed attention and token Transformer at the same target; acceptance, candidate ESS/n and rejection runs |
| [Matched attention physics](l16_matched_attention_physics.csv) | Three retained-chain estimates and their common Wolff reference |
| [Stepwise-feedback acceptance](l16_stepwise_feedback_acceptance_49750.csv) | Changing-temperature proposals, their final interval, and fixed-temperature continuation |
| [Stepwise-feedback physics](l16_stepwise_feedback_physics_49750.csv) | Paired raw endpoints, feedback endpoints, fixed-temperature records and Wolff; selected chain diagnostics |

## Protocols and comparability

**36640:** Nelson, seed 11, 15,000 updates, 256 training transitions, dilation 1/2/5 and training temperatures 2.0/0.5/0.1. The complete generation grid has 512 transitions, but T=0.92 uses only its 57-step prefix. Temperature schedule, training grid and spatial coverage changed together, so this is not an isolated receptive-field control. T=1.0 was not evaluated. All 15 SPS settings warned; Wolff had rare-vortex warnings at T<=0.4.

**33680/36747/36964:** matched L=16, T=0.92, seed 11, original three-temperature objective, 32 training transitions, 15,000 updates and 512 generation transitions. CNN checkpoint 33168 was evaluated in 33680; the other rows are mixed attention and token Transformer. The separately refined CNN256 is excluded. Each SPS arm reported 11 warnings, the common Wolff reference none.

**49750:** frozen legacy checkpoint 38799; 256 paired paths, a linear inverse-temperature ramp and one state-dependent MH move per interval. Four fixed-T chains then discard 128 moves and retain 512 each. The final-interval row is an overlapping subset, not another experiment. Feedback endpoints moved farther from Wolff on all three quantities; all nine fixed-T moment diagnostics failed.

## Metric definitions

- Rates are fractions. Candidate ESS/n is `(sum W)^2 / (n * sum W^2)` with n=4,096, including initialization and burn-in candidates. It differs from observable-chain ESS.
- Low-temperature and attention acceptance denominators are 3,580 retained whole-path attempts. Feedback uses 131,072 single-step attempts, or 2,048 retained fixed-T attempts. Its roughly 51% rate cannot be read as a gain over 38799's 9.50% whole-path rate.
- Energy is H/(2V), vortex density is sum(abs(q))/V, and radial susceptibility is beta/V times `[mean(|M|^2) - mean(|M|)^2]`; V=256 and J=k_B=1. Vortex-event fields count records containing vortices.
- Rejection repeats remain in retained records. Blanks are unavailable/inapplicable, not zero. Changing-temperature paths are not stationary chains.

## Sources and verification scope

36640 is extracted from the full terminal CSV in `job36640_comparison_user_readback.json`; fields, clock, counts and warnings were checked, without local array replay.

36747 uses the exact returned CSV and completion-verification summary. 36964 uses the November 9 completion record: acceptance follows integer counts, ESS/maximum-weight fractions retain reported percentage precision, and physical estimates retain six decimal places. Neither new attention bank was locally replayed.

49750 transcribes the November 23 returned saved-state audit, preserving nine-significant-digit estimates and rounded diagnostics. It checked six output hashes, ten frozen inputs, counts, paired endpoints, rejection-state retention and observables. Its arrays are not imported locally. Missing rejected proposals and uniforms prevent full decision replay.

Full arrays and checkpoints are not included. These finite results do not establish physical validation, mixing, BKT scaling, general attention limitations or a Wolff speed advantage.
