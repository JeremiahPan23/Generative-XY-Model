# Generative-XY-Model

**Completed PHY4270 Senior Project, The Chinese University of Hong Kong, Shenzhen.** Jiaxin Pan defended the project on 11 December 2026 and submitted the final report and presentation slides to Professor Kai Zhou.

The project investigated data-free stochastic path sampling (SPS) for the two-dimensional XY model. It used periodic angular kernels, shared-temperature training and a Nelson-tied backward drift. Wolff simulations supplied independent reference samples.

## Find your route

| I want to… | Start here |
|---|---|
| Read the final report | [Final Report PDF](publication/final-report/PHY4270_Final_Report.pdf) |
| Read the Senior Project presentation | [Presentation and cover preview](publication/presentation/README.md) |
| Inspect the report's figures, numbers and verification scope | [Report evidence index](publication/report-evidence/README.md) |
| Inspect the later **16 × 16** comparisons | [Low-temperature, attention and stepwise MH tables](publication/research-update-2026-12-04/README.md) |
| Understand the algorithm and probability conventions | [Method](docs/public/method.md) |
| Trace the original small-lattice comparisons | [October 4 × 4 study](docs/public/progress.md) |
| Browse the earlier result exports and their versions | [Publication catalog](publication/README.md) |
| Read the original baseline or supervised flow-matching history | [Baseline results](docs/public/results.md) · [Historical Wolff / FM](docs/public/legacy.md) |
| Check the code or run a new baseline | [Install and verify](#install-and-verify) · [Run a new baseline](#run-a-new-baseline) |

## Research findings

- **On 4 × 4**, frozen shared models were evaluated at 12 finite temperatures, including the three training temperatures. Nelson acceptance was **55.87%–74.83%** and candidate-path importance ESS/n **52.28%–83.35%**, higher than free at all 12 points in this evaluation. MH-corrected energy, vortex density and radial susceptibility were compatible with same-size Wolff references within the present finite uncertainty. Free has finite-chain warnings.
- **On 16 × 16**, initial shared-model acceptance was below 7%, with finite-chain warnings. A focused Nelson training-grid comparison improved acceptance from **4.50% to 10.11%** at `T=0.92`. The physical checks did not establish reliable sampling in that comparison. Separate legacy controls at `T=1.0` include **736 consecutive rejections** reproduced from saved candidate weights and decision uniforms.
- **Later 16 × 16 checks.** The 15-point scan at temperatures 0.10–2.00 had chain warnings throughout. Both global-attention variants accepted **2.23%** of whole-path proposals at T=0.92, compared with **4.50%** for the matched CNN. Stepwise feedback accepted **51.19%** of single-step proposals, and its endpoint estimates moved farther from Wolff.
- The **final report** includes the 256-, 512- and 2,048-step generation comparison using one frozen legacy model, and the training loss histories for six saved SPS runs.
- The shared-model comparison used one paired training seed. The experiments did not establish full equilibration, BKT scaling or a speed advantage over Wolff. Acceptance, candidate-weight ESS/n and observable-specific effective samples per second measure different aspects of the sampler.

![4 × 4 Nelson MH-corrected physics versus Wolff](publication/report-evidence/figures/l4_physics_ascending.png)

This ascending-temperature display uses ten of the twelve saved points, from `T=0.87` to `2.0`. Error bars are pointwise 95% block-bootstrap intervals. The susceptibility is the magnetization-modulus fluctuation, `chi_radial = beta/V * (mean(|M|^2) - mean(|M|)^2)`, with `V=16`.

See the [acceptance / importance-ESS display](publication/report-evidence/figures/l4_efficiency_ascending.pdf), [raw / MH / Wolff diagnostic](publication/figures/raw_mh_observables.png) and [complete evidence index](publication/report-evidence/README.md). Each temperature has **4,096 candidate paths** and **3,580 retained MH records**, including rejection repeats. The temperatures share path prefixes from the same frozen models.

## Install and verify

Use a Python environment with a compatible PyTorch installation. From the project root:

```bash
python -m pip install -r requirements-sps.txt
python -m unittest discover -s tests -p "test_*.py" -v
python scripts/verify_sps_a.py
python scripts/build_publication.py --check
```

The synthetic CPU tests check software behavior without historical checkpoints or production sampling. `verify_sps_a.py` checks seven original core files against pinned hashes. The publication checker verifies the historical curated exports and its explicit implementation list. The report additions have a [separate manifest and verification scope](publication/report-evidence/README.md#verification-and-reproduction). Passing these checks is not a physical-equilibration test. Production runs used CUDA; the dependency lists are minimum requirements, not an exact environment lock. Notebook tools additionally require `requirements.txt`.

## Run a new baseline

This portable CLI is the **single-temperature baseline workflow**. It does not reproduce the shared-model temperature scan or recover the omitted historical models:

```bash
python scripts/sps_experiment.py train --config configs/sps_a_l4.json --out results/new_L4_seed11/train --device cuda --seed 11
python scripts/sps_experiment.py reference --L 4 --out results/new_L4_seed11/reference
python scripts/sps_experiment.py evaluate --checkpoint results/new_L4_seed11/train/checkpoint.pt --reference results/new_L4_seed11/reference --out results/new_L4_seed11/eval --device cuda --steps 32 64 128 --chains 8 --draws 16384 --burn 4096 --batch-size 128 --seed 22000
```

Training does not read the reference. Use fresh output directories; the CLI refuses to overwrite completed outputs unless training is explicitly resumed. For Slurm, adjust the generic template's resources and make the project and environment available on the allocated node:

```bash
export SPS_PYTHON="$(command -v python)"
MODE=pilot L=4 SEED=11 sbatch scripts/slurm/sps_a.slurm
# After checking the pilot outputs:
MODE=full L=4 SEED=11 sbatch scripts/slurm/sps_a.slurm
```

The template's default evaluation is shorter than the long-chain baseline study. Shared-model code is supplied in [sps_nelson.py](src/sps_nelson.py), [raw-prefix collection](src/sps_intermediate.py) and [path scoring / MH](src/sps_intermediate_efficiency.py). Historical cluster-specific launchers are outside this portable example.

## What a clone contains

| Location | Role |
|---|---|
| `src/`, `scripts/`, `configs/`, `tests/` | Selected implementation, baseline settings, CLI and synthetic checks; the `L=8` option is not a reported result |
| [docs/public/](docs/public/) | Method and historical study records |
| [Final deliverables](publication/README.md#final-deliverables) | Final Report, presentation and file checksums |
| [publication/report-evidence/](publication/report-evidence/README.md) | Report figures, compact evidence tables and selected displayed spin records |
| [publication/](publication/README.md) | Earlier curated exports with source/output fingerprints |
| [literature/](literature/README.md) | References and attribution |

Checkpoints, full candidate/chain banks, Wolff tensor datasets, downloaded bundles, logs and personal working materials remain in the research archive. A clean clone supports reading, integrity checks, synthetic tests, selected figure redraws and new baseline experiments. Replaying historical chains requires the omitted raw records. Saved endpoint/weight archives do not contain every intermediate step, so their replay cannot independently reconstruct all transition densities.

## Attribution

The project adapted Chen et al.'s SPS framework to XY angles and studied a Nelson-tied drift. See the [method](docs/public/method.md) and [references](literature/README.md) for the original work on SPS, Nelson’s relation, Wolff, DiT and flow matching. The repository preserves the earlier supervised DiT/flow-matching experiments for historical context.

AI coding assistants supported implementation and explanatory materials, as described in the completed report.
