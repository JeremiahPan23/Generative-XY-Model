# Generative-XY-Model

**Data-free stochastic path sampling (SPS) for the two-dimensional XY model.** This undergraduate research project studies periodic angular kernels, shared-temperature training and a Nelson-tied backward drift. Wolff samples provide independent validation. SPS training uses the model energy and path probabilities.

**Updated 2026-12-04.** The main result is a **4 × 4**, shared free/Nelson comparison with **one paired training seed, 11**. Selected **16 × 16** experiments examine scaling, low temperatures, global attention and stepwise correction. The earlier single-temperature baseline used three training seeds.

## Find your route

| I want to… | Start here |
|---|---|
| Read the Senior Project presentation | [Presentation and cover preview](publication/presentation/README.md) |
| Inspect the report's figures, numbers and verification scope | [Report evidence index](publication/report-evidence/README.md) |
| Inspect the later **16 × 16** comparisons | [Low-temperature, attention and stepwise MH tables](publication/research-update-2026-12-04/README.md) |
| Understand the algorithm and probability conventions | [Method](docs/public/method.md) |
| Follow the experimental comparisons and limitations | [Progress guide](docs/public/progress.md) |
| Browse the earlier result exports and their versions | [Publication catalog](publication/README.md) |
| Read the original baseline or supervised flow-matching history | [Baseline results](docs/public/results.md) · [Historical Wolff / FM](docs/public/legacy.md) |
| Check the code or run a new baseline | [Install and verify](#install-and-verify) · [Run a new baseline](#run-a-new-baseline) |

## Current evidence

- **On 4 × 4**, frozen shared models were evaluated at 12 finite temperatures, including the three training temperatures. Nelson acceptance was **55.87%–74.83%** and candidate-path importance ESS/n **52.28%–83.35%**, higher than free at all 12 points in this evaluation. MH-corrected energy, vortex density and radial susceptibility were compatible with same-size Wolff references within the present finite uncertainty. Free has finite-chain warnings.
- **On 16 × 16**, initial shared-model acceptance was below 7%, with finite-chain warnings. A focused Nelson training-grid comparison improved acceptance from **4.50% to 10.11%** at `T=0.92`. Physical validation of that comparison remains open. Separate legacy controls at `T=1.0` include a **736-attempt rejection episode** reproduced from saved candidate weights and decision uniforms. Each of these measurements uses its own stated protocol.
- **Later 16 × 16 checks.** The 15-point scan at temperatures 0.10–2.00 had chain warnings throughout. Both global-attention variants accepted **2.23%** of whole-path proposals at T=0.92, compared with **4.50%** for the matched CNN. Stepwise feedback accepted **51.19%** of single-step proposals, and its endpoint estimates moved farther from Wolff.
- Training-seed reproducibility, full equilibration, BKT scaling and speed relative to Wolff remain open. Acceptance, candidate-weight ESS/n, observable-chain ESS and effective samples per second answer different questions.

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
| [docs/public/](docs/public/) | Method, progress and historical explanations |
| [publication/report-evidence/](publication/report-evidence/README.md) | Report figures, compact evidence tables and selected displayed spin records |
| [publication/](publication/README.md) | Earlier curated exports with source/output fingerprints |
| [literature/](literature/README.md) | References and attribution |

Checkpoints, full candidate/chain banks, Wolff tensor datasets, downloaded bundles, logs and personal working materials remain in the research archive. A clean clone supports reading, integrity checks, synthetic tests, selected figure redraws and new baseline experiments. Replaying historical chains requires the omitted raw records. Saved endpoint/weight archives do not contain every intermediate step, so their replay cannot independently reconstruct all transition densities.

## Attribution

The project adapts Chen et al.'s SPS framework to XY angles and studies a Nelson-tied drift. The references identify the original work on SPS, Nelson’s relation, Wolff, DiT and flow matching. See the [method](docs/public/method.md) and [references](literature/README.md). Historical DiT/FM code is retained for context; it is distinct from the current SPS study.

AI coding assistants supported implementation and explanatory materials. This repository records finite experiments and open questions, not a published-paper or established-novelty claim.
