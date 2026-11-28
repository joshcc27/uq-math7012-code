# Parameter compensation in physics-informed neural networks

Code for the MATH7012 thesis *System identification with physics-informed neural
networks: a simulation study of parameter compensation under model misspecification*
(Joshua Cox, The University of Queensland, November 2026).
[Thesis PDF](https://github.com/joshcc27/uq-math7012-code/releases/download/v1.1.0/thesis.pdf).

Physics-informed neural networks (PINNs) are used to estimate physical parameters by
fitting a network to data while penalising departures from a differential equation.
Every such equation leaves something out, and a fitted parameter can absorb the omission,
so that the model fits the data while the parameter no longer measures the quantity it is
named after. The thesis measures how the degree of misspecification and the physics
weight together decide the fitted value.

The studies fit inverse PINNs to synthetic data from two models whose imposed equation is
deliberately wrong: a damped oscillator with its damping fixed away from the truth, and
advection-diffusion with a reaction sink omitted. Each design crosses the misspecification
severity `s` with the physics weight `Λ`, repeats every cell over noise and network seeds,
and compares each PINN estimate with two targets that need no network. The equation-fit
target `θ_eq(s)` best fits the imposed equation to the true state. The solution-fit target
`θ_sol(s)` is the parameter whose exact solution best fits noise-free observations.

## Findings

- In the oscillator, a stronger physics weight moves the fitted frequency from near the
  equation-fit target towards the solution-fit target, and further from its physical value.
- In advection-diffusion, the fitted diffusivity shows no such movement with the equation
  checked at 600 collocation points. With 9,600 points and the same data it follows the
  oscillator's pattern at every severity and weight compared.
- Neither training loss reveals these shifts. A small residual at the collocation points
  doesn't show that the equation holds between them, and the data loss rises clearly above
  the noise level only at strong weights, if at all.

In the designs studied, the physics weight and the collocation design change the value a
PINN reports from the same data, so a fitted parameter should be reported with both.

## Setup

Requires [uv](https://docs.astral.sh/uv/). Everything runs on the CPU in double
precision.

```sh
uv sync
```

The project uses Python 3.12, and the dependencies are pinned to the versions that
reproduce the saved results exactly (JAX 0.11.2, Equinox 0.13.8, Optax 0.2.8).

## The results

The saved runs are published separately as a results archive (about 73 MB),
[doi:10.5281/zenodo.24096153](https://doi.org/10.5281/zenodo.24096153). Unzip it in the
root of this repository, which creates `results/`, or anywhere else with
`PINN_MISSPEC_RESULTS` pointing at its `results/` folder. `ARCHIVE-README.md` inside it
describes the contents, and `SHA256SUMS` lets you check them.

## Reproducing the thesis

These commands read the archive and train nothing; together they take a few
minutes.

```sh
uv run python -m pinn_misspec.report tables      # table rows, as LaTeX
uv run python -m pinn_misspec.report numbers     # other quoted values
uv run python -m pinn_misspec.report checks      # budget-check counts
uv run python -m pinn_misspec.report screens     # control screens
uv run python -m pinn_misspec.report figures     # the eight figures, to results/thesis_figures/
uv run python -m pinn_misspec.report network-figures  # the two drawn from saved networks (below)
uv run python -m pinn_misspec.report diagnostic <name>
```

| In the thesis | Command | Where in the output |
|---|---|---|
| Figures 1.2, 1.3, 3.1 | `figures` | `falling-object*.pdf`, `advdiff-misspecification.pdf` |
| Figures 6.1, C.2 | `figures` | `osc-w0-vs-weight.pdf`, `advdiff-diffusivity-vs-weight.pdf` |
| Figures C.1, C.3 | `figures` | `osc-relaxed.pdf`, `advdiff-relaxed.pdf` |
| Figure 6.3 | `figures` | `position-both-models.pdf` |
| Figures 6.2, 6.4 | `network-figures` | `osc-neural-state.pdf`, `advdiff-residual-field.pdf`; these need the networks saved by `dense-grid-2026-10-25` and `data-residual-structure-2026-10-25`, which the results archive does not include |
| Tables 5.2, 5.3 | none | the constants of `oscillator/` and `advection_diffusion/` (`model.py`, `study.py`) |
| Table 6.1 | `tables` | oscillator median frequency error by weight; its target columns from oscillator references by severity |
| Section 6.2, the oscillator's positions | `tables` | oscillator median position, all runs |
| Table 6.2 | `tables` | advection-diffusion diffusivity across all weights; its target columns from advection-diffusion references by severity |
| Table 6.3 | `tables`, `numbers` | a selection from the blocks behind Tables C.1 and C.3, with the two advection-diffusion gaps to two decimals from `numbers` (advdiff state %, solution-fit state %, gap %) |
| Table 6.4 | `diagnostic dense-grid-2026-10-25` | the `position` column |
| Table C.4 | `diagnostic collocation-nested-2026-10-11` | the block headed Table C.4 at the end |
| Tables B.1, B.2 | `screens` | |
| Table C.1 | `tables` | oscillator state error, gap and data loss |
| Table C.2 | `tables` | oscillator Lambda = 100 budget check |
| Table C.3 | `tables` | advection-diffusion state error, gap, mass ratio |
| Sections 5.7, 5.8, 6.1 to 6.8, and Appendices C and D | `numbers`, `checks`, and the diagnostics below | |

| Diagnostic | Thesis |
|---|---|
| `collocation-residual-2026-10-08` | the residual between the collocation points and the velocity drift, Appendices D.3 and D.4 |
| `collocation-density-2026-10-08` | the first density test, Appendix D.3 |
| `collocation-nested-2026-10-11` | nested collocation, Section 6.6 and Table C.4 |
| `dense-grid-2026-10-25` | denser collocation over the full grid, Section 6.6 and Table 6.4 |
| `budget-20000-2026-10-08` | the 20000-update controls and settling, Sections 6.1 and 6.4 |
| `collocation-thinned-2026-10-11` | thinning the oscillator's collocation, Appendix D.2 |
| `large-weight-budget-2026-10-25` | stronger oscillator weights, Appendix D.1 |

## Rerunning the studies

Each script in `studies/` runs the designs behind one group of thesis results and
writes where the archive keeps them, so the report commands read a rerun exactly
as they read the archive. A finished run is recorded at once, and a restarted
script skips what is recorded.

| Script | Parts | Thesis |
|---|---|---|
| `oscillator_main.py` | `screen`, `main`, `budget`, `lambda100` | Sections 5.6, 5.7, 6.2, and 6.4 |
| `oscillator_checks.py` | `relaxed`, `large-weight` | Sections 5.7 and 6.4, Appendix D.1 |
| `oscillator_thinned.py` | `thinned` | Section 6.7, Appendix D.2 |
| `advdiff_main.py` | `screen`, `main`, `budget` | Sections 5.6, 5.7, 6.3, and 6.4 |
| `advdiff_checks.py` | `relaxed`, `controls-20000`, `supplementary`, `budget-20000` | Sections 5.6, 5.7, 6.1, 6.3, and 6.4 |
| `advdiff_collocation.py` | `residual`, `density`, `nested`, `full-grid` | Sections 5.8, 6.5, and 6.6, Appendices D.3 and D.4 |

```sh
uv run python studies/oscillator_main.py --only main --workers 6
uv run python studies/advdiff_collocation.py --only nested --workers 6
uv run python studies/oscillator_checks.py --only large-weight --steps 50 --output scratch   # a quick check
```

`--workers N` trains cells in `N` single-threaded subprocesses and gives the same
coefficients as a single process. `--steps` replaces every training budget for a
quick check of the pipeline and needs `--output`, so a shortened run never mixes
with real results. Controls trained that briefly fail their limits, so a quick
check of a gated part stops at the gate; the example uses a part made of controls
only. The full studies took about 1400 CPU-hours, most of them in the 9600-point
half of the full-grid density sweep (thesis Appendix A.4 lists the runs).

Most designs first run their zero-severity controls and stop before any
misspecified cell if one of them fails the limits of Table 5.3. The `relaxed`,
`residual`, `density`, `nested` and `thinned` parts run without this gate. The main
grids were frozen on 7 October 2026 from control-only screens, before any misspecified
run; `freeze.json` in the archive records them.

## Layout

```text
src/pinn_misspec/
  training.py            configuration checks, the network, Adam with cosine decay
  runner.py              designs, run ids, saved rows, the control gate, worker processes
  paths.py               where results are read and written
  oscillator/            the damped oscillator
    model.py             closed-form solution, trial state, one training run
    targets.py           theta_eq, theta_sol and the metrics of one run
    study.py             designs, control limits, references, study hooks
  advection_diffusion/   advection-diffusion with an omitted sink, in the same three modules
  report/                tables, figures and diagnostics from saved results
    __main__.py          the report commands
studies/                 one script per group of thesis studies
```

## Notation

The thesis notation differs from the names in the code and the saved tables,
which are kept because each run is identified by a hash of its configuration.

| Thesis | Code and saved tables |
|---|---|
| `ω`, `ω†` | `w0`, `w0_true` |
| `γ`, `γ†`, `γ_s` | `g`, `g_true`, `gamma_imposed` |
| `a`, `κ`, `μ` | `velocity`, `diffusivity`, `sink` (`sink_rate`) |
| `θ_sol(s)` | `<c>_target`, references of kind `target` |
| `θ_eq(s)` | `<c>_residual_target`, references of kind `residual_target` |
| `θ̂_sol(s)` | `<c>_sol`, references of kind `solution_fit` |
| `Λ`, `λ` | `scaled_physics_weight`, `physics_weight` |
| position `p` | `<c>_position`, computed in `report/frame.py` |

## Reproducibility

A run is identified by the first 12 hex digits of the SHA-256 of its full
configuration, so renaming or removing a configuration key would change every run
id. For that reason the keys the code does not read are kept (`INERT` in each
`model.py`).
Runs recorded with JAX 0.11.2, the pinned version, are reproduced bit for bit;
runs recorded before 15 October 2026 used JAX 0.11.1 and agree with reruns to
about 1e-4 relative. With `SOURCE_DATE_EPOCH` set, the figure PDFs are
byte-reproducible.

## Licence

MIT; see `LICENSE`. To cite, see `CITATION.cff`.
