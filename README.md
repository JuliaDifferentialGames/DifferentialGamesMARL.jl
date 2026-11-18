# DifferentialGamesMARL

<p align="center"><img src="https://raw.githubusercontent.com/JuliaDifferentialGames/DifferentialGames.jl/main/docs/src/assets/logo.png" alt="DifferentialGames.jl logo" width="160"></p>

Multi-agent reinforcement learning for the [DifferentialGames.jl](https://github.com/JuliaDifferentialGames) ecosystem.

Provides MADDPG and MAPPO solvers and `CommonRLInterface` environments wrapping
`DifferentialGamesBase.jl` `GameProblem`s, plus a guided-policy-search bridge
to `DifferentialGamesBaseSolvers.jl`'s local LQ solvers (FNELQ/SFNELQ).
Problem definitions (including stochastic dynamics, chance constraints, and
the POMDPs.jl adapter) live upstream in `DifferentialGamesBase.jl`; concrete
solvers live in `DifferentialGamesBaseSolvers.jl`; this package is where
multi-agent RL algorithms, training loops, and RL-environment wrappers live.

> ⚠️ **Work in progress** — migrated from exploratory work in a sibling
> `Alessandro-Work` repository; API may change before v1.0.0.

## Contents

- `MADDPGEnv` — wraps a `GameProblem` as a `CommonRLInterface.AbstractEnv`,
  with swappable constraint handling (`:barrier`/`:penalty`/`:none`),
  optional state projection, and explicit `discrete_dynamics`/`cost_state`
  flags so both continuous-time and already-discrete (`LinearDynamics`)
  games can be used as training environments without ambiguity.
- `cooperative_navigation`/`predator_prey`/`keep_away`/`physical_deception` — the multi-agent particle tasks of the MADDPG paper (cooperative and competitive). The two communication tasks of the paper are not implemented (no message channel).
- `Agent`/`ReplayBuffer`/`MADDPGSolver`/`train!` — the MADDPG learner.
- `MAPPOSolver`/`MAPPOAgent`: MAPPO with Gaussian policies and one centralised
  critic per agent on its own return (the games are general-sum); same
  environments and `train!` as MADDPG, guided through a three-argument
  builder such as `stationary_guidance_builder` (`gps_builder` is MADDPG-only).
- `StationaryLQGame`/`li2026_lq`: infinite-horizon LQ games with exact
  Nash gains (`stationary_nash`), costs, best responses, exploitability
  (`lq_exploitability`) and policy gradients, for scoring learned policies
  against the equilibrium itself; `fit_linear_gains` summarises a learned
  actor, `stationary_guidance_builder` guides training on these games.
- `LocalGameSolver`/`solve_local`/`build_guidance`/`gps_builder` — guided
  policy search: a local LQ solve (via `DifferentialGamesBaseSolvers.FNELQ`)
  used to pull MADDPG actor training towards a model-based guidance
  controller. Scoped to the deterministic case this round — see
  `src/guided_policy_search.jl`'s header for what's not ported yet
  (multiplicative-noise local solves, trust-region/outer-loop GPS).

## Examples

- `examples/particle_tasks.jl`: MADDPG on the four particle tasks of the MADDPG paper.
- `examples/gps_lq.jl`: MADDPG against guided policy search on the LQ game of
  Li et al. (2026), scored by distance from the Nash gains and exploitability.
- `examples/mappo_lq.jl`: MAPPO on the same game, scored the same way.

Run one with `julia --project examples/gps_lq.jl`. The test suite runs every
example with a tiny budget (`EXAMPLE_EPISODES`), so CI catches a broken example.

## Installation

```julia
using Pkg
Pkg.add(url="https://github.com/JuliaDifferentialGames/DifferentialGamesMARL.jl")
```

## Disclosure of Generative AI Usage

Generative AI was used in the creation of this library, migrating and
cleaning up prior exploratory work into this package. All code has been
reviewed by the author(s) for accuracy.
