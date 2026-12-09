"""
pomdp_interface.jl

Stochastic/common-belief extension, Phase 8 (this package's own future-work slot:
`DifferentialGamesBase.jl`'s roadmap, docs/src/api/stochastic.md, reserves exactly this
as its "Phase 6 — CommonRLInterface interop via POMDPTools", described there as
additive to this package's own `CommonRLInterface.AbstractEnv` usage, not a
replacement).

Provides a genuine `POMDPs.jl`-conformant (generative-interface) `POMDP` for a
`DifferentialGamesBase.StochasticGameProblem` (the common-belief case —
`information isa SharedObservation`), plus a `CommonRLInterface.AbstractEnv` built on
top of it via `POMDPTools.CommonRLIntegration.POMDPCommonRLEnv` — i.e. the ACTUAL
POMDPs.jl → CommonRLInterface bridge the POMDPs.jl ecosystem ships, not a hand-rolled
wrapper duplicating it. Mirrors this package's existing `MADDPGEnv`/`GameProblem`
relationship (`environment.jl`) but for `StochasticGameProblem`.

SCOPE: continuous-vector state/action/observation spaces only (the generative
interface: `POMDPs.gen`/`discount`/`isterminal`/`initialstate`) — matching
`DifferentialGamesBase.from_mdp`'s own documented scope limitation for the identical
reason (no enumeration of uncountable spaces; general discrete/hybrid POMDPs.jl models
are `DifferentialGamesBase`'s own Phase 5, not this file's job). `SharedObservation`
only (`PrivateObservation`/asymmetric information rejected), matching `CCiLQGames`'s
own documented restriction in `DifferentialGamesBaseSolvers.jl`.

`POMDPs.jl`'s core MDP/POMDP interface wants one SCALAR reward; `StochasticGamePOMDP`'s
is the negative TOTAL (summed-over-players) nominal stage cost — a genuine "team"
POMDP, usable by ordinary POMDPs.jl solvers/POMDPTools utilities, independent of this
package's MADDPG machinery. `StochasticMADDPGEnv` wraps the SAME POMDP (reusing its
`POMDPs.gen` dynamics/observation sampling via ONE call per step — resampling
independently would silently decorrelate the shared observation across agents,
breaking the common-information assumption this environment exists to model) but
returns the per-player REWARD VECTOR this package's `train!`/`MADDPGEnv.act!` already
expect, so it drops into the existing training loop unchanged.
"""

export StochasticGameState, StochasticGamePOMDP, StochasticMADDPGEnv
# `local_observations` is already exported by environment.jl; this file only adds a new
# method for StochasticMADDPGEnv, so it is NOT re-exported here.

"One POMDPs.jl state: the joint physical state plus the discrete timestep (the physical
state vector alone doesn't carry time, but finite-horizon termination and time-varying
dynamics/noise need it)."
struct StochasticGameState{T}
    x::Vector{T}
    t::Int
end

Base.:(==)(a::StochasticGameState, b::StochasticGameState) = a.x == b.x && a.t == b.t
Base.hash(s::StochasticGameState, h::UInt) = hash((s.x, s.t), hash(StochasticGameState, h))

"Symmetric PSD square root via eigendecomposition (handles singular covariances — the
same convention `DifferentialGamesBase`'s own internal `_psd_factor` uses, reimplemented
here since that helper is not exported)."
function _psd_sqrt(Σ::AbstractMatrix{T}) where {T}
    F = eigen(Symmetric((Σ + Σ') / 2))
    return Matrix(F.vectors * Diagonal(sqrt.(max.(F.values, zero(T)))))
end

function _player_slice(game, x::AbstractVector, u::AbstractVector, i::Int)
    so = game.metadata.state_offsets[i]; nx = game.metadata.state_dims[i]
    co = game.metadata.control_offsets[i]; nu = game.metadata.control_dims[i]
    return x[(so+1):(so+nx)], u[(co+1):(co+nu)]
end

"""
    StochasticGamePOMDP{T} <: POMDPs.POMDP{StochasticGameState{T}, Vector{T}, Vector{T}}

A `POMDPs.jl`-conformant POMDP for `sgame` — see module docstring for scope.
"""
struct StochasticGamePOMDP{T} <: POMDPs.POMDP{StochasticGameState{T}, Vector{T}, Vector{T}}
    sgame::DifferentialGamesBase.StochasticGameProblem{T}

    function StochasticGamePOMDP{T}(sgame::DifferentialGamesBase.StochasticGameProblem{T}) where {T}
        sgame.information isa DifferentialGamesBase.SharedObservation ||
            error("StochasticGamePOMDP requires SharedObservation (common-belief) information; got $(typeof(sgame.information))")
        sgame.process_covariances !== nothing ||
            error("StochasticGamePOMDP requires explicit per-step sgame.process_covariances")
        new{T}(sgame)
    end
end

StochasticGamePOMDP(sgame::DifferentialGamesBase.StochasticGameProblem{T}) where {T} =
    StochasticGamePOMDP{T}(sgame)

_dt(m::StochasticGamePOMDP) = m.sgame.nominal_game.time_horizon.dt
_horizon(m::StochasticGamePOMDP) = m.sgame.nominal_game.time_horizon.N

POMDPs.discount(::StochasticGamePOMDP) = 1.0
POMDPs.isterminal(m::StochasticGamePOMDP, s::StochasticGameState) = s.t >= _horizon(m)

function POMDPs.initialstate(m::StochasticGamePOMDP{T}) where {T}
    return POMDPTools.ImplicitDistribution() do rng
        x0 = m.sgame.nominal_game.initial_state
        L = _psd_sqrt(m.sgame.initial_covariance)
        StochasticGameState{T}(x0 .+ L * randn(rng, length(x0)), 0)
    end
end

"Negative TOTAL (summed over players) nominal stage cost at `(x,u,t)` — the scalar
'team' reward POMDPs.jl's core interface requires."
function _team_stage_reward(m::StochasticGamePOMDP, x::AbstractVector, u::AbstractVector, t::Int)
    nominal = m.sgame.nominal_game
    dt = _dt(m)
    total = zero(eltype(x))
    for i in 1:nominal.n_players
        xi, ui = _player_slice(nominal, x, u, i)
        total += DifferentialGamesBase.evaluate_stage_cost(
            nominal.objectives[i].stage_cost, xi, ui, (timestep = t,), t * dt)
    end
    return -total
end

"Initial-observation distribution at state `s` (needed by `POMDPTools.CommonRLIntegration.POMDPCommonRLEnv`'s default constructor, which samples one before any action is taken)."
function POMDPs.initialobs(m::StochasticGamePOMDP{T}, s::StochasticGameState{T}) where {T}
    return POMDPTools.ImplicitDistribution() do rng
        obs = m.sgame.information
        v = _psd_sqrt(obs.noise_cov) * randn(rng, obs.obs_dim)
        Vector{T}(obs.observation_model(s.x, v, (timestep = s.t,), s.t * _dt(m)))
    end
end

function POMDPs.gen(m::StochasticGamePOMDP{T}, s::StochasticGameState{T}, a::Vector{T}, rng) where {T}
    nominal = m.sgame.nominal_game
    dt = _dt(m)
    x_mean = DifferentialGamesBase.evaluate_dynamics(nominal.dynamics, s.x, a, (timestep = s.t,), s.t * dt)
    W = m.sgame.process_covariances[clamp(s.t + 1, 1, length(m.sgame.process_covariances))]
    x_next = Vector{T}(x_mean) .+ _psd_sqrt(W) * randn(rng, length(x_mean))
    sp = StochasticGameState{T}(x_next, s.t + 1)

    obs = m.sgame.information
    v = _psd_sqrt(obs.noise_cov) * randn(rng, obs.obs_dim)
    o = obs.observation_model(x_next, v, (timestep = s.t + 1,), (s.t + 1) * dt)

    r = _team_stage_reward(m, s.x, a, s.t)
    return (sp = sp, o = Vector{T}(o), r = r)
end

"""
    StochasticMADDPGEnv{T} <: CommonRLInterface.AbstractEnv

Partially-observed common-belief environment: unlike `MADDPGEnv.local_observations`
(which defaults to giving every agent the full TRUE state), [`local_observations`](@ref)
here returns every agent the SAME noisy shared observation — the common-belief
information structure this environment exists to model.
"""
mutable struct StochasticMADDPGEnv{T} <: CommonRLInterface.AbstractEnv
    pomdp::StochasticGamePOMDP{T}
    s::StochasticGameState{T}
    o::Vector{T}
    rng::Random.AbstractRNG
end

function StochasticMADDPGEnv(sgame::DifferentialGamesBase.StochasticGameProblem{T};
                              rng::Random.AbstractRNG = Random.default_rng()) where {T}
    pomdp = StochasticGamePOMDP(sgame)
    s0 = rand(rng, POMDPs.initialstate(pomdp))
    obs = sgame.information
    o0 = Vector{T}(obs.observation_model(s0.x, _psd_sqrt(obs.noise_cov) * randn(rng, obs.obs_dim), (timestep = 0,), 0.0))
    return StochasticMADDPGEnv{T}(pomdp, s0, o0, rng)
end

function CommonRLInterface.reset!(env::StochasticMADDPGEnv{T}) where {T}
    env.s = rand(env.rng, POMDPs.initialstate(env.pomdp))
    obs = env.pomdp.sgame.information
    env.o = Vector{T}(obs.observation_model(
        env.s.x, _psd_sqrt(obs.noise_cov) * randn(env.rng, obs.obs_dim), (timestep = 0,), 0.0))
    return nothing
end

CommonRLInterface.terminated(env::StochasticMADDPGEnv) = POMDPs.isterminal(env.pomdp, env.s)
CommonRLInterface.actions(env::StochasticMADDPGEnv) =
    fill((-Inf, Inf), sum(env.pomdp.sgame.nominal_game.metadata.control_dims))

"""
    CommonRLInterface.act!(env::StochasticMADDPGEnv, u) -> Vector{Float64}

ONE call to `POMDPs.gen` (never resampled per agent — see module docstring); returns the
per-player reward vector, matching `MADDPGEnv.act!`'s own return convention so this
drops into `train!` unchanged.
"""
function CommonRLInterface.act!(env::StochasticMADDPGEnv{T}, u::AbstractVector) where {T}
    s = env.s
    nominal = env.pomdp.sgame.nominal_game
    u_vec = Vector{T}(u)
    sp, o, _team_r = POMDPs.gen(env.pomdp, s, u_vec, env.rng)

    rewards = Vector{Float64}(undef, nominal.n_players)
    dt = _dt(env.pomdp)
    for i in 1:nominal.n_players
        xi, ui = _player_slice(nominal, s.x, u_vec, i)
        rewards[i] = -DifferentialGamesBase.evaluate_stage_cost(
            nominal.objectives[i].stage_cost, xi, ui, (timestep = s.t,), s.t * dt)
    end

    env.s = sp
    env.o = o
    return rewards
end

CommonRLInterface.observe(env::StochasticMADDPGEnv) = copy(env.o)

"Every agent observes the SAME common noisy measurement (the common-belief information
structure), unlike `MADDPGEnv.local_observations`'s default full-true-state view."
function local_observations(env::StochasticMADDPGEnv)
    n = env.pomdp.sgame.nominal_game.n_players
    return [copy(env.o) for _ in 1:n]
end
