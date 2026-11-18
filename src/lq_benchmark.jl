# ============================================================================
# lq_benchmark.jl
#
# Infinite-horizon linear-quadratic games as learning benchmarks with an
# exact answer. A `StationaryLQGame` is
#     x' = A x + Σ_i B_i u_i,      stage cost of player i: x'Q_i x + u_i'R_i u_i,
# started from a finite set of equally likely states. Under stationary linear
# policies u_i = -K_i x every number a learned policy is scored by has a
# closed form, so a learner can be measured against the Nash equilibrium
# itself rather than against a learning curve:
#   lq_cost               J_i(K) = tr(P_i S0), P_i from a discrete Lyapunov equation
#   lq_best_response      player i's optimal gain against frozen K_{-i} (Riccati)
#   lq_exploitability     ε_i = J_i(K) - J_i(BR_i, K_{-i}) ≥ 0, zero for every
#                         player exactly at a Nash equilibrium
#   stationary_nash       the feedback Nash gains, optionally of the guided game
#   lq_policy_gradient    ∂J_i/∂K_i, optionally of the guided cost
#   gradient_play_stability
#                         eigenvalues of the gradient-play Jacobian and the
#                         largest stable step size
#   fit_linear_gains      the linear gain that best describes a learned actor
#
# Guidance (guided policy search) adds ρ (u_i - ǔ_i)' W_i (u_i - ǔ_i) to
# player i's stage cost, with ǔ_i = -Kg_i x. `penalty = :R` takes W_i = R_i
# (the R-weighted form of Li et al. 2026, eq. 13); `penalty = :identity`
# takes W_i = I (the unweighted form). Expanding the term keeps the game LQ:
#     Q_i + ρ Kg_i'W_i Kg_i,   R_i + ρ W_i,   cross term 2 x'(ρ Kg_i'W_i) u_i.
#
# `li2026_lq()` is the two-player game of Li et al. (2026), Appendix A: tiny,
# exactly solvable, and with Nash controls inside the actors' [-1, 1] range.
# ============================================================================

"""
    StationaryLQGame(A, B, Q, R, starts)

Infinite-horizon, undiscounted LQ game `x' = A x + Σ_i B_i u_i` with stage cost
`x'Q_i x + u_i'R_i u_i` for player `i`, started from one of `starts` with equal
probability. Policies are stationary linear feedbacks `u_i = -K_i x`, written as
a vector of gain matrices `K = [K_1, K_2, …]` with `K_i` of size `m_i × n`.
"""
struct StationaryLQGame
    A::Matrix{Float64}
    B::Vector{Matrix{Float64}}
    Q::Vector{Matrix{Float64}}
    R::Vector{Matrix{Float64}}
    starts::Vector{Vector{Float64}}
    function StationaryLQGame(A, B, Q, R, starts)
        n  = size(A, 1)
        np = length(B)
        size(A, 2) == n || throw(DimensionMismatch("A must be square"))
        (length(Q) == np && length(R) == np) ||
            throw(DimensionMismatch("B, Q and R need one entry per player"))
        all(b -> size(b, 1) == n, B) || throw(DimensionMismatch("every B_i needs $n rows"))
        all(q -> size(q) == (n, n), Q) || throw(DimensionMismatch("every Q_i must be $n × $n"))
        all(i -> size(R[i]) == (size(B[i], 2), size(B[i], 2)), 1:np) ||
            throw(DimensionMismatch("R_i must be square with one row per control of player i"))
        isempty(starts) && throw(ArgumentError("at least one start state is needed"))
        all(s -> length(s) == n, starts) || throw(DimensionMismatch("start states must have length $n"))
        new(Matrix{Float64}(A), [Matrix{Float64}(b) for b in B], [Matrix{Float64}(q) for q in Q],
            [Matrix{Float64}(r) for r in R], [Vector{Float64}(s) for s in starts])
    end
end

_np(g::StationaryLQGame) = length(g.B)
_n(g::StationaryLQGame)  = size(g.A, 1)

"Second moment of the start state, `S0 = E[x0 x0']`."
start_moment(g::StationaryLQGame) = sum(s * s' for s in g.starts) ./ length(g.starts)

"""
    li2026_lq() -> StationaryLQGame

The two-player LQ game of Li et al. (2026), *Multi-Agent Guided Policy Search for
Non-Cooperative Dynamic Games*, Appendix A. Episodes start at `[1, 1]` or `[1, 1.1]`
with equal probability. Its Nash gains are
`K₁* ≈ [0.8138 0.0563]`, `K₂* ≈ [0.2373 0.0231]`.
"""
li2026_lq() = StationaryLQGame(
    [0.5880 0.0280; 0.5700 0.0560],
    [reshape([1.0, 0.1], 2, 1), reshape([0.0, 1.0], 2, 1)],
    [diagm([0.0100, 1.0000]), diagm([1.0000, 0.0147])],
    [fill(0.01, 1, 1), fill(0.01, 1, 1)],
    [[1.0, 1.0], [1.0, 1.1]])

# ------------------------------------------------------- linear algebra ----

"Solve `P = F' P F + M` (discrete Lyapunov equation) by a Kronecker solve."
function _dlyap(F::AbstractMatrix, M::AbstractMatrix)
    n = size(F, 1)
    P = reshape((I(n^2) - kron(F', F')) \ vec(M), n, n)
    return (P + P') / 2
end

"Discrete algebraic Riccati equation by value iteration (stabilisable pairs)."
function _dare(A, B, Q, R; tol = 1e-14, maxit = 1_000_000)
    P = copy(Q)
    for _ in 1:maxit
        G  = R .+ B' * P * B
        Pn = Q .+ A' * P * A .- A' * P * B * (G \ (B' * P * A))
        Pn = (Pn + Pn') / 2
        all(isfinite, Pn) || error("Riccati iteration diverged: the pair is not stabilisable")
        maximum(abs, Pn .- P) <= tol * max(1.0, maximum(abs, Pn)) && return Pn
        P = Pn
    end
    error("Riccati iteration did not converge in $maxit steps")
end

_others(g::StationaryLQGame, K, i; A = g.A, B = g.B) =
    A .- sum((B[j] * K[j] for j in eachindex(B) if j != i); init = zero(A))

"""
    lq_closed_loop(g, K; A = g.A, B = g.B) -> Matrix

Closed-loop matrix `A - Σ_i B_i K_i`.
"""
lq_closed_loop(g::StationaryLQGame, K; A = g.A, B = g.B) =
    A .- sum(B[i] * K[i] for i in eachindex(B))

"""
    lq_is_stable(g, K) -> Bool

Whether the closed loop under `K` is Schur stable (spectral radius below 1).
"""
lq_is_stable(g::StationaryLQGame, K; A = g.A, B = g.B) =
    maximum(abs, eigvals(lq_closed_loop(g, K; A = A, B = B))) < 1 - 1e-9

function _check_gains(g::StationaryLQGame, K)
    length(K) == _np(g) || throw(DimensionMismatch("need one gain per player ($(_np(g)))"))
    for i in eachindex(K)
        size(K[i]) == (size(g.B[i], 2), _n(g)) ||
            throw(DimensionMismatch("K[$i] must be $(size(g.B[i], 2)) × $(_n(g))"))
    end
    return nothing
end

function _penalty_matrix(g::StationaryLQGame, i, penalty::Symbol)
    penalty === :R        && return g.R[i]
    penalty === :identity && return Matrix{Float64}(I, size(g.R[i])...)
    throw(ArgumentError("penalty must be :R or :identity, got :$penalty"))
end

# Guided stage cost of player i under u_i = -K_i x, as a quadratic form in x.
function _stage_matrix(g::StationaryLQGame, K, i; ρ = 0.0, Kg = nothing, penalty = :R)
    M = g.Q[i] .+ K[i]' * g.R[i] * K[i]
    if ρ > 0
        D = K[i] .- Kg[i]
        M = M .+ ρ .* D' * _penalty_matrix(g, i, penalty) * D
    end
    return (M + M') / 2
end

# ------------------------------------------------------------ scoring ----

"""
    lq_cost(g, K, i; ρ = 0.0, Kg = nothing, penalty = :R) -> Float64

Player `i`'s infinite-horizon cost `J_i(K) = E[Σ_k x_k'(Q_i + K_i'R_i K_i) x_k]`
from the start distribution, `tr(P_i S0)`. With `ρ > 0` the guidance penalty
toward `Kg` is included. `Inf` if the closed loop is unstable.
"""
function lq_cost(g::StationaryLQGame, K, i::Int; ρ = 0.0, Kg = nothing, penalty = :R)
    _check_gains(g, K)
    lq_is_stable(g, K) || return Inf
    P = _dlyap(lq_closed_loop(g, K), _stage_matrix(g, K, i; ρ = ρ, Kg = Kg, penalty = penalty))
    return tr(P * start_moment(g))
end

"""
    lq_best_response(g, K, i) -> (K_br, J_br)

Player `i`'s optimal stationary gain when every other player keeps its gain in
`K`, and the cost it achieves. Solved exactly with a discrete Riccati equation.
"""
function lq_best_response(g::StationaryLQGame, K, i::Int)
    _check_gains(g, K)
    Ai = _others(g, K, i)
    P  = _dare(Ai, g.B[i], g.Q[i], g.R[i])
    Kb = (g.R[i] .+ g.B[i]' * P * g.B[i]) \ (g.B[i]' * P * Ai)
    return Kb, tr(P * start_moment(g))
end

"""
    lq_exploitability(g, K) -> Vector{Float64}

`ε_i = J_i(K) - J_i(BR_i(K_{-i}), K_{-i}) ≥ 0` for every player: how much each
player could gain by deviating alone. All zero exactly at a Nash equilibrium;
`sum` gives NashConv. `Inf` for every player if `K` does not stabilise the game.
"""
function lq_exploitability(g::StationaryLQGame, K)
    _check_gains(g, K)
    lq_is_stable(g, K) || return fill(Inf, _np(g))
    return [lq_cost(g, K, i) - lq_best_response(g, K, i)[2] for i in 1:_np(g)]
end

"""
    stationary_nash(g; ρ = 0.0, Kg = nothing, penalty = :R, K0 = zeros, A = g.A, B = g.B,
                    tol = 1e-13, maxit = 200_000) -> Vector{Matrix{Float64}}

Stationary feedback Nash gains, the solution of the coupled Riccati equations,
by simultaneous policy iteration from `K0` (which must stabilise the game; the
zero gains do when `A` is stable). With `ρ > 0` it is the equilibrium of the
GUIDED game, whose stage costs add `ρ (u_i - ǔ_i)'W_i(u_i - ǔ_i)` with
`ǔ_i = -Kg_i x`. `A` and `B` can be replaced, e.g. by a fitted model.
Throws if an iterate leaves the stabilising set or the iteration does not converge.
"""
function stationary_nash(g::StationaryLQGame; ρ = 0.0, Kg = nothing, penalty::Symbol = :R,
                         K0 = nothing, A = g.A, B = g.B, tol = 1e-13, maxit = 200_000)
    np, n = _np(g), _n(g)
    ρ > 0 && Kg === nothing && throw(ArgumentError("ρ > 0 needs guidance gains Kg"))
    K = K0 === nothing ? [zeros(size(B[i], 2), n) for i in 1:np] : [Matrix{Float64}(k) for k in K0]
    for _ in 1:maxit
        F = lq_closed_loop(g, K; A = A, B = B)
        maximum(abs, eigvals(F)) < 1 ||
            error("stationary_nash: an iterate left the stabilising set; pass a stabilising K0")
        Kn = similar(K)
        for i in 1:np
            Ai = _others(g, K, i; A = A, B = B)
            W  = _penalty_matrix(g, i, penalty)
            Re = ρ > 0 ? g.R[i] .+ ρ .* W : g.R[i]
            Me = ρ > 0 ? ρ .* Kg[i]' * W : zeros(n, size(B[i], 2))
            P  = _dlyap(F, _stage_matrix(g, K, i; ρ = ρ, Kg = Kg, penalty = penalty))
            Kn[i] = (Re .+ B[i]' * P * B[i]) \ (B[i]' * P * Ai .+ Me')
        end
        d = maximum(maximum(abs, Kn[i] .- K[i]) for i in 1:np)
        K = Kn
        all(k -> all(isfinite, k), K) || error("stationary_nash diverged")
        d < tol && return K
    end
    error("stationary_nash did not converge in $maxit iterations")
end

"""
    lq_policy_gradient(g, K, i; ρ = 0.0, Kg = nothing, penalty = :R) -> Matrix

Gradient of player `i`'s (guided) cost with respect to its OWN gain,
`∂J_i/∂K_i = 2((R_i + ρW_i)K_i - ρW_i Kg_i - B_i'P_i Ā) Σ`, where `Ā` is the
closed loop and `Σ = Σ_k Ā^k S0 Ā'^k`. Zero for every player at a Nash
equilibrium of the (guided) game.
"""
function lq_policy_gradient(g::StationaryLQGame, K, i::Int; ρ = 0.0, Kg = nothing, penalty = :R)
    _check_gains(g, K)
    F = lq_closed_loop(g, K)
    P = _dlyap(F, _stage_matrix(g, K, i; ρ = ρ, Kg = Kg, penalty = penalty))
    S = _dlyap(F', start_moment(g))
    G = g.R[i] * K[i] .- g.B[i]' * P * F
    ρ > 0 && (G = G .+ ρ .* _penalty_matrix(g, i, penalty) * (K[i] .- Kg[i]))
    return 2 .* G * S
end

_flat(K) = reduce(vcat, [vec(k) for k in K])
function _unflat(g::StationaryLQGame, v)
    out = Matrix{Float64}[]; o = 0
    for i in 1:_np(g)
        m = size(g.B[i], 2); len = m * _n(g)
        push!(out, reshape(v[o+1:o+len], m, _n(g))); o += len
    end
    return out
end

"""
    gradient_play_stability(g, K; ρ = 0.0, Kg = nothing, penalty = :R, h = 1e-6)
        -> (μ, η_max)

Local stability of simultaneous gradient play `K_i ← K_i - η ∂J_i/∂K_i` at `K`:
the eigenvalues `μ` of the Jacobian of the stacked pseudo-gradient (central
differences, step `h`) and the largest stable step `η_max = min 2Re(μ)/|μ|²`,
which is 0 if any `Re(μ) ≤ 0`. For the game of [`li2026_lq`](@ref) at its Nash
gains, `η_max ≈ 0.249`.
"""
function gradient_play_stability(g::StationaryLQGame, K; ρ = 0.0, Kg = nothing,
                                 penalty::Symbol = :R, h = 1e-6)
    w(v) = (Kv = _unflat(g, v);
            reduce(vcat, [vec(lq_policy_gradient(g, Kv, i; ρ = ρ, Kg = Kg, penalty = penalty))
                          for i in 1:_np(g)]))
    v = _flat(K); d = length(v)
    J = zeros(d, d)
    for k in 1:d
        e = zeros(d); e[k] = h
        J[:, k] = (w(v .+ e) .- w(v .- e)) ./ (2h)
    end
    μ = eigvals(J)
    η = any(m -> real(m) <= 0, μ) ? 0.0 : minimum(2 * real(m) / abs2(m) for m in μ)
    return μ, η
end

# ---------------------------------------------- environment and policies ----

"""
    lq_game_problem(g; N = 50) -> GameProblem

The game as a DifferentialGamesBase `LQGameProblem` over `N` steps (`dt = 1`,
terminal cost equal to the stage cost), starting from the first start state.
"""
lq_game_problem(g::StationaryLQGame; N::Int = 50) =
    DifferentialGamesBase.LQGameProblem(g.A, g.B, g.Q, g.R, [copy(q) for q in g.Q],
                                        copy(g.starts[1]), Float64(N); dt = 1.0)

"""
    lq_env(g; N = 50, noise = 0.05, action_limit = 1.0, rng = MersenneTwister(0)) -> MADDPGEnv

A learning environment for `g`: the game is stepped as the discrete map it is,
every episode starts at one of `g.starts` (equally likely), every agent observes
the full state, and additive process noise `N(0, noise²)` is applied after each
step, which keeps the state excited once a policy has driven it near zero.
`noise = 0` gives a deterministic environment.

Rewards follow DifferentialGamesBase's LQ cost convention: player `i` receives
`-½(x'Q_i x + u_i'R_i u_i)` at the post-step state `x`. Without noise and
over a long horizon, an episode's return under `u = -K x` is
`-½(x0'P_i x0 - x0'Q_i x0)`, so the reward and [`lq_cost`](@ref) differ by a
factor and a policy-independent constant and share the same Nash gains.
"""
function lq_env(g::StationaryLQGame; N::Int = 50, noise::Real = 0.05,
                action_limit::Real = 1.0, rng::AbstractRNG = MersenneTwister(0))
    hook  = noise > 0 ? (x -> (x .+= noise .* randn(rng, length(x)); x)) : nothing
    reset = () -> copy(g.starts[rand(rng, eachindex(g.starts))])
    return MADDPGEnv(lq_game_problem(g; N = N); discrete_dynamics = true, constraint_mode = :none,
                     action_limit = Float64(action_limit), state_projection = hook, reset_fn = reset)
end

"""
    lq_probe_states(g; K = stationary_nash(g), n = 512, noise = 0.05, seed = 12345) -> Matrix

Fixed states (`size(A, 1) × n`) on which a learned actor is summarised: `n`
draws from the closed-loop second moment under `K` with process noise `noise`,
with the first columns replaced by the start states. The same arguments always
give the same states.
"""
function lq_probe_states(g::StationaryLQGame; K = stationary_nash(g), n::Int = 512,
                         noise::Real = 0.05, seed::Integer = 12345)
    n >= length(g.starts) || throw(ArgumentError("n must be at least the number of start states"))
    F   = lq_closed_loop(g, K)
    Sss = _dlyap(F', noise^2 .* Matrix(1.0I, _n(g), _n(g))) .+ start_moment(g)
    L   = cholesky(Symmetric(Sss + 1e-12I)).L
    X   = L * randn(MersenneTwister(seed), _n(g), n)
    for (k, s) in enumerate(g.starts)
        X[:, k] = s
    end
    return X
end

"""
    fit_linear_gains(agents, X) -> (K̂, r2)

The linear gains that best describe learned actors: least squares
`agents[i].actor(x) ≈ -K̂_i x` over the columns of `X` (for example
[`lq_probe_states`](@ref)). `r2[i]` is the fraction of actor `i`'s output
variance the fit explains. Works for MADDPG `Agent`s and for MAPPO agents,
whose actor called on a state returns the policy mean. Assumes each actor
observes the full state, as in [`lq_env`](@ref).
"""
function fit_linear_gains(agents, X::AbstractMatrix)
    Kh = Matrix{Float64}[]; r2 = Float64[]
    for a in agents
        U  = reduce(hcat, [Float64.(collect(a.actor(X[:, k]))) for k in axes(X, 2)])  # m × n
        Kf = -(U / X)
        res = U .+ Kf * X
        ss  = sum(abs2, U .- sum(U; dims = 2) ./ size(U, 2))
        push!(Kh, Kf)
        push!(r2, ss > 0 ? 1 - sum(abs2, res) / ss : NaN)
    end
    return Kh, r2
end

# ------------------------------------------------- guided policy search ----
# For a stationary LQ game the natural guide is the STATIONARY Nash policy of a
# local model: an actor has no clock, so it can only represent a stationary
# policy. (The finite-horizon feedback Nash gains of `li2026_lq` cycle with
# period 4 backwards in time and never settle, so the time-varying guidance of
# `gps_builder` has no stationary target to offer here.) The model is fitted
# by least squares to the agents' own replay buffer; the cost weights are the
# game's. The true dynamics are never read.

"""
    fit_lq_model(buffer, g; m = 4000) -> (A, B) or nothing

Least-squares fit of `x' = A x + Σ_i B_i u_i` to the most recent `m`
transitions of a replay buffer. Needs the joint state, which `MADDPGSolver`
records when `ρ > 0`, and agents that observe the full state. Returns `nothing`
when the buffer is too short or holds no joint states.
"""
function fit_lq_model(buffer, g::StationaryLQGame; m::Int = 4000)
    len = length(buffer)
    nz  = _n(g) + sum(size(b, 2) for b in g.B)
    len < max(50, 2nz) && return nothing
    order = buffer.full ? vcat(buffer.pos:buffer.capacity, 1:buffer.pos-1) : collect(1:len)
    T = buffer.data[order[max(1, end - m + 1):end]]
    any(t -> isempty(t.state), T) && return nothing
    Z  = reduce(hcat, [vcat(t.state, t.acts...) for t in T])
    Xn = reduce(hcat, [t.nobs[1] for t in T])
    W  = Xn / Z
    Ah = W[:, 1:_n(g)]
    Bh = Matrix{Float64}[]; o = _n(g)
    for b in g.B
        push!(Bh, W[:, o+1:o+size(b, 2)]); o += size(b, 2)
    end
    return Ah, Bh
end

"""
    StationaryGuidance(K; limit = 1.0)

Guidance law `ǔ_i(x) = clamp(-K_i x, -limit, limit)`, callable as
`guidance(states, i)` on a vector of states, as `MADDPGSolver` and `MAPPOSolver` expect.
"""
struct StationaryGuidance
    K::Vector{Matrix{Float64}}
    limit::Float64
end
StationaryGuidance(K; limit::Real = 1.0) = StationaryGuidance([Matrix{Float64}(k) for k in K], Float64(limit))
(sg::StationaryGuidance)(states, i::Int) = clamp.(-sg.K[i] * reduce(hcat, states), -sg.limit, sg.limit)

"""
    stationary_guidance_builder(g; m = 4000, limit = 1.0)

A `guidance_builder` for `MADDPGSolver`/`MAPPOSolver` on a stationary LQ game:
fit the dynamics to the replay buffer ([`fit_lq_model`](@ref)), solve the
stationary Nash game of the fitted model with the game's cost weights, and
return a [`StationaryGuidance`](@ref). Returns `nothing` (the solver logs
`"builder declined"` and continues unguided) if the fit or the solve fails or
the result does not stabilise the fitted model.
"""
function stationary_guidance_builder(g::StationaryLQGame; m::Int = 4000, limit::Real = 1.0)
    return function (agents, env, buffer)
        fit = fit_lq_model(buffer, g; m = m)
        fit === nothing && return nothing
        Ah, Bh = fit
        K = try
            stationary_nash(g; A = Ah, B = Bh, tol = 1e-12, maxit = 20_000)
        catch
            return nothing
        end
        all(k -> all(isfinite, k) && maximum(abs, k) < 1e3, K) || return nothing
        maximum(abs, eigvals(lq_closed_loop(g, K; A = Ah, B = Bh))) < 1 || return nothing
        return StationaryGuidance(K; limit = limit)
    end
end
