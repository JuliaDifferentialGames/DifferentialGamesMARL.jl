# ============================================================================
# examples/gps_lq.jl
#
# MADDPG against guided policy search on a game with a known answer: the
# two-player LQ game of Li et al. (2026), Appendix A. Each learned actor is
# summarised by the linear gain that best describes it, and scored by its
# distance from the Nash gains and by its exploitability (NashConv, the sum of
# what each player could gain by deviating alone). Settings follow the study
# behind the package's documentation: 1,200 episodes of 50 steps, process
# noise 0.05, guidance weight ρ = 1 from a model fitted to the replay buffer.
#
#   julia --project examples/gps_lq.jl
#
# EXAMPLE_EPISODES overrides the number of episodes (the test suite runs 4).
# ============================================================================

using DifferentialGamesMARL
using LinearAlgebra
using Random

const EPISODES = parse(Int, get(ENV, "EXAMPLE_EPISODES", "1200"))
const SMOKE    = EPISODES < 50               # tiny CI runs: small warm-up so updates happen

g  = li2026_lq()
Ks = stationary_nash(g)                      # the exact feedback Nash gains
X  = lq_probe_states(g)                      # fixed states on which actors are summarised

function score_run(ρ; seed = 1)
    env = lq_env(g; noise = 0.05, rng = MersenneTwister(1000 + seed))
    settings = (episodes = EPISODES, γ = 0.99, track_best = false,
                eval_every = 25, n_eval_episodes = 2, ρ = ρ, guide_every = 25,
                guidance_builder = ρ > 0 ? stationary_guidance_builder(g) : nothing)
    SMOKE && (settings = merge(settings, (warmup = 60, batch_size = 16, guide_every = 2)))
    solver = MADDPGSolver(; settings...)
    Random.seed!(seed)
    agents, _, _, evals = train!(solver, env; rng = Random.default_rng(), verbose = false)
    K̂, r2 = fit_linear_gains(agents, X)
    return (gain_error = sqrt(sum(sum(abs2, K̂[i] .- Ks[i]) for i in 1:2)),
            nashconv = sum(lq_exploitability(g, K̂)), r2 = r2, guide_log = evals.guide_log)
end

results = Dict("MADDPG" => score_run(0.0), "GPS, ρ = 1" => score_run(1.0))

println("Nash gains: K₁* = ", round.(Ks[1]; digits = 4), ", K₂* = ", round.(Ks[2]; digits = 4))
for (name, r) in sort(collect(results))
    println(rpad(name, 12), "  |K̂ - K*| = ", round(r.gain_error; digits = 3),
            "   NashConv = ", round(r.nashconv; sigdigits = 3),
            "   linear fit r² = ", round.(r.r2; digits = 3))
end
