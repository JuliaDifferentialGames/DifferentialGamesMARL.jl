# ============================================================================
# examples/mappo_lq.jl
#
# MAPPO on the two-player LQ game of Li et al. (2026), Appendix A, scored
# against the exact Nash gains like examples/gps_lq.jl. A MAPPO actor's mean
# is what gets scored: calling the policy on a state returns its mean.
# MAPPOSolver's defaults are the MA-GPS authors' MAPPO settings; nothing is
# tuned to this game.
#
#   julia --project examples/mappo_lq.jl
#
# EXAMPLE_EPISODES overrides the number of episodes (the test suite runs 16,
# one update).
# ============================================================================

using DifferentialGamesMARL
using LinearAlgebra
using Random

const EPISODES = parse(Int, get(ENV, "EXAMPLE_EPISODES", "1200"))

g   = li2026_lq()
Ks  = stationary_nash(g)
env = lq_env(g; noise = 0.05, rng = MersenneTwister(1001))

solver = MAPPOSolver(; episodes = EPISODES, eval_every = 25, n_eval_episodes = 2)
Random.seed!(1)
agents, _, _, evals = train!(solver, env; rng = Random.default_rng(), verbose = false)

K̂, r2 = fit_linear_gains(agents, lq_probe_states(g))
results = (gain_error = sqrt(sum(sum(abs2, K̂[i] .- Ks[i]) for i in 1:2)),
           nashconv   = sum(lq_exploitability(g, K̂)),
           r2         = r2,
           sigma      = [exp.(a.actor.log_std) for a in agents],
           wall_s     = evals.wall_total)

println("MAPPO after $EPISODES episodes: |K̂ - K*| = ", round(results.gain_error; digits = 3),
        ", NashConv = ", round(results.nashconv; sigdigits = 3),
        ", linear fit r² = ", round.(results.r2; digits = 3),
        ", policy std = ", [round.(s; digits = 3) for s in results.sigma],
        ", ", round(results.wall_s; digits = 1), " s")
