# ============================================================================
# examples/particle_tasks.jl
#
# MADDPG on the multi-agent particle tasks of the MADDPG paper (Lowe et al.,
# 2017), built as ordinary DifferentialGamesBase games:
#   cooperative navigation   three agents cover three landmarks (shared reward)
#   predator-prey            three slower predators chase a faster prey around
#                            polygon obstacles; contact credited to the team
#   keep-away                two agents hold a target landmark against an adversary
#   physical deception       agents cover the target while hiding which it is
#
# Every task trains from a fresh random start each episode and is evaluated
# greedily on held-out starts. The paper trains for 25,000 episodes; the
# default here is a 2,000-episode demonstration. For adversarial tasks the
# summed score is not a measure of quality, so the last policy is kept
# (track_best = false) and the score is reported per side.
#
# Keep-away and physical deception have a soft arena wall (a state-bound
# constraint, no projection). Its exponential barrier is unbounded once a
# player is far outside: uncapped, a 2,000-episode run ended with returns
# of order -1e19. Those two tasks cap the barrier at 25 per constraint and
# step (`barrier_cap`), the value the package's tests use.
#
#   julia --project examples/particle_tasks.jl
#
# EXAMPLE_EPISODES overrides the number of episodes (the test suite runs 3).
# ============================================================================

using DifferentialGamesMARL
using Random

const EPISODES = parse(Int, get(ENV, "EXAMPLE_EPISODES", "2000"))
const SMOKE    = EPISODES < 50               # tiny CI runs: small warm-up so updates happen

function train_task(task; adversarial, seed = 1, projection = false, barrier_cap = Inf)
    rng = MersenneTwister(seed)
    env = MADDPGEnv(task.game; obs_fn = task.obs_fn, barrier_cap = barrier_cap,
                    state_projection = projection ? task.state_projection : nothing,
                    reset_fn = () -> task.sample_start(rng = rng))
    settings = (episodes = EPISODES, eval_every = max(1, EPISODES ÷ 20),
                n_eval_episodes = 10, track_best = !adversarial)
    SMOKE && (settings = merge(settings, (warmup = 40, batch_size = 16)))
    solver = MADDPGSolver(; settings...)
    Random.seed!(seed)
    _, _, _, evals = train!(solver, env; rng = rng, verbose = false)
    # greedy evaluation reward per agent, before training and at the end
    return (first = evals.rewards[1, :], last = evals.rewards[end, :])
end

results = Dict(
    "cooperative navigation" => train_task(cooperative_navigation(); adversarial = false),
    "predator-prey"          => train_task(predator_prey(; obstacles = default_obstacles(),
                                                           reward_mode = :sparse_team);
                                           adversarial = true, projection = true),
    "keep-away"              => train_task(keep_away(); adversarial = true, barrier_cap = 25.0),
    "physical deception"     => train_task(physical_deception(); adversarial = true, barrier_cap = 25.0),
)

println("greedy evaluation reward per agent, episode 1 -> last evaluation")
for (name, r) in sort(collect(results))
    println(rpad(name, 24), round.(r.first; digits = 2), " -> ", round.(r.last; digits = 2))
end
