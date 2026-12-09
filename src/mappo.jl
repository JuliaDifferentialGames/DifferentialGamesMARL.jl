# ============================================================================
# mappo.jl
#
# MAPPO for non-cooperative games: multi-agent proximal policy optimisation
# with one centralised critic per agent.
#
# Each agent i has
#   - a Gaussian policy  pi_i(a | o_i) = N(mu_i(o_i), diag(exp(log_std_i))^2).
#     mu_i is the MADDPG actor's network (tanh output, so the mean lies in
#     [-1, 1]); log_std_i is a learned vector that does not depend on the
#     state, started at 0 (sigma = 1), as in the MA-GPS authors' code (the
#     tianshou ActorProb they use);
#   - a critic V_i on the JOINT observation that predicts agent i's OWN
#     discounted return. The game is general-sum, so agents share neither a
#     critic nor an advantage.
# Actions are sampled unclipped; the environment clips them to [-1, 1]; the
# log-probability is that of the unclipped sample.
#
# One update follows every `episodes_per_collect` episodes of on-policy data:
#   advantages  GAE(lambda) per agent from its own rewards and critic. An
#               episode that stops at the horizon is a time-limit cut, not a
#               terminal state, so its last state is bootstrapped with V_i.
#   actor       -mean(min(r A, clip(r, 1-eps, 1+eps) A)) - ent_coef * entropy,
#               r = pi_new(a|o) / pi_old(a|o), A normalised per minibatch
#               (+ rho * mean ||mu_i(o_i) - u_guide_i||^2 when guided)
#   critic      vf_coef * mean(max((V - R)^2, (V_clip - R)^2)), value clipping
#   both        `epochs` passes over the batch in shuffled minibatches,
#               gradients clipped to a global norm of `max_grad_norm`
#
# DEFAULTS are the authors' MAPPO settings (experiment_script/run_mappo.py,
# github.com/qugechen/MA-GPS): lr 1e-4, gamma 0.99, GAE lambda 0.99, clip
# 0.2, entropy 0.005, value coefficient 0.25 (here it only scales the critic
# loss, because the critic has its own optimiser), max gradient norm 0.5,
# 10 epochs and 16 episodes per collection, minibatch 2048, return
# normalisation and value clipping on. Their networks are 3 x 512; the
# default here is MADDPG's 2 x 64, so the two are compared at equal size.
#
# TWO DELIBERATE DEPARTURES from the authors' public MAPPO:
#   1. one critic per agent on its own return (theirs is a single critic on
#      the SUMMED cost of all agents, which turns the game into a team
#      problem);
#   2. the critic is trained (in their code its optimiser is never stepped).
#
# GUIDANCE (MA-GPS) is ready but off: rho = 0 never evaluates it. With rho > 0
# the penalty pulls the policy MEAN towards the guidance control, the form the
# authors' MA-GPS code uses (a behaviour-cloning term on the mean), and the
# guidance is built by the same `guidance_builder(agents, env, buffer)`
# interface as MADDPGSolver, from a replay buffer kept only for that purpose.
#
# MADDPG is untouched: this file adds new types and a new train! method only.
# ============================================================================

using Flux
using Optimisers
using Random
using Statistics: mean, std
using Serialization: serialize

const LOG2PI = log(2π)

"Gaussian policy: the tanh-bounded mean network plus a learned log std."
struct GaussianPolicy{M}
    mean::M
    log_std::Vector{Float64}
end
Flux.@layer GaussianPolicy

"The deterministic action, i.e. the mean. Greedy play and scoring use this."
(p::GaussianPolicy)(o) = p.mean(o)

"log N(a | mu, diag(exp(log_std))^2), one value per column, as a 1 x B row."
function gaussian_logpdf(mu, log_std, a)
    z = (a .- mu) ./ exp.(log_std)
    return -0.5 .* sum(z .^ 2; dims = 1) .- sum(log_std) .- 0.5 * size(mu, 1) * LOG2PI
end

"Entropy of the diagonal Gaussian (the same at every state)."
gaussian_entropy(log_std) = sum(log_std) + 0.5 * length(log_std) * (1 + LOG2PI)

mutable struct MAPPOAgent
    actor        # GaussianPolicy; actor(o) is the mean action
    critic       # Chain: joint observation -> this agent's value
    actor_opt
    critic_opt
end

"""
    MAPPOAgent(obs_dim, act_dim, n_agents; hidden, lr_actor, lr_critic, log_std_init)

A Gaussian policy on the agent's own observation and a critic on the joint
observation, each with its own Adam optimiser.
"""
function MAPPOAgent(obs_dim::Int, act_dim::Int, n_agents::Int;
                    hidden::Int = 64, lr_actor::Float64 = 1e-4,
                    lr_critic::Float64 = 1e-4, log_std_init::Float64 = 0.0)
    actor  = GaussianPolicy(build_actor(obs_dim, act_dim; hidden = hidden),
                            fill(log_std_init, act_dim))
    critic = f64(Chain(Dense(n_agents * obs_dim => hidden, relu),
                       Dense(hidden => hidden, relu),
                       Dense(hidden => 1)))
    return MAPPOAgent(actor, critic,
                      Flux.setup(Optimisers.Adam(lr_actor), actor),
                      Flux.setup(Optimisers.Adam(lr_critic), critic))
end

# ─── Global-norm gradient clipping (as torch's clip_grad_norm_) ──────────────
# Optimisers.ClipNorm clips each array separately; PPO implementations clip
# the norm of the whole gradient, which is what these helpers do.
_sqnorm(x::AbstractArray{<:Number}) = sum(abs2, x)
_sqnorm(x::Union{NamedTuple,Tuple}) = isempty(x) ? 0.0 : sum(_sqnorm, values(x))
_sqnorm(_) = 0.0
_scaled(x::AbstractArray{<:Number}, c) = x .* c
_scaled(x::Union{NamedTuple,Tuple}, c) = map(y -> _scaled(y, c), x)
_scaled(x, c) = x
function clip_global_norm(g, maxnorm)
    maxnorm > 0 || return g
    n = sqrt(_sqnorm(g))
    return n > maxnorm ? _scaled(g, maxnorm / (n + 1e-6)) : g
end

# ─── Running variance of returns (tianshou's RunningMeanStd) ─────────────────
mutable struct RunningVar
    mean::Float64
    var::Float64
    count::Float64
end
RunningVar() = RunningVar(0.0, 1.0, 0.0)
function running_update!(r::RunningVar, x::AbstractVector)
    bm, bv, bc = mean(x), var_pop(x), length(x)
    delta = bm - r.mean; tot = r.count + bc
    r.mean += delta * bc / tot
    m2 = r.var * r.count + bv * bc + delta^2 * r.count * bc / tot
    r.var = m2 / tot; r.count = tot
    return r
end
var_pop(x) = (m = mean(x); sum(abs2, x .- m) / length(x))

"""
    gae(r, v, v_next, last; γ, λ) -> (advantages, returns)

Generalised advantage estimation along one concatenated batch of episodes.
`last[t]` marks the final step of an episode: the recursion does not cross it,
but `v_next[t]` there is still the bootstrap value of the final state, because
an episode that stops at the horizon is truncated, not terminated.
"""
function gae(r::AbstractVector, v::AbstractVector, v_next::AbstractVector,
             last::AbstractVector{Bool}; γ::Float64, λ::Float64)
    T = length(r)
    adv = zeros(T); acc = 0.0
    for t in T:-1:1
        δ = r[t] + γ * v_next[t] - v[t]
        acc = δ + γ * λ * (last[t] ? 0.0 : acc)
        adv[t] = acc
    end
    return adv, adv .+ v
end

"""
    MAPPOSolver(; kwargs...)

Hyperparameters for MAPPO training. Defaults are the MA-GPS authors' MAPPO
settings except the network width (MADDPG's 64, two hidden layers); see the
header of this file.
"""
Base.@kwdef mutable struct MAPPOSolver
    episodes::Int             = 25_000
    episodes_per_collect::Int = 16
    epochs::Int               = 10
    minibatch_size::Int       = 2048
    γ::Float64                = 0.99
    λ::Float64                = 0.99
    clip::Float64             = 0.2
    ent_coef::Float64         = 0.005
    vf_coef::Float64          = 0.25
    lr_actor::Float64         = 1e-4
    lr_critic::Float64        = 1e-4
    max_grad_norm::Float64    = 0.5
    hidden::Int               = 64
    log_std_init::Float64     = 0.0
    norm_adv::Bool            = true
    value_clip::Bool          = true
    rew_norm::Bool            = true
    eval_every::Int           = 50
    n_eval_episodes::Int      = 1
    checkpoint_every::Int     = 0
    checkpoint_dir::String    = ""
    # guided policy search (off by default; see the file header)
    ρ::Float64                = 0.0
    guidance_builder          = nothing
    guide_every::Int          = 50
    buffer_size::Int          = 100_000
end

"""
    train!(solver::MAPPOSolver, env; rng, verbose) ->
        (agents, history, agent_history, evals)

Train MAPPO agents on `env`. Same return shape as MADDPG's `train!`: the
agents, per-episode total training reward, the (episodes, n_agents) matrix of
per-agent training rewards, and `evals` with the greedy evaluations (the
policy means, no sampling) at every `eval_every` episodes, wall-clock times,
the held-out start states and the guidance log.
"""
function train!(solver::MAPPOSolver, env::MADDPGEnv;
                rng::AbstractRNG = Random.default_rng(), verbose::Bool = true)
    n = num_agents(env)
    reset!(env)
    obs_dim = length(local_observations(env)[1])
    act_dim = env.game.metadata.control_dims[1]          # homogeneous agents
    agents = [MAPPOAgent(obs_dim, act_dim, n; hidden = solver.hidden,
                         lr_actor = solver.lr_actor, lr_critic = solver.lr_critic,
                         log_std_init = solver.log_std_init) for _ in 1:n]
    retvar = [RunningVar() for _ in 1:n]
    guided = solver.ρ > 0 && solver.guidance_builder !== nothing
    gbuf   = guided ? ReplayBuffer(solver.buffer_size) : nothing
    guidance = nothing; guide_log = Tuple{Int,String}[]

    eval_starts = if env.reset_fn === nothing
        [copy(env.game.initial_state)]
    else
        s = Vector{Vector{Float64}}(undef, max(1, solver.n_eval_episodes))
        for k in eachindex(s); reset!(env); s[k] = copy(env.state); end
        s
    end
    if solver.checkpoint_every > 0 && !isempty(solver.checkpoint_dir)
        isdir(solver.checkpoint_dir) || mkpath(solver.checkpoint_dir)
        serialize(joinpath(solver.checkpoint_dir, "eval_starts.jls"), eval_starts)
    end

    history = Float64[]; agent_history = zeros(solver.episodes, n)
    eval_eps = Int[]; eval_rews = Vector{Float64}[]; eval_wall = Float64[]
    t_start = time()

    # on-policy batch, cleared after every update
    O  = [Vector{Vector{Float64}}() for _ in 1:n]      # own observations
    Aa = [Vector{Vector{Float64}}() for _ in 1:n]      # sampled (unclipped) actions
    LP = [Float64[] for _ in 1:n]                      # log pi_old(a | o)
    J  = Vector{Vector{Float64}}(); J2 = Vector{Vector{Float64}}()   # joint obs, next joint obs
    S  = Vector{Vector{Float64}}()                     # joint state (guidance only)
    Rw = [Float64[] for _ in 1:n]; LAST = Bool[]

    for ep in 1:solver.episodes
        if guided && (ep == 1 || ep % solver.guide_every == 1) && length(gbuf) > 0
            status = try
                g = solver.guidance_builder(agents, env, gbuf)
                g === nothing ? "builder declined" : (guidance = g; "ok")
            catch err
                "failed: " * string(typeof(err))
            end
            push!(guide_log, (ep, status))
        end

        reset!(env); ep_rews = zeros(n)
        while !terminated(env)
            obs = local_observations(env)
            st  = guided ? copy(env.state) : Float64[]
            acts = Vector{Vector{Float64}}(undef, n)
            for i in 1:n
                μ = agents[i].actor.mean(obs[i])
                a = μ .+ exp.(agents[i].actor.log_std) .* randn(rng, act_dim)
                acts[i] = a
                push!(O[i], obs[i]); push!(Aa[i], a)
                push!(LP[i], gaussian_logpdf(μ, agents[i].actor.log_std, a)[1])
            end
            push!(J, reduce(vcat, obs)); guided && push!(S, st)
            rews = act!(env, reduce(vcat, acts))     # the environment clips
            nobs = local_observations(env)
            push!(J2, reduce(vcat, nobs)); push!(LAST, terminated(env))
            for i in 1:n; push!(Rw[i], rews[i]); end
            ep_rews .+= rews
            if guided
                store!(gbuf, Transition(obs, [clamp.(a, -1.0, 1.0) for a in acts],
                                        rews, nobs, terminated(env), st))
            end
        end
        push!(history, sum(ep_rews)); agent_history[ep, :] .= ep_rews

        if ep % solver.episodes_per_collect == 0 || ep == solver.episodes
            ppo_update!(agents, solver, retvar, O, Aa, LP, J, J2, S, Rw, LAST,
                        guided ? guidance : nothing, act_dim, rng)
            foreach(empty!, O); foreach(empty!, Aa); foreach(empty!, LP)
            empty!(J); empty!(J2); empty!(S); foreach(empty!, Rw); empty!(LAST)
        end

        if ep == 1 || ep % solver.eval_every == 0
            er = zeros(n)
            for s0 in eval_starts
                reset_to!(env, s0)
                while !terminated(env)
                    eo = local_observations(env)
                    er .+= act!(env, reduce(vcat, [clamp.(agents[i].actor(eo[i]), -1.0, 1.0) for i in 1:n]))
                end
            end
            push!(eval_eps, ep); push!(eval_rews, er ./ length(eval_starts))
            push!(eval_wall, time() - t_start)
        end
        if solver.checkpoint_every > 0 && !isempty(solver.checkpoint_dir) &&
           (ep % solver.checkpoint_every == 0 || ep == solver.episodes)
            serialize(joinpath(solver.checkpoint_dir, "agents_ep" * lpad(ep, 6, '0') * ".jls"),
                      deepcopy(agents))
        end
        if verbose && (ep % 50 == 0 || ep == 1)
            recent = history[max(1, end - 49):end]
            @info "episode $ep" mean_reward = round(sum(recent) / length(recent), digits = 3) std = round.(exp.(agents[1].actor.log_std), digits = 3)
        end
    end
    eval_matrix = isempty(eval_rews) ? zeros(0, n) : permutedims(reduce(hcat, eval_rews))
    return agents, history, agent_history,
           (episodes = eval_eps, rewards = eval_matrix, wall = eval_wall,
            eval_starts = eval_starts, guide_log = guide_log, wall_total = time() - t_start)
end

"One PPO update of every agent from the collected batch."
function ppo_update!(agents, solver, retvar, O, Aa, LP, J, J2, S, Rw, LAST, guidance, act_dim, rng)
    n = length(agents); T = length(J)
    T == 0 && return nothing
    Jm  = reduce(hcat, J); J2m = reduce(hcat, J2)
    last = collect(LAST)
    # advantages and value targets, per agent, from the critics BEFORE the update
    adv = Vector{Vector{Float64}}(undef, n); ret = similar(adv); vold = similar(adv)
    for i in 1:n
        sc = solver.rew_norm ? sqrt(retvar[i].var + 1e-8) : 1.0
        v  = vec(agents[i].critic(Jm))  .* sc                # critic works in normalised units
        v2 = vec(agents[i].critic(J2m)) .* sc
        a, R = gae(Rw[i], v, v2, last; γ = solver.γ, λ = solver.λ)
        adv[i]  = a
        ret[i]  = R ./ sc                                      # target in normalised units
        vold[i] = v ./ sc
        solver.rew_norm && running_update!(retvar[i], R)
    end
    Om = [reduce(hcat, O[i]) for i in 1:n]; Am = [reduce(hcat, Aa[i]) for i in 1:n]
    Lm = [reshape(LP[i], 1, :) for i in 1:n]
    Ug = guidance === nothing ? nothing : [guidance(S, i) for i in 1:n]
    mb = min(solver.minibatch_size, T)
    for _ in 1:solver.epochs
        perm = randperm(rng, T)
        for s in 1:mb:T
            idx = perm[s:min(s + mb - 1, T)]
            for i in 1:n
                ag = agents[i]
                A_i = reshape(adv[i][idx], 1, :)
                if solver.norm_adv && length(idx) > 1
                    A_i = (A_i .- mean(A_i)) ./ (std(A_i) + 1e-8)
                end
                o, a, lp = Om[i][:, idx], Am[i][:, idx], Lm[i][:, idx]
                ug = Ug === nothing ? nothing : Ug[i][:, idx]
                g = gradient(ag.actor) do p
                    μ = p.mean(o)
                    ratio = exp.(gaussian_logpdf(μ, p.log_std, a) .- lp)
                    surr  = min.(ratio .* A_i, clamp.(ratio, 1 - solver.clip, 1 + solver.clip) .* A_i)
                    loss  = -mean(surr) - solver.ent_coef * gaussian_entropy(p.log_std)
                    ug === nothing ? loss : loss + solver.ρ * mean(sum((μ .- ug) .^ 2, dims = 1))
                end
                Flux.update!(ag.actor_opt, ag.actor, clip_global_norm(g[1], solver.max_grad_norm))
                R_i = reshape(ret[i][idx], 1, :); V0 = reshape(vold[i][idx], 1, :)
                jo  = Jm[:, idx]
                gc = gradient(ag.critic) do c
                    v = c(jo)
                    l = (v .- R_i) .^ 2
                    if solver.value_clip
                        vc = V0 .+ clamp.(v .- V0, -solver.clip, solver.clip)
                        l = max.(l, (vc .- R_i) .^ 2)
                    end
                    solver.vf_coef * mean(l)
                end
                Flux.update!(ag.critic_opt, ag.critic, clip_global_norm(gc[1], solver.max_grad_norm))
            end
        end
    end
    return nothing
end
