# MAPPO tests, included from runtests.jl. Small and fast: the pieces that can
# be checked against closed forms, plus one short end-to-end run.

using Random
using Statistics: mean

@testset "MAPPO" begin

    @testset "Gaussian log-density and entropy" begin
        μ = [0.3 -0.2; 0.1 0.4]; ls = [log(0.5), log(2.0)]; a = [0.8 0.0; -0.3 1.0]
        lp = DifferentialGamesMARL.gaussian_logpdf(μ, ls, a)
        for b in 1:2
            ref = sum(-0.5 * ((a[k, b] - μ[k, b]) / exp(ls[k]))^2 - ls[k] - 0.5 * log(2π) for k in 1:2)
            @test lp[1, b] ≈ ref atol = 1e-12
        end
        # entropy against numerical integration of -p log p, one dimension
        σ = 0.7; xs = range(-12σ, 12σ; length = 200_001); dx = step(xs)
        p = exp.(-0.5 .* (xs ./ σ) .^ 2) ./ (σ * sqrt(2π))
        @test DifferentialGamesMARL.gaussian_entropy([log(σ)]) ≈ -sum(p .* log.(p)) * dx atol = 1e-6
    end

    @testset "GAE by hand, and no leak across episodes" begin
        γ, λ = 0.9, 0.8
        r = [1.0, 2.0, 3.0]; v = [0.5, 0.4, 0.3]; vn = [0.4, 0.3, 0.2]; last = [false, false, true]
        δ = r .+ γ .* vn .- v
        A3 = δ[3]; A2 = δ[2] + γ * λ * A3; A1 = δ[1] + γ * λ * A2
        adv, ret = DifferentialGamesMARL.gae(r, v, vn, last; γ = γ, λ = λ)
        @test adv ≈ [A1, A2, A3] atol = 1e-12
        @test ret ≈ adv .+ v atol = 1e-12
        # a second episode appended must not change the first one's advantages
        adv2, _ = DifferentialGamesMARL.gae(vcat(r, [9.0, 9.0]), vcat(v, [1.0, 1.0]), vcat(vn, [1.0, 0.5]),
                             vcat(last, [false, true]); γ = γ, λ = λ)
        @test adv2[1:3] ≈ adv atol = 1e-12
    end

    @testset "global-norm gradient clipping" begin
        g = (a = [3.0, 4.0], b = (c = [0.0, 12.0], d = nothing))          # norm 13
        gc = DifferentialGamesMARL.clip_global_norm(g, 0.5)
        @test sqrt(sum(abs2, gc.a) + sum(abs2, gc.b.c)) ≈ 0.5 atol = 1e-6
        @test gc.a ./ g.a ≈ fill(gc.b.c[2] / g.b.c[2], 2)                  # one common scale
        @test DifferentialGamesMARL.clip_global_norm(g, 100.0) === g                       # small: untouched
    end

    nav = cooperative_navigation()
    mkenv() = MADDPGEnv(nav.game; obs_fn = nav.obs_fn)
    sol() = MAPPOSolver(episodes = 4, episodes_per_collect = 2, epochs = 2, minibatch_size = 16,
                        eval_every = 2, hidden = 16)

    @testset "end to end, deterministic" begin
        Random.seed!(3); ag1, h1, ah1, ev1 = DifferentialGamesMARL.train!(sol(), mkenv(); rng = Random.default_rng(), verbose = false)
        Random.seed!(3); ag2, h2, ah2, ev2 = DifferentialGamesMARL.train!(sol(), mkenv(); rng = Random.default_rng(), verbose = false)
        @test length(h1) == 4 && all(isfinite, h1) && size(ah1) == (4, num_agents(mkenv()))
        @test h1 == h2 && ev1.rewards == ev2.rewards                       # same seed, same run
        @test DifferentialGamesMARL.Flux.trainables(ag1[1].actor)[1] == DifferentialGamesMARL.Flux.trainables(ag2[1].actor)[1]
        fresh = MAPPOAgent(length(local_observations(mkenv())[1]), 2, num_agents(mkenv()); hidden = 16)
        @test ag1[1].actor.log_std != fresh.actor.log_std                  # the update moved the policy
        o = local_observations(mkenv())[1]
        @test ag1[1].actor(o) == ag1[1].actor.mean(o)                       # calling the policy gives its mean
        @test all(-1 .<= ag1[1].actor(o) .<= 1)
    end

    @testset "rho = 0 never touches the guidance" begin
        boom = (args...) -> error("guidance must not be built when rho = 0")
        s = sol(); s.guidance_builder = boom
        @test (DifferentialGamesMARL.train!(s, mkenv(); verbose = false); true)
        s = sol(); s.ρ = 0.5; s.guide_every = 2; s.guidance_builder = (ag, env, buf) -> nothing
        ag, h, ah, ev = DifferentialGamesMARL.train!(s, mkenv(); verbose = false)
        @test !isempty(ev.guide_log) && ev.guide_log[1][2] == "builder declined"
    end
end
