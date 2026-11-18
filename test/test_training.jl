# The MADDPG training loop: determinism, evaluation schedule, best-policy
# tracking, checkpoints, frozen opponents and the guidance hook. Short runs on
# the two-player stationary LQ game, so the whole file takes seconds.

using Random
using Serialization: deserialize

@testset "MADDPG training loop" begin
    g = li2026_lq()
    mkenv(seed) = lq_env(g; noise = 0.05, rng = MersenneTwister(1000 + seed))
    small(; kw...) = MADDPGSolver(; episodes = 6, warmup = 50, batch_size = 16, buffer_size = 2_000,
                                    eval_every = 3, n_eval_episodes = 2, hidden = 8, kw...)
    params(a) = DifferentialGamesMARL.Flux.trainables(a.actor)
    out(agents, x) = [a.actor(x) for a in agents]

    @testset "same seeds, same run" begin
        Random.seed!(1); a1, h1, ah1, e1 = train!(small(), mkenv(1); rng = Random.default_rng(), verbose = false)
        Random.seed!(1); a2, h2, ah2, e2 = train!(small(), mkenv(1); rng = Random.default_rng(), verbose = false)
        @test h1 == h2 && ah1 == ah2 && e1.rewards == e2.rewards
        @test all(params(a1[i]) == params(a2[i]) for i in 1:2)
        @test length(h1) == 6 && size(ah1) == (6, 2) && all(isfinite, h1)
        @test h1 ≈ vec(sum(ah1; dims = 2))
        # greedy evaluation at episode 1 and every eval_every episodes, from the
        # same held-out starts every time
        @test e1.episodes == [1, 3, 6]
        @test size(e1.rewards) == (3, 2)
        @test length(e1.eval_starts) == 2 && all(s -> s in g.starts, e1.eval_starts)
        @test e1.guide_log == Tuple{Int,String}[]           # ρ = 0: no guidance
    end

    @testset "best-policy tracking" begin
        Random.seed!(2); a, _, _, e = train!(small(), mkenv(2); rng = Random.default_rng(), verbose = false)
        @test e.best_episode in e.episodes
        @test e.best_score == maximum(vec(sum(e.rewards; dims = 2)))
        Random.seed!(2); b, _, _, f = train!(small(track_best = false), mkenv(2);
                                            rng = Random.default_rng(), verbose = false)
        x = [0.3, -0.2]
        @test out(b, x) == out(f.final_agents, x)           # without tracking: the last policy
    end

    @testset "checkpoints" begin
        dir = mktempdir()
        Random.seed!(3); _, _, _, e = train!(small(checkpoint_every = 3, checkpoint_dir = dir), mkenv(3);
                                             rng = Random.default_rng(), verbose = false)
        @test isfile(joinpath(dir, "eval_starts.jls"))
        @test isfile(joinpath(dir, "agents_ep000003.jls")) && isfile(joinpath(dir, "agents_ep000006.jls"))
        last = deserialize(joinpath(dir, "agents_ep000006.jls"))
        x = [0.1, 0.7]
        @test out(last, x) == out(e.final_agents, x)        # a checkpoint reloads to the same policy
        @test deserialize(joinpath(dir, "eval_starts.jls")) == e.eval_starts
    end

    @testset "frozen opponent" begin
        Random.seed!(4); base, _, _, _ = train!(small(), mkenv(4); rng = Random.default_rng(), verbose = false)
        Random.seed!(5); a, _, _, e = train!(small(track_best = false), mkenv(5); rng = Random.default_rng(),
                                            verbose = false, init_agents = base, frozen = [2])
        @test params(a[2]) == params(base[2])               # the frozen agent never moves
        @test params(a[1]) != params(base[1])               # the learner does
        @test_throws ArgumentError train!(small(), mkenv(6); verbose = false, frozen = [2])
        @test_throws ArgumentError train!(small(), mkenv(6); verbose = false, init_agents = base, frozen = [3])
    end

    @testset "guidance hook" begin
        # ρ = 0: the builder is never evaluated, so guided code costs nothing
        boom = (args...) -> error("guidance must not be built when ρ = 0")
        @test (train!(small(guidance_builder = boom), mkenv(7); verbose = false); true)

        # ρ > 0: the stationary builder fits the model from the replay buffer
        # and is rebuilt every guide_every episodes once warm-up is over
        s = small(episodes = 7, ρ = 0.5, guidance_builder = stationary_guidance_builder(g),
                  guide_every = 3)
        Random.seed!(8); _, h, _, e = train!(s, mkenv(8); rng = Random.default_rng(), verbose = false)
        @test [ep for (ep, _) in e.guide_log] == [4, 7]      # after warm-up (50 steps), episodes 1 + 3k
        @test all(st == "ok" for (_, st) in e.guide_log)
        @test all(isfinite, h)

        # a builder that throws is logged and training continues unguided
        bad = small(ρ = 0.5, guidance_builder = (a, env) -> error("no model"), guide_every = 3)
        _, h2, _, e2 = train!(bad, mkenv(9); verbose = false)
        @test !isempty(e2.guide_log) && all(startswith(st, "failed") for (_, st) in e2.guide_log)
        @test length(h2) == 6
    end
end
