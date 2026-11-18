# The guided-policy-search bridge: local LQ model -> FNELQ -> guidance law.
# On an LQ game the local model is exact, so the guidance law built around ANY
# nominal trajectory must reproduce the game's own feedback Nash policy.

using LinearAlgebra
using Random
import DifferentialGamesBase
using DifferentialGamesBaseSolvers: FNELQ

@testset "GPS bridge" begin
    n = 4
    game = DifferentialGamesBase.LQGameProblem(Matrix(0.95I(n)),
        [Matrix(1.0I(n))[:, 1:1], Matrix(1.0I(n))[:, 3:3]],
        [Matrix(1.0I(n)), Matrix(1.0I(n))], [fill(0.1, 1, 1), fill(0.1, 1, 1)],
        [Matrix(10.0I(n)), Matrix(10.0I(n))], [1.0, 0.0, -1.0, 0.0], 2.0; dt = 0.1)
    env = MADDPGEnv(game; discrete_dynamics = true, cost_state = :joint, action_limit = 2.0)
    Random.seed!(11)
    agents = [Agent(n, 1, 2; hidden = 8) for _ in 1:2]     # untrained: an arbitrary nominal

    @testset "guidance reproduces the game's feedback Nash policy" begin
        # WOULD FAIL IF the expansion, the discretisation choice, the offsets
        # between nominal and local coordinates, or the sign of α were wrong
        gl  = build_guidance(agents, env, DeterministicLQNash(); clamp_to = (-Inf, Inf))
        ref = DifferentialGamesBase.solve(game, FNELQ())
        N   = size(gl.Ustar[1], 2)
        @test N == 20
        for i in 1:2, t in 1:N
            @test gl.K[i][t] ≈ ref.strategy.gains[i][t] atol = 1e-8
            # in absolute coordinates the law is u = -K_t x: no leftover offset
            @test gl.Ustar[i][:, t] ≈ -ref.strategy.gains[i][t] * gl.Xbar[:, t] atol = 1e-8
        end
        # off the nominal the law stays affine with the same gain
        δ = [0.01, -0.02, 0.005, 0.0]
        for t in (1, 7, 20)
            x = gl.Xbar[:, t] .+ δ
            @test vec(gl([x], 1)) ≈ -ref.strategy.gains[1][t] * x atol = 1e-8
        end
    end

    @testset "clamping and diagnostics" begin
        gl = build_guidance(agents, env, DeterministicLQNash(); clamp_to = (-0.05, 0.05))
        far = [fill(10.0, n)]
        @test all(abs.(gl(far, 1)) .<= 0.05)
        d = guidance_diagnostics(gl, [gl.Xbar[:, 1], far[1]])
        @test d.max_dist > d.mean_dist >= 0
        @test all(0 .<= d.saturated_fraction .<= 1)
        @test nearest_step(gl, gl.Xbar[:, 5]) == (5, 0.0)
    end

    @testset "guided MADDPG run on the LQ game" begin
        solver = MADDPGSolver(; episodes = 15, warmup = 30, batch_size = 16, buffer_size = 1_000,
                                eval_every = 5, hidden = 8, ρ = 0.1, guide_every = 5,
                                guidance_builder = gps_builder(DeterministicLQNash(); clamp_to = (-2.0, 2.0)))
        _, h, _, e = train!(solver, env; rng = MersenneTwister(3), verbose = false)
        @test e.guide_log == [(6, "ok"), (11, "ok")]
        @test all(isfinite, h)
    end

    @testset "unported pieces fail loudly" begin
        lm = local_model(game, zeros(n, 21), zeros(2, 20))
        @test_throws ErrorException solve_local(StochasticLQNash(nothing), lm)
        @test_throws ErrorException solve_local(DeterministicLQNash(), lm; kl_bound = 1.0)
        @test_throws ErrorException solve_local(SinglePlayerLQR(), lm)    # two players
    end
end
