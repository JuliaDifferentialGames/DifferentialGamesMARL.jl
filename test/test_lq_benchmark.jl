# Stationary LQ benchmark games: every quantity a learned policy is scored by
# is checked against the theory it rests on, not against stored outputs.

using LinearAlgebra
using Random
import DifferentialGamesBase
using DifferentialGamesBaseSolvers: FNELQ

# a random three-player game with an open-loop stable A, for checks that should
# hold for any game and not only for the two-player benchmark
function random_lq(seed)
    rng = MersenneTwister(seed)
    n = 3
    A = randn(rng, n, n); A .*= 0.6 / maximum(abs, eigvals(A))
    B = [randn(rng, n, 1) for _ in 1:3]
    Q = [(M = 0.3 .* randn(rng, n, n); M * M' + 0.1I) for _ in 1:3]
    R = [fill(1.0 + rand(rng), 1, 1) for _ in 1:3]
    return StationaryLQGame(A, B, Q, R, [randn(rng, n) for _ in 1:3])
end

@testset "stationary LQ benchmark" begin
    g  = li2026_lq()
    Ks = stationary_nash(g)

    @testset "Nash gains of Li et al. (2026), Appendix A" begin
        # values computed independently in Python for the earlier study
        @test Ks[1] ≈ [0.813783 0.056272] atol = 1e-6
        @test Ks[2] ≈ [0.237259 0.023129] atol = 1e-6
        @test lq_is_stable(g, Ks)
    end

    @testset "coupled Riccati equations hold at the computed gains" begin
        # WOULD FAIL IF the iteration stopped early or the update formula were wrong
        for gm in (g, random_lq(1)), K in (stationary_nash(gm),)
            F = lq_closed_loop(gm, K)
            for i in eachindex(K)
                P  = DifferentialGamesMARL._dlyap(F, gm.Q[i] .+ K[i]' * gm.R[i] * K[i])
                Ai = gm.A .- sum(gm.B[j] * K[j] for j in eachindex(K) if j != i)
                @test K[i] ≈ (gm.R[i] .+ gm.B[i]' * P * gm.B[i]) \ (gm.B[i]' * P * Ai) atol = 1e-10
            end
        end
    end

    @testset "FNELQ from the stationary value reproduces the gains" begin
        # Cross-package check: with terminal costs equal to the stationary value
        # matrices, the finite-horizon solver's gains at every stage are the
        # stationary Nash gains (the value is a fixed point of the backward
        # recursion). WOULD FAIL IF either package's coupled Riccati step were wrong.
        for gm in (g, random_lq(2))
            K = stationary_nash(gm)
            F = lq_closed_loop(gm, K)
            P = [DifferentialGamesMARL._dlyap(F, gm.Q[i] .+ K[i]' * gm.R[i] * K[i]) for i in eachindex(K)]
            short = DifferentialGamesBase.LQGameProblem(gm.A, gm.B, gm.Q, gm.R, P,
                                                        copy(gm.starts[1]), 3.0; dt = 1.0)
            sol = DifferentialGamesBase.solve(short, FNELQ())
            for i in eachindex(K), k in 1:3
                @test sol.strategy.gains[i][k] ≈ K[i] atol = 1e-9
            end
        end
    end

    @testset "Nash certificate: zero exploitability exactly at the equilibrium" begin
        ε = lq_exploitability(g, Ks)
        @test all(abs.(ε) .< 1e-10)
        for i in 1:2
            Kb, Jb = lq_best_response(g, Ks, i)
            @test Kb ≈ Ks[i] atol = 1e-8                  # the best reply to K*_{-i} is K*_i
            @test Jb ≈ lq_cost(g, Ks, i) atol = 1e-10
        end
        # a deviation by one player makes that player exploitable: the check can fail
        Kp = [Ks[1] .+ [0.05 0.0], copy(Ks[2])]
        εp = lq_exploitability(g, Kp)
        @test εp[1] > 1e-6
        @test all(εp .>= -1e-12)                          # exploitability is never negative
        # an unstable policy is infinitely exploitable
        @test all(isinf, lq_exploitability(g, [[5.0 5.0], [5.0 5.0]]))
        @test lq_cost(g, [[5.0 5.0], [5.0 5.0]], 1) == Inf
    end

    @testset "closed-form cost agrees with summing a long rollout" begin
        # WOULD FAIL IF the Lyapunov equation, S0 or the cost convention were wrong
        for gm in (g, random_lq(3))
            K = stationary_nash(gm)
            F = lq_closed_loop(gm, K)
            for i in eachindex(K)
                M = gm.Q[i] .+ K[i]' * gm.R[i] * K[i]
                J = 0.0
                for x0 in gm.starts
                    x = copy(x0)
                    for _ in 1:3000
                        J += dot(x, M * x); x = F * x
                    end
                end
                @test lq_cost(gm, K, i) ≈ J / length(gm.starts) rtol = 1e-10
            end
        end
    end

    @testset "policy gradient matches finite differences" begin
        h  = 1e-6
        Kg = [Ks[1] .+ [0.1 -0.05], Ks[2] .- [0.05 0.02]]
        Kt = [Ks[1] .+ [0.03 0.01], Ks[2] .+ [-0.02 0.01]]
        for (ρ, pen) in ((0.0, :R), (0.5, :R), (0.5, :identity)), i in 1:2
            G  = lq_policy_gradient(g, Kt, i; ρ = ρ, Kg = Kg, penalty = pen)
            Gf = similar(G)
            for k in eachindex(Kt[i])
                Kp = deepcopy(Kt); Kp[i][k] += h
                Km = deepcopy(Kt); Km[i][k] -= h
                Gf[k] = (lq_cost(g, Kp, i; ρ = ρ, Kg = Kg, penalty = pen) -
                         lq_cost(g, Km, i; ρ = ρ, Kg = Kg, penalty = pen)) / 2h
            end
            @test G ≈ Gf rtol = 1e-6
        end
    end

    @testset "guided equilibria" begin
        Kg = [Ks[1] .+ [0.1 -0.05], Ks[2] .- [0.05 0.02]]
        dist(K) = sqrt(sum(sum(abs2, K[i] .- Ks[i]) for i in 1:2))
        prev = 0.0
        for ρ in (0.001, 0.01, 0.1, 1.0)
            Kρ = stationary_nash(g; ρ = ρ, Kg = Kg)
            # each player's guided cost is stationary in its own gain
            @test all(maximum(abs, lq_policy_gradient(g, Kρ, i; ρ = ρ, Kg = Kg)) < 1e-9 for i in 1:2)
            # the price of guidance: the guided equilibrium moves away from K* as ρ grows
            @test dist(Kρ) > prev
            prev = dist(Kρ)
        end
        # guidance toward the equilibrium itself costs nothing
        @test stationary_nash(g; ρ = 1.0, Kg = Ks)[1] ≈ Ks[1] atol = 1e-9
        # with R_i = 0.01 I, the unweighted penalty at ρ is the R-weighted one at 100ρ
        Ku = stationary_nash(g; ρ = 0.001, Kg = Kg, penalty = :identity)
        Kw = stationary_nash(g; ρ = 0.1,   Kg = Kg, penalty = :R)
        @test Ku[1] ≈ Kw[1] atol = 1e-10
        @test Ku[2] ≈ Kw[2] atol = 1e-10
        @test_throws ArgumentError stationary_nash(g; ρ = 0.1)
    end

    @testset "gradient-play step limit" begin
        # Local stability of simultaneous gradient play needs η < 2Re(μ)/|μ|² for
        # every eigenvalue μ of the pseudo-gradient Jacobian. At K* the slowest
        # pair is 4.39e-5 ± 0.0188i and the limit is 0.249 (independent Python
        # analysis); R-weighted guidance at ρ = 0.001 toward a nearby guide
        # raises it, which is the stabilising effect guidance is used for.
        μ, η = gradient_play_stability(g, Ks)
        s = μ[argmin(real.(μ))]
        @test real(s) ≈ 4.3878e-5 rtol = 0.01
        @test abs(imag(s)) ≈ 0.018781 rtol = 0.01
        @test η ≈ 0.249 atol = 0.002
        Kg = [[0.7117 0.0434], [0.3093 0.0325]]
        Kρ = stationary_nash(g; ρ = 0.001, Kg = Kg)
        _, ηρ = gradient_play_stability(g, Kρ; ρ = 0.001, Kg = Kg)
        @test ηρ ≈ 0.336 atol = 0.002
    end

    @testset "linear-gain fit recovers linear actors exactly" begin
        X = lq_probe_states(g)
        @test size(X) == (2, 512)
        @test X[:, 1] == g.starts[1] && X[:, 2] == g.starts[2]
        @test lq_probe_states(g) == X                       # fixed: same arguments, same states
        Kt = [[0.5 -0.2], [0.1 0.3]]
        agents = [(actor = x -> -Kt[i] * x,) for i in 1:2]
        Kh, r2 = fit_linear_gains(agents, X)
        @test Kh[1] ≈ Kt[1] atol = 1e-12
        @test Kh[2] ≈ Kt[2] atol = 1e-12
        @test all(r2 .≈ 1)
        # an offset the linear law cannot express lowers r2
        Kh2, r2b = fit_linear_gains([(actor = x -> -Kt[1] * x .+ 0.3,), agents[2]], X)
        @test r2b[1] < 0.99 && r2b[2] ≈ 1
    end

    @testset "environment" begin
        env = lq_env(g; noise = 0.0, rng = MersenneTwister(1))
        reset!(env)
        x = copy(observe(env))
        @test x in g.starts
        u = [0.2, -0.1]
        r = act!(env, u)
        # the state follows x' = A x + B1 u1 + B2 u2, and the reward is minus
        # DifferentialGamesBase's LQ stage cost, ½(x''Q_i x' + u_i'R_i u_i) at
        # the post-step state
        xn = g.A * x .+ g.B[1] * u[1:1] .+ g.B[2] * u[2:2]
        @test observe(env) ≈ xn
        @test r[1] ≈ -0.5 * (dot(xn, g.Q[1] * xn) + 0.01 * u[1]^2)
        @test r[2] ≈ -0.5 * (dot(xn, g.Q[2] * xn) + 0.01 * u[2]^2)
        @test length(local_observations(env)[1]) == 2     # every agent sees the full state
        n = 0
        reset!(env); while !terminated(env); act!(env, zeros(2)); n += 1; end
        @test n == 50
        # a long noise-free episode under u = -K* x returns -½(x0'P_i x0 - x0'Q_i x0):
        # the environment and the closed-form machinery describe the same game
        long = lq_env(g; N = 400, noise = 0.0, rng = MersenneTwister(2))
        reset!(long); x0 = copy(observe(long)); ret = zeros(2)
        while !terminated(long)
            x = observe(long)
            ret .+= act!(long, vcat(-Ks[1] * x, -Ks[2] * x))
        end
        F = lq_closed_loop(g, Ks)
        for i in 1:2
            P = DifferentialGamesMARL._dlyap(F, g.Q[i] .+ Ks[i]' * g.R[i] * Ks[i])
            @test ret[i] ≈ -0.5 * (dot(x0, P * x0) - dot(x0, g.Q[i] * x0)) rtol = 1e-10
        end
    end

    @testset "stationary guidance from a fitted model" begin
        # transitions of the true, noise-free dynamics: the fitted model is exact,
        # so the guidance gains are the true Nash gains
        rng = MersenneTwister(4)
        buf = ReplayBuffer(10_000)
        for _ in 1:200
            x  = randn(rng, 2)
            u1, u2 = randn(rng, 1), randn(rng, 1)
            xn = g.A * x .+ g.B[1] * u1 .+ g.B[2] * u2
            store!(buf, Transition([x, x], [u1, u2], [0.0, 0.0], [xn, xn], false, x))
        end
        Ah, Bh = fit_lq_model(buf, g)
        @test Ah ≈ g.A atol = 1e-10
        @test Bh[1] ≈ g.B[1] atol = 1e-10
        guide = stationary_guidance_builder(g)(nothing, nothing, buf)
        @test guide isa StationaryGuidance
        @test guide.K[1] ≈ Ks[1] atol = 1e-8
        @test guide([[0.1, 0.2]], 1) ≈ -Ks[1] * [0.1, 0.2] atol = 1e-8
        @test guide([[100.0, 0.0]], 1) == fill(-1.0, 1, 1)  # clamped to the action range
        # too little data: the builder declines rather than guessing
        short = ReplayBuffer(100)
        store!(short, Transition([zeros(2), zeros(2)], [[0.0], [0.0]], [0.0, 0.0],
                                 [zeros(2), zeros(2)], false, zeros(2)))
        @test stationary_guidance_builder(g)(nothing, nothing, short) === nothing
    end
end
