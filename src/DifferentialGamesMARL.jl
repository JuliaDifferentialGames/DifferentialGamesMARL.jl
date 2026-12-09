# ============================================================================
# DifferentialGamesMARL.jl — main module
#
# Multi-agent reinforcement learning for the DifferentialGames.jl ecosystem:
# MADDPG and MAPPO learners with CommonRLInterface environments wrapping
# DifferentialGamesBase.jl GameProblems, a guided-policy-search bridge to
# DifferentialGamesBaseSolvers.jl's local LQ solvers (FNELQ/SFNELQ), and
# stationary LQ games on which learned policies can be scored exactly.
#
# Migrated and cleaned up from Alessandro-Work's MADDPG.jl package and
# sgnep/{GuidedPolicySearch.jl,gps_guidance.jl}. The stochastic-LQ problem
# type and solver (formerly sgnep/SGNEP.jl + SFNELQ.jl) now live upstream in
# DifferentialGamesBase.jl / DifferentialGamesBaseSolvers.jl — see those
# packages' docs/src/api/stochastic.md.
#
# Files (flat layout, one responsibility per file):
#   environment.jl             GameProblem -> CommonRLInterface wrapper
#   obstacles.jl                polygon obstacle geometry
#   cooperative_navigation.jl  benchmark task as a GameProblem
#   predator_prey.jl           benchmark task as a GameProblem
#   target_adversary.jl        keep-away and physical-deception tasks
#   networks.jl                actor and critic network builders (Flux)
#   replay_buffer.jl           shared experience replay
#   agent.jl                   per-agent networks + the MADDPG update step
#   solver.jl                  MADDPGSolver config + training loop
#   mappo.jl                   MAPPOSolver: MAPPO agents + training loop
#   guided_policy_search.jl    local LQ step (SinglePlayerLQR/DeterministicLQNash)
#   gps_guidance.jl            bridges the local step into MADDPGSolver guidance
#   lq_benchmark.jl            stationary LQ games: exact Nash gains, costs,
#                              best responses and exploitability
# ============================================================================

module DifferentialGamesMARL

using LinearAlgebra
using Random
using Statistics

import CommonRLInterface
using CommonRLInterface: AbstractEnv

# Import only what we use from DifferentialGamesBase. Do NOT blanket-`using`
# it — it exports `observe`, which collides with CommonRLInterface.observe.
using DifferentialGamesBase:
    GameProblem,
    DifferentialGame,
    PlayerSpec,
    PlayerObjective,
    NonlinearStageCost,
    NonlinearTerminalCost,
    SeparableDynamics,
    evaluate_dynamics,
    evaluate_stage_cost,
    evaluate_constraint,
    is_inequality,
    get_player,
    get_players,
    collision_avoidance,
    state_bounds,
    PrivateInequality
import DifferentialGamesBase

# Stochastic/common-belief extension: a POMDPs.jl POMDP + CommonRLInterface env for
# DifferentialGamesBase.StochasticGameProblem (see pomdp_interface.jl). Additive to this
# package's own CommonRLInterface.AbstractEnv usage above, per
# DifferentialGamesBase's own docs/src/api/stochastic.md roadmap (Phase 6).
import POMDPs
import POMDPTools

# Environment + tasks
export MADDPGEnv, cooperative_navigation, predator_prey, keep_away, physical_deception, reset_to!

# Polygon obstacles
export ConvexObstacle, polygon_obstacle, rectangle_obstacle,
       regular_polygon_obstacle, clearance, is_inside, min_width,
       obstacle_projection, obstacle_constraints, compose_projections,
       default_obstacles
export num_agents, joint_control_dim, local_observations

# Learner
export Agent, ReplayBuffer, Transition, MADDPGSolver, store!
export build_actor, build_critic, train!, select_actions, update_agents!
export MAPPOSolver, MAPPOAgent

# Guided policy search
export LocalGameSolver, SinglePlayerLQR, DeterministicLQNash, StochasticLQNash,
       LocalModel, LocalPolicies, GPSConfig,
       local_model, solve_local, local_exploitability,
       zero_control_nominal, affine_term_magnitude
export EulerDiscretization, euler_da, greedy_nominal, GuidanceLaw,
       build_guidance, gps_builder, nearest_step, guidance_diagnostics

# Stationary LQ benchmark games
export StationaryLQGame, li2026_lq, start_moment, lq_game_problem, lq_env,
       lq_closed_loop, lq_is_stable, lq_cost, lq_best_response, lq_exploitability,
       stationary_nash, lq_policy_gradient, gradient_play_stability,
       lq_probe_states, fit_linear_gains, fit_lq_model, StationaryGuidance,
       stationary_guidance_builder

include("environment.jl")
include("pomdp_interface.jl")
include("obstacles.jl")
include("cooperative_navigation.jl")
include("predator_prey.jl")
include("target_adversary.jl")
include("networks.jl")
include("replay_buffer.jl")
include("agent.jl")
include("solver.jl")
include("mappo.jl")
include("guided_policy_search.jl")
include("gps_guidance.jl")
include("lq_benchmark.jl")

end # module
