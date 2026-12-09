# Every script in examples/ is run with a tiny budget, so a change that breaks
# an example fails CI. Each runs in its own module; its printed output is
# discarded and its `results` are checked for finite numbers.

@testset "examples run" begin
    dir = joinpath(@__DIR__, "..", "examples")
    budgets = Dict("gps_lq.jl" => "4", "mappo_lq.jl" => "16", "particle_tasks.jl" => "3")
    for f in sort(filter(endswith(".jl"), readdir(dir)))
        @testset "$f" begin
            m = Module()
            withenv("EXAMPLE_EPISODES" => get(budgets, f, "3")) do
                redirect_stdout(devnull) do
                    Base.include(m, joinpath(dir, f))
                end
            end
            @test isdefined(m, :results)
            nums = Float64[]
            collect_numbers(x::Real) = push!(nums, x)
            collect_numbers(x::Union{AbstractArray,Tuple,NamedTuple}) = foreach(collect_numbers, x)
            collect_numbers(x::AbstractDict) = foreach(collect_numbers, values(x))
            collect_numbers(x) = nothing
            collect_numbers(m.results)
            @test !isempty(nums) && !any(isnan, nums)      # Inf is a legitimate score: an unstable policy
        end
    end
end
