# Package-quality checks that the General registry's rules and Julia's loader
# depend on: compat bounds for every dependency (registration requires them),
# no stale or missing dependencies, no method ambiguities, no type piracy,
# no undefined exports. The persistent-task check is skipped: it builds a
# fresh environment in a subprocess, which is slow and the package starts no tasks.

using Aqua

@testset "package quality (Aqua)" begin
    Aqua.test_all(DifferentialGamesMARL; persistent_tasks = false)
end
