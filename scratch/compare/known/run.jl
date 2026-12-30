# usage: julia run.jl FIRST LAST [Float32]. Conic models with known answers for every cone type (gen.jl), judged in 256 bits (check.jl)
const FT = (length(ARGS) > 2 && ARGS[3] == "Float32") ? Float32 : Float64 # of the solver and its tolerances
include(joinpath(@__DIR__, "gen.jl"))
import Hypatia.Solvers
include(joinpath(@__DIR__, "..", "row.jl"))
function solve(M)
    model = Hypatia.Models.Model{FT}(FT.(M.c), FT.(M.A), FT.(M.b), FT.(M.G), FT.(M.h), Hypatia.Cones.Cone{FT}[hypatia(k, u, FT) for (k, u) in zip(M.ks, M.ud)])
    solver = Solvers.Solver{FT}(; verbose = false)
    Solvers.load(solver, model)
    Solvers.solve(solver)
    status = Symbol(Solvers.get_status(solver))
    iters = Solvers.get_num_iters(solver)
    Solvers.has_result(solver) || return (Claim(; status), iters)
    m = solver.model
    scales = if hasproperty(solver, :scaling)
        (q = solver.scaling; q === nothing ? (;) : (cs = q.x, bs = q.y, hs = q.z))
    else
        solver.used_rescaling ? (cs = solver.c_scale, bs = solver.b_scale, hs = solver.h_scale) : (;)
    end
    nrm(v) = norm(v, Inf)
    point = solver.point
    claim = Claim(; status, x = Solvers.get_x(solver), y = Solvers.get_y(solver), s = Solvers.get_s(solver), z = Solvers.get_z(solver),
        pobj = Solvers.get_primal_obj(solver), dobj = Solvers.get_dual_obj(solver), scales...,
        norms = (nrm(m.c), nrm(m.b), nrm(m.h)), off = m.obj_offset, its = collect(point.s), itz = collect(point.z))
    return (claim, iters)
end
(first_seed, last_seed) = parse.(Int, ARGS[1:2])
@assert 1 <= first_seed <= last_seed <= 10000
for name in [NAMES; "hard"], seed in first_seed:last_seed
    id = "$name $seed"
    try
        M = name == "hard" ? buildhard(seed) : build(name, seed)
        (C, iters) = try
            solve(M)
        catch e
            println(id, ": ", first(sprint(showerror, e), 200))
            (Claim(; status = :Error), 0)
        end
        (class, _, nums) = judge(M, C)
        p = hasproperty(C, :pobj) && C.status != :Error ? Float64(C.pobj) : NaN
        d = hasproperty(C, :dobj) && C.status != :Error ? Float64(C.dobj) : NaN
        row(FT == Float32 ? "known32" : "known", id, C.status, iters, p, d, get(nums, :value, nothing), class)
    catch e
        row(FT == Float32 ? "known32" : "known", id, "ERROR", 0, NaN, NaN, nothing, "error")
        println(id, ": ", first(sprint(showerror, e), 200))
    end
end
