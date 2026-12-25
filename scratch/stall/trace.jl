# where do the residuals of the directions stop: at rounding level, or because refinement fails?
include(joinpath(@__DIR__, "../../examples/Examples.jl"))
import Hypatia
using Main.Examples
const S = Hypatia.Solvers
println("Hypatia at ", pathof(Hypatia))

module Trace
import Hypatia.Solvers: Solvers, Stepper, Solver, solve_system, update_residual, refine_direction, apply_lhs, apply_lhs_k
import Hypatia.Cones
using LinearAlgebra, Printf
const MODE = Ref("plain"); const NDIR = Ref(0)

# sum of products, evaluated as if in twice the precision
@inline function two_sum(a, b); s = a + b; v = s - a; return (s, (a - (s - v)) + (b - v)); end
function addprod!(hi, lo, M, x, sign)
    M = Matrix(M)
    @inbounds for j in axes(M, 2), i in axes(M, 1)
        a = sign * M[i, j]; p = a * x[j]; e = fma(a, x[j], -p); (hi[i], f) = two_sum(hi[i], p); lo[i] += e + f
    end
end
addvec!(hi, lo, v, c) = @inbounds for i in eachindex(hi)
    p = v[i] * c; e = fma(v[i], c, -p); (hi[i], f) = two_sum(hi[i], p); lo[i] += e + f
end
# residual rhs - lhs * dir of the linear rows in twice the precision, of the cone rows as usual
function accurate_residual(st, so)
    m = so.model; d = st.dir; r = st.rhs; res = st.refinement.res
    update_residual(st, so)
    P = Solvers.Point(m); copyto!(P.vec, res)
    (hi, lo) = (copy(r.x), zero(r.x)); addprod!(hi, lo, m.G', d.z, -1.0); m.p > 0 && addprod!(hi, lo, m.A', d.y, -1.0); addvec!(hi, lo, m.c, -d.tau[]); P.x .= hi .+ lo
    (hi, lo) = (copy(r.z), zero(r.z)); addprod!(hi, lo, m.G, d.x, 1.0); addvec!(hi, lo, m.h, -d.tau[]); addvec!(hi, lo, d.s, 1.0); P.z .= hi .+ lo
    if m.p > 0
        (hi, lo) = (copy(r.y), zero(r.y)); addprod!(hi, lo, m.A, d.x, 1.0); addvec!(hi, lo, m.b, -d.tau[]); P.y .= hi .+ lo
    end
    copyto!(res, P.vec)
    return norm(res, Inf)
end
residual(st, so) = (MODE[] == "accurate" ? accurate_residual(st, so) : update_residual(st, so))
nrm(v) = norm(v, Inf)

function Solvers.get_directions(st::Stepper{Float64}, so::Solver{Float64})
    dir = st.dir; best = st.refinement.best; m = so.model
    solve_system(so.syssolver, so, dir, st.rhs)
    copyto!(best, dir.vec)
    first_norm = res_norm = residual(st, so)
    isnan(res_norm) && return false
    cycles = 0; is_slow = false
    while res_norm > so.res_norm_cutoff && !is_slow && cycles < 30
        refine_direction(st, so); cycles += 1
        new = residual(st, so)
        new < res_norm || (copyto!(dir.vec, best); break)
        copyto!(best, dir.vec)
        is_slow = (new > res_norm / (MODE[] == "patient" ? 1.05 : 10)); res_norm = new
    end
    so.worst_dir_res = max(so.worst_dir_res, res_norm)
    NDIR[] += 1
    if res_norm > so.res_norm_cutoff
        copyto!(dir.vec, best); accurate_residual(st, so); R = Solvers.Point(m); copyto!(R.vec, st.refinement.res)
        # rounding level of each row: the sum of the absolute values of its terms
        a(M) = abs.(Matrix(M)); u = eps()
        fx = a(m.G') * abs.(dir.z) .+ abs.(m.c) .* abs(dir.tau[]); m.p > 0 && (fx .+= a(m.A') * abs.(dir.y))
        fz = a(m.G) * abs.(dir.x) .+ abs.(m.h) .* abs(dir.tau[]) .+ abs.(dir.s)
        fs = maximum(k -> nrm(dir.dual_views[k]), eachindex(m.cones))
        @printf("DIR it %d nr %d target %.1e first %.1e final %.1e cycles %d | exact rows x %.1e y %.1e z %.1e tau %.1e s %.1e | rounding x %.1e z %.1e s %.1e | size dir x %.1e z %.1e s %.1e\n",
            so.num_iters, NDIR[], so.res_norm_cutoff, first_norm, res_norm, cycles, nrm(R.x), m.p > 0 ? nrm(R.y) : 0.0, nrm(R.z), abs(R.tau[]), nrm(R.s), u * nrm(fx), u * nrm(fz), u * fs, nrm(dir.x), nrm(dir.z), nrm(dir.s))
    end
    return true
end
end

insts = Examples.include(joinpath(@__DIR__, "../../benchmarks/standard/instances.jl"))
test_insts = Examples.get_test_instances()
num = parse(Int, ENV["INSTANCE"])
(model_type, example, inst) = insts[num]
ex_type = first(test_insts[model_type][example]){Float64}
run(options, verbose) = Examples.run_instance(ex_type, inst...; default_options = (; verbose, iter_limit = 400, options...), test = false, verbose = false)
run((; iter_limit = 2), false)
variants = ["plain" => (; reduce = false), "patient" => (; reduce = false), "accurate" => (; reduce = false), "plain" => (; reduce = false, syssolver = S.SymIndefDenseSystemSolver{Float64}())]
for (mode, options) in variants
    Trace.MODE[] = mode; Trace.NDIR[] = 0
    name = mode * (haskey(options, :syssolver) ? " symindef" : "")
    println("\n==== instance $num $example $name")
    try
        s = run(options, true)
        println("RESULT | $num | $name | $(s.status) | $(s.iters) | gap $(s.rel_obj_diff) | x $(s.x_viol) | y $(s.y_viol) | z $(s.z_viol) | time $(s.solve_time)")
    catch err
        println("RESULT | $num | $name | failed ", first(sprint(showerror, err), 300))
    end
    flush(stdout)
end
