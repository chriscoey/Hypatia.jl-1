# which columns of G are structured, per cone, after rescaling, preprocessing and reduction
# usage: census.jl <tree> <native|JuMP> <shard> <nshards> [sets]
using LinearAlgebra, SparseArrays, Printf, Random
(tree, mod, shard, nshards) = (ARGS[1], ARGS[2], parse(Int, ARGS[3]), parse(Int, ARGS[4]))
sets = length(ARGS) > 4 ? split(ARGS[5], ",") : ["minimal", "fast", "various"]
include(joinpath(tree, "examples", "Examples.jl"))
const E = Examples
import Hypatia
import Hypatia: Cones, Models, Solvers
const C = Cones
const S = Solvers
println("pathof ", pathof(Hypatia), " threads ", BLAS.get_num_threads(), " julia ", VERSION)
const T = Float64

# ---- timers: the same function body as the package, with the parts timed per cone ----
const TR = Dict{Int, Float64}() # root or Hessian products
const TS = Ref(0.0) # outer product of all roots
function S.update_lhs_fact(syssolver::S.QRCholDenseSystemSolver{T}, solver::S.Solver{T}) where {T <: Real}
    model = solver.model
    lhs = syssolver.lhs_sub.data
    cones = model.cones
    use = syssolver.use_sqrt_hess_cones
    HGQ2 = syssolver.HGQ2
    (GQ2_k, HGQ2_k) = (syssolver.GQ2_k, syssolver.HGQ2_k)
    nmp = size(lhs, 1)
    for k in eachindex(cones)
        use[k] = C.use_sqrt_hess_oracles(nmp, cones[k])
    end
    if any(use)
        idx = 1
        for k in eachindex(cones)
            use[k] || continue
            cone_k = cones[k]
            q_k = length(model.cone_idxs[k])
            @views prod_k = HGQ2[idx:(idx + q_k - 1), :]
            t = @elapsed if C.use_dual_barrier(cone_k)
                C.inv_sqrt_hess_prod!(prod_k, GQ2_k[k], cone_k)
            else
                C.sqrt_hess_prod!(prod_k, GQ2_k[k], cone_k)
            end
            TR[k] = get(TR, k, 0.0) + t
            idx += q_k
        end
        TS[] += @elapsed @views S.outer_prod!(HGQ2[1:(idx - 1), :], lhs, true, false)
    else
        fill!(lhs, 0)
    end
    for k in eachindex(cones)
        use[k] && continue
        t = @elapsed begin
            S.block_hess_prod!(HGQ2_k[k], GQ2_k[k], cones[k])
            mul!(lhs, GQ2_k[k]', HGQ2_k[k], true, true)
        end
        TR[k] = get(TR, k, 0.0) + t
    end
    solver.time_upfact += @elapsed syssolver.fact = S.posdef_fact_copy!(syssolver.lhs_sub_fact, syssolver.lhs_sub)
    return
end

# row (i, j) of each svec entry
function svec_pairs(side, iscomplex)
    P = Tuple{Int, Int}[]
    for j in 1:side
        for i in 1:(j - 1)
            push!(P, (i, j)); iscomplex && push!(P, (i, j))
        end
        push!(P, (j, j))
    end
    return P
end
ispsd(c) = c isa C.PosSemidefTri || c isa C.PosSemidefTriSparse
side_of(c) = hasproperty(c, :side) ? c.side : 0
shortname(c) = string(nameof(typeof(c))) * (c isa C.PosSemidefTriSparse ? "_" * string(nameof(typeof(c).parameters[1])) : "") *
    ((hasproperty(c, :is_complex) && c.is_complex) ? "_C" : "")

function analyze(model)
    G = Matrix(model.G)
    n = size(G, 2)
    rows = Dict{String, Any}()
    zero_all = 0
    for (k, cone) in enumerate(model.cones)
        Gk = G[model.cone_idxs[k], :]
        q = size(Gk, 1)
        d = side_of(cone)
        P = cone isa C.PosSemidefTri ? svec_pairs(d, cone.is_complex) :
            cone isa C.PosSemidefTriSparse ? nothing : nothing
        (z, u, u_tol, sp, r1, r1n) = (0, 0, 0, 0, 0, 0)
        nnz_tot = 0; sup_tot = 0
        froot_sp = 0.0
        cols = findall(j -> any(!iszero, view(Gk, :, j)), 1:n)
        z = n - length(cols)
        for (c, j) in enumerate(cols)
            g = view(Gk, :, j)
            mx = maximum(abs, g)
            m = count(!iszero, g)
            nnz_tot += m
            u += (m == 1)
            u_tol += (count(x -> abs(x) > 1e-13 * mx, g) == 1)
            if P !== nothing
                I = findall(!iszero, g)
                r = length(union(Set(first.(P[I])), Set(last.(P[I]))))
                sup_tot += r
                sp += (4r <= d)
                froot_sp += min(2.0 * d^3, 2.0 * d * r^2 + 1.0 * d^2 * r)
                if c <= 30 && d <= 120
                    M = zeros(cone.is_complex ? ComplexF64 : Float64, d, d)
                    C.svec_to_smat!(M, collect(g), sqrt(2.0))
                    ev = abs.(eigvals(Hermitian(M, :U)))
                    r1n += 1
                    r1 += (count(>(1e-9 * maximum(ev)), ev) == 1)
                end
            end
        end
        nz = n - z
        key = shortname(cone)
        e = get!(rows, key, (; cnt = Ref(0), q = Ref(0), d = Ref(0), nz = Ref(0), z = Ref(0), u = Ref(0), ut = Ref(0), sp = Ref(0),
            r1 = Ref(0), r1n = Ref(0), nnz = Ref(0), sup = Ref(0), fr = Ref(0.0), fs = Ref(0.0), frz = Ref(0.0), fsz = Ref(0.0), frs = Ref(0.0), ks = Int[]))
        cx = cone isa C.PosSemidefTri && cone.is_complex ? 4.0 : 1.0
        e.cnt[] += 1; e.q[] += q; e.d[] = max(e.d[], d); e.nz[] += nz; e.z[] += z; e.u[] += u; e.ut[] += u_tol; e.sp[] += sp
        e.r1[] += r1; e.r1n[] += r1n; e.nnz[] += nnz_tot; e.sup[] += sup_tot
        e.fr[] += cx * 2.0 * d^3 * n; e.fs[] += 1.0 * q * n^2; e.frz[] += cx * 2.0 * d^3 * nz; e.fsz[] += 1.0 * q * nz^2; e.frs[] += cx * froot_sp
        push!(e.ks, k)
    end
    return rows
end

function run1(m)
    empty!(TR); TS[] = 0.0
    s = S.Solver{T}(; verbose = false, time_limit = 90.0, iter_limit = 250)
    S.load(s, m); GC.gc(false)
    t = @elapsed S.solve(s)
    return (t, s)
end

count_i = Ref(0)
for (ex, (ex_type, ex_insts)) in E.get_test_instances()[mod], set in sets
    haskey(ex_insts, set) || continue
    for (i, inst) in enumerate(ex_insts[set])
        count_i[] += 1
        mod1(count_i[], nshards) == shard || continue
        try
            local m
            if mod == "JuMP"
                ext = length(inst) > 1 ? inst[2] : nothing
                mm = E.setup_model(ex_type{T}, inst[1], ext, (; verbose = false), Hypatia.Optimizer)[1]
                o = E.JuMP.backend(mm).optimizer.model
                while !(o isa Hypatia.Optimizer)
                    o = hasproperty(o, :model) ? o.model : o.optimizer
                end
                m = o.solver.orig_model
            else
                E.Random.seed!(1); m = E.build(ex_type{T}(inst[1]...))
            end
            (t, s) = run1(deepcopy(m))
            t < 10 && ((t, s) = run1(deepcopy(m)))
            if !(s.syssolver isa S.QRCholDenseSystemSolver) || s.status in (S.PrimalInconsistent, S.DualInconsistent)
                println("SKIP $mod $ex $set $i ", s.status); continue
            end
            sm = s.model
            qsqrt = sum(length(sm.cone_idxs[k]) for k in eachindex(sm.cones) if s.syssolver.use_sqrt_hess_cones[k]; init = 0)
            allz = count(k -> true, sm.cones)
            @printf("INST %s %s %s %d n %d p %d q %d red %d cones %d it %d %s t %.4f upsys %.4f fact %.4f syrk %.4f roots %.4f dir %.4f search %.4f nnzG %.4f\n", mod, ex, set, i, m.n, m.p, m.q, sm.n - sm.p, length(sm.cones),
                s.num_iters, s.status, t, s.time_upsys, s.time_upfact, TS[], sum(values(TR); init = 0.0), s.time_getdir, s.time_search, count(!iszero, sm.G) / max(1, length(sm.G)))
            for (key, e) in analyze(sm)
                tr = sum(get(TR, k, 0.0) for k in e.ks)
                qs = sum(length(sm.cone_idxs[k]) for k in e.ks if s.syssolver.use_sqrt_hess_cones[k]; init = 0)
                ts = qsqrt > 0 ? TS[] * qs / qsqrt : 0.0
                @printf("CONE %s %s %s %d %s cnt %d q %d d %d nz %d z %d unit %d unittol %d sparse %d r1 %d/%d nnz %d sup %d fr %.3e fs %.3e frz %.3e fsz %.3e frs %.3e troot %.4f tsyrk %.4f\n", mod, ex, set, i, key, e.cnt[], e.q[], e.d[], e.nz[], e.z[],
                    e.u[], e.ut[], e.sp[], e.r1[], e.r1n[], e.nnz[], e.sup[], e.fr[], e.fs[], e.frz[], e.fsz[], e.frs[], tr, ts)
            end
        catch err
            println("FAIL $mod $ex $set $i ", sprint(showerror, err)[1:min(end, 200)])
        end
        flush(stdout)
    end
end
