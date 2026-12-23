# whole solves: as before (one group, two solves per column), with groups of cones by nonzero
# columns, and with groups and the sparse root; interleaved, after a warm-up of every arm
using LinearAlgebra, SparseArrays, Printf, Random
(tree, shard, nshards) = (ARGS[1], parse(Int, ARGS[2]), parse(Int, ARGS[3]))
include(joinpath(tree, "examples", "Examples.jl"))
const E = Examples
import Hypatia
import Hypatia: Cones, Models, Solvers
const C = Cones; const S = Solvers; const T = Float64
println("pathof ", pathof(Hypatia), " threads ", BLAS.get_num_threads(), " julia ", VERSION, " cpu ", Sys.cpu_info()[1].model)
const ARM = Ref(:one)
const TWO = Ref(0); const SPARSE = Ref(0)
# the package's function with a switch
function S.group_cones(GQ2::AbstractMatrix{T}, cone_idxs::Vector{UnitRange{Int}}) where {T <: Real}
    n = size(GQ2, 2)
    ARM[] == :one && return [S.ConeGroup(collect(eachindex(cone_idxs)), collect(1:n), GQ2, cone_idxs)]
    D = Dict{Tuple{Int, Vector{Int}}, Vector{Int}}()
    for (k, idxs) in enumerate(cone_idxs)
        cols = findall(j -> any(!iszero, view(GQ2, idxs, j)), 1:n)
        push!(get!(D, (0, cols), Int[]), k)
    end
    first_ks = Int[]; groups = S.ConeGroup{T}[]
    for ((_, cols), ks) in D
        q = sum(length, cone_idxs[ks])
        if (q + 25) * abs2(length(cols)) >= q * abs2(n)
            append!(first_ks, ks)
        elseif !isempty(cols)
            rows = reduce(vcat, cone_idxs[ks])
            push!(groups, S.ConeGroup(ks, cols, GQ2[rows, cols], S.stack_idxs(cone_idxs[ks])))
        end
    end
    sort!(groups, by = g -> first(g.cone_idxs)); sort!(first_ks)
    return pushfirst!(groups, S.ConeGroup(first_ks, collect(1:n), GQ2, cone_idxs[first_ks]))
end

const newroot = which(C.sqrt_hess_prod!, (Matrix{T}, Matrix{T}, C.PosSemidefTri{T, T}))
@assert occursin("possemideftri", string(newroot.file))
# the package's new method, renamed
include_string(Main, let s = read(joinpath(pkgdir(Hypatia), "src", "Cones", "possemideftri.jl"), String)
    a = findfirst("function sqrt_hess_prod!(", s)[1]; b = findfirst("function inv_sqrt_hess_prod!(", s)[1]
    body = replace(s[a:(b - 1)], "sqrt_hess_prod!" => "sparse_root!", "is_feas" => "C.is_feas", "svec_to_smat!" => "C.svec_to_smat!", "smat_to_svec!" => "C.smat_to_svec!",
        "copytri!" => "LinearAlgebra.copytri!", "PosSemidefTri{" => "C.PosSemidefTri{", "RealOrComplex" => "Hypatia.RealOrComplex")
    replace(body, "C.C." => "C.")
end)
function C.sqrt_hess_prod!(prod::AbstractVecOrMat, arr::AbstractVecOrMat, cone::C.PosSemidefTri{T, R}) where {T <: Real, R <: Hypatia.RealOrComplex{T}}
    ARM[] == :sparse && (SPARSE[] += 1; return sparse_root!(prod, arr, cone))
    TWO[] += 1; U = cone.fact_mat.U
    @inbounds for i in 1:size(arr, 2)
        C.svec_to_smat!(cone.mat4, view(arr, :, i), cone.rt2); LinearAlgebra.copytri!(cone.mat4, 'U', true)
        rdiv!(cone.mat4, U); ldiv!(U', cone.mat4); C.smat_to_svec!(view(prod, :, i), cone.mat4, cone.rt2)
    end
    return prod
end
function getmodel(mod, ty, inst)
    if mod == "JuMP"
        ext = length(inst) > 1 ? inst[2] : nothing
        mm = E.setup_model(ty{T}, inst[1], ext, (; verbose = false), Hypatia.Optimizer)[1]
        o = E.JuMP.backend(mm).optimizer.model
        while !(o isa Hypatia.Optimizer); o = hasproperty(o, :model) ? o.model : o.optimizer; end
        return o.solver.orig_model
    end
    E.Random.seed!(1); return E.build(ty{T}(inst[1]...))
end
function run1(m, arm; iter_limit = 250)
    ARM[] = arm; TWO[] = SPARSE[] = 0
    s = S.Solver{T}(; verbose = false, iter_limit, time_limit = 200.0); S.load(s, m); GC.gc(false)
    t = @elapsed S.solve(s)
    @assert arm == :sparse ? TWO[] == 0 : SPARSE[] == 0
    return (t, s)
end
insts = E.get_test_instances(); arms = (:one, :groups, :sparse)
for (c, line) in enumerate(eachline(joinpath(@__DIR__, "covered.txt")))
    mod1(c, nshards) == shard || continue
    (mod, ex, set, i, est) = split(line)
    try
        (ty, d) = insts[mod][ex]; m = getmodel(mod, ty, d[set][parse(Int, i)])
        reps = parse(Float64, est) > 8 ? 1 : 3
        foreach(a -> run1(deepcopy(m), a; iter_limit = 2), arms)
        R = Dict(a => Any[] for a in arms)
        for r in 1:reps, a in (isodd(r) ? arms : reverse(arms)); push!(R[a], run1(deepcopy(m), a)); end
        b(a) = R[a][argmin(first.(R[a]))]
        (t0, s0) = b(:one)
        @printf("ZS %s %s %s %s n %d reps %d t %.4f upsys %.4f it %d %s |", mod, ex, set, i, s0.model.n, reps, t0, s0.time_upsys, s0.num_iters, s0.status)
        for a in (:groups, :sparse)
            (t, s) = b(a)
            @printf(" %s %.2fx t %.4f upsys %.4f it %d %s groups %d objdiff %.0e |", a, t0 / t, t, s.time_upsys, s.num_iters, s.status, length(s.syssolver.cone_groups), abs(s.primal_obj - s0.primal_obj) / (1 + abs(s0.primal_obj)))
        end
        println()
    catch err
        println("FAIL $line ", sprint(showerror, err)[1:min(end, 200)])
    end
    flush(stdout)
end
