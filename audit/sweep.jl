# run the instance sets of the examples given as arguments (e.g. "JuMP:maxcut") and record
# the size, structure and solve statistics of each instance, one CSV row per instance
include(joinpath(@__DIR__, "..", "examples", "Examples.jl"))

using LinearAlgebra, SparseArrays, Test
import Random
import JuMP
import CliqueTrees
import Hypatia
using Hypatia: Cones, Solvers, Models
using .Examples
println("Hypatia at ", pathof(Hypatia), ", threads ", BLAS.get_num_threads())

const T = Float64
const opts = (verbose = false, iter_limit = 250, time_limit = parse(T, get(ENV, "TLIM", "900")))
const sets = split(get(ENV, "SETS", "minimal,fast,various"), ",")
const out = get(ENV, "OUT", "audit.csv")

cols = [:example, :model_type, :inst_set, :inst_num, :inst_data, :extender, :nondefaults,
    :n, :p, :q, :nu, :num_cones, :max_q, :cone_types, :nnzA, :nnzG, :densA, :densG,
    :psd_side, :prim_dens, :prim_ncliq, :prim_maxcliq, :prim_filldens,
    :dual_dens, :dual_ncliq, :dual_maxcliq, :dual_filldens,
    :status, :tests, :iters, :solve_time, :setup_time, :primal_obj, :rel_obj_diff,
    :x_viol, :y_viol, :z_viol]
isfile(out) || open(io -> println(io, join(cols, "|")), out, "w")

# density of the lower triangle, number of cliques, largest clique, density after extension
function pattern_stats(side, rows, cols)
    tot = side * (side + 1) / 2
    S = sparse(vcat(rows, 1:side), vcat(cols, 1:side), true, side, side, |)
    S = S .| S'
    dens = (nnz(S) + side) / 2 / tot
    dens > 0.95 && return (dens, 1, side, 1.0)
    (_, tree) = CliqueTrees.cliquetree(S; alg = CliqueTrees.MF())
    fill = 0
    for c in tree
        r = length(CliqueTrees.residual(c))
        s = length(c) - r
        fill += div(r * (r + 1), 2) + r * s
    end
    return (dens, length(tree), maximum(length, tree), fill / tot)
end

# positions (i, j) of the entries of a PSD cone vector
function tri_positions(side, is_complex)
    pos = Tuple{Int, Int}[]
    for j in 1:side, i in 1:j
        push!(pos, (j, i))
        is_complex && i != j && push!(pos, (j, i))
    end
    return pos
end

function structure(model)
    A = sparse(Matrix{T}(undef, 0, model.n))
    model.p > 0 && (A = sparse(model.A))
    G = model.G isa UniformScaling ? sparse(T(-1) * I, model.q, model.n) : sparse(model.G)
    dropzeros!(A); dropzeros!(G)
    dens(M) = isempty(M) ? NaN : nnz(M) / length(M)
    none = (NaN, 0, 0, NaN)
    (side, prim, dual) = (0, none, none)
    Gt = sparse(G')
    for (cone, idxs) in zip(model.cones, model.cone_idxs)
        if cone isa Cones.PosSemidefTri
            is_complex = cone.is_complex
            s = cone.side
            pos = tri_positions(s, is_complex)
        elseif cone isa Cones.PosSemidefTriSparse
            is_complex = cone.is_complex
            s = cone.side
            pos = Tuple{Int, Int}[]
            for (i, j) in zip(cone.row_idxs, cone.col_idxs)
                push!(pos, (i, j))
                is_complex && i != j && push!(pos, (i, j))
            end
        else
            continue
        end
        s > side || continue
        side = s
        length(pos) == length(idxs) || (println("bad length"); continue)
        nz = [k for (k, i) in enumerate(idxs) if
              !isempty(nzrange(Gt, i)) || !iszero(model.h[i])]
        prim = pattern_stats(s, first.(pos[nz]), last.(pos[nz]))
        # aggregate pattern of the dual slack, if the cone constrains variables directly
        dz = Int[]
        ok = true
        for (k, i) in enumerate(idxs)
            r = nzrange(Gt, i)
            if length(r) != 1 || !iszero(model.h[i])
                ok = false
                break
            end
            col = rowvals(Gt)[first(r)]
            if !iszero(model.c[col]) || !isempty(nzrange(A, col)) || length(nzrange(G, col)) > 1
                push!(dz, k)
            end
        end
        dual = ok ? pattern_stats(s, first.(pos[dz]), last.(pos[dz])) : none
    end
    return (; nnzA = nnz(A), nnzG = nnz(G), densA = dens(A), densG = dens(G), psd_side = side,
        prim_dens = prim[1], prim_ncliq = prim[2], prim_maxcliq = prim[3], prim_filldens = prim[4],
        dual_dens = dual[1], dual_ncliq = dual[2], dual_maxcliq = dual[3], dual_filldens = dual[4])
end

function run_one(mod, ex_type, inst)
    if mod == "JuMP"
        ext = length(inst) > 1 ? inst[2] : nothing
        nondef = length(inst) > 2 ? inst[3] : NamedTuple()
        setup_time = @elapsed (model, stats) = Examples.setup_model(
            ex_type{T}, inst[1], ext, merge(opts, nondef), Hypatia.Optimizer)
        solver = JuMP.backend(model).optimizer.model.optimizer.solver
        strc = structure(solver.orig_model)
        res = Ref{Any}(nothing)
        tests = "pass"
        try
            @testset "x" begin
                res[] = Examples.solve_check(model; test = true)
            end
        catch e
            e isa Test.TestSetException || rethrow()
            tests = "$(e.fail) fail $(e.error) error"
        end
        isnothing(res[]) && (res[] = Examples.process_result(solver.orig_model, solver)[1])
        return (; stats..., strc..., res[]..., setup_time, tests)
    else
        nondef = length(inst) > 1 ? inst[2] : NamedTuple()
        Random.seed!(1)
        setup_time = @elapsed begin
            ex = ex_type{T}(inst[1]...)
            model = Examples.build(ex)
        end
        stats = Examples.get_model_stats(model)
        strc = structure(model)
        solver = Solvers.Solver{T}(; merge(opts, nondef)...)
        Solvers.load(solver, model)
        Solvers.solve(solver)
        (st, sol) = Examples.process_result(model, solver)
        tests = "pass"
        try
            @testset "x" begin
                Examples.test_optimal(st, T)
                Examples.test_extra(ex, st, sol)
            end
        catch e
            e isa Test.TestSetException || rethrow()
            tests = "$(e.fail) fail $(e.error) error"
        end
        return (; stats..., strc..., st..., setup_time, tests)
    end
end

fmt(x::Float64) = string(round(x, sigdigits = 6))
fmt(x) = replace(string(x), "Main.Examples." => "", "Hypatia." => "")

for arg in ARGS
    (mod, name) = split(arg, ":")
    (ex_type, insts) = Examples.get_test_instances(String(mod), String(name))
    # a list of instance data given in the environment, instead of the sets
    haskey(ENV, "CASES") && (insts = Dict("cases" => [(c,) for c in eval(Meta.parse(ENV["CASES"]))]))
    for set in sets
        haskey(insts, set) || continue
        for (num, inst) in enumerate(insts[set])
            ext = mod == "JuMP" && length(inst) > 1 ? inst[2] : nothing
            nondef = mod == "JuMP" ? (length(inst) > 2 ? inst[3] : nothing) :
                     (length(inst) > 1 ? inst[2] : nothing)
            info = Dict{Symbol, Any}(:example => name, :model_type => mod, :inst_set => set,
                :inst_num => num, :inst_data => inst[1], :extender => ext, :nondefaults => nondef)
            println("RUN $arg $set $num $(inst[1]) $ext"); flush(stdout)
            try
                r = run_one(mod, ex_type, inst)
                for (k, v) in pairs(r)
                    info[k] = v
                end
            catch e
                info[:status] = "ERROR " * first(split(sprint(showerror, e), "\n"))
            end
            row = join([haskey(info, c) ? fmt(info[c]) : "" for c in cols], "|")
            println("ROW|", row); flush(stdout)
            open(io -> println(io, row), out, "a")
            GC.gc()
        end
    end
end
