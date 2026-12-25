# usage: compare.jl <out>. The same small models with every system solver: status, iterations, objective and time per solve
using LinearAlgebra, SparseArrays, Logging, Random; import Hypatia
const S = Hypatia.Solvers; const C = Hypatia.Cones; const M = Hypatia.Models
println(pathof(Hypatia)); Logging.disable_logging(Logging.Warn); BLAS.set_num_threads(1)
rng = MersenneTwister(1)
function models(T)
    out = Any[]
    n = 12; A = T.(rand(rng, -3:3, 4, n)); x0 = T.(1 .+ rand(rng, 0:3, n)); y0 = T.(rand(rng, -2:2, 4))
    push!(out, ("lp", A'y0 .+ 1, A, A * x0, -Matrix{T}(I, n, n), zeros(T, n), C.Cone{T}[C.Nonnegative{T}(n)]))
    G = T.(rand(rng, -2:2, 6, 3)); G[1, :] .= 0
    push!(out, ("soc", T[1, 2, 0], T[1 1 1], T[3], G, vcat(T(20), ones(T, 5)), C.Cone{T}[C.EpiNormEucl{T}(6)]))
    push!(out, ("infdual", T[1, 1, 1], zeros(T, 0, 3), T[], -Matrix{T}(I, 3, 3), T[0, 1, -1], C.Cone{T}[C.EpiNormInf{T, T}(3, use_dual = true)]))
    push!(out, ("exp", T[1, 1, 0], T[0 1 0; 0 0 1], T[2, 3], -Matrix{T}(I, 3, 3), zeros(T, 3), C.Cone{T}[C.HypoPerLog{T}(3)]))
    push!(out, ("logdual", T[2, 1, 1], T[1 0 0], T[-1], -Matrix{T}(I, 3, 3), zeros(T, 3), C.Cone{T}[C.HypoPerLog{T}(3, use_dual = true)]))
    q = 10; Gp = -T.(rand(rng, -1:1, q, 5)); hp = zeros(T, q); hp[[1, 3, 6, 10]] .= 4
    push!(out, ("psd", -Gp' * hp ./ 4, zeros(T, 0, 5), T[], Gp, hp, C.Cone{T}[C.PosSemidefTri{T, T}(q)]))
    push!(out, ("infeas", T[1, 0], T[1 1], T[-1], -Matrix{T}(I, 2, 2), zeros(T, 2), C.Cone{T}[C.Nonnegative{T}(2)]))
    return out
end
names_ = (:NaiveDense, :NaiveSparse, :NaiveIndirect, :NaiveElimDense, :NaiveElimScaled, :NaiveElimSparse, :NaiveElimIndirect, :SymIndefDense, :SymIndefSparse, :SymIndefIndirect, :QRCholDense)
open(ARGS[1], "w") do io
    for T in (Float64, BigFloat), (name, c, A, b, G, h, cones) in models(T), sys in names_
        scaled = (sys == :NaiveElimScaled)
        f = Symbol(scaled ? :NaiveElimDense : sys, :SystemSolver)
        isdefined(S, f) || continue
        T == BigFloat && (occursin("Sparse", string(sys)) || occursin("Indirect", string(sys))) && continue
        local res
        for rep in 1:2
            ss = scaled ? getfield(S, f){T}(use_inv_hess = false) : getfield(S, f){T}()
            s = S.Solver{T}(; verbose = false, syssolver = ss, reduce = false)
            res = try
                S.load(s, M.Model{T}(copy(c), copy(A), copy(b), copy(G), copy(h), deepcopy(cones))); S.solve(s)
                (s.status, s.num_iters, round(Float64(S.get_primal_obj(s)), sigdigits = 7), s.solve_time)
            catch e
                (first(split(sprint(showerror, e), '\n'), 2), 0, 0, 0.0)
            end
        end
        println(io, T, " ", name, " ", sys, " ", res[1], " ", res[2], " ", res[3], " | ", round(1000 * res[4], digits = 2)); flush(io)
    end
end
