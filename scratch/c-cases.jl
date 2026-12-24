# a cone Hessian that cannot be factorized: at the initial point for every system solver, and the model with
# large slacks and SymIndefSparse
import Hypatia
using LinearAlgebra, Logging
const S = Hypatia.Solvers; const C = Hypatia.Cones; const M = Hypatia.Models
println("PATH ", pathof(Hypatia))
function run(name, T, c, G, h, cones, sy; stepper = S.CombinedStepper{T}())
    s = S.Solver{T}(; verbose = false, stepper, syssolver = sy{T}())
    r = with_logger(NullLogger()) do; redirect_stdout(devnull) do
        S.load(s, M.Model{T}(c, zeros(T, 0, length(c)), T[], G, h, C.Cone{T}[cones...]))
        try S.solve(s); string((s.status, s.num_iters, Float64(s.primal_obj))) catch e; "THROWS " * first(sprint(showerror, e), 60) * " status " * string(s.status) end
    end; end
    println(rpad(name, 28), rpad(T, 9), rpad(nameof(sy), 30), rpad(nameof(typeof(stepper)), 20), r)
end
dense = (S.SymIndefDenseSystemSolver, S.NaiveElimDenseSystemSolver, S.QRCholDenseSystemSolver, S.NaiveDenseSystemSolver)
sparse = (S.SymIndefSparseSystemSolver, S.NaiveElimSparseSystemSolver, S.NaiveSparseSystemSolver)
I4(T) = Matrix{T}(I, 4, 4)
E(T) = (X = zeros(T, 4, 4); X[1, 2] = X[2, 1] = 1; X)
for T in (Float64, BigFloat), sy in (T == Float64 ? (dense..., sparse...) : dense)
    run("almost equal matrices", T, T[1], T[-1; 0;;], T[1, 0], [C.LinMatrixIneq{T, T}([I4(T), I4(T) + T(1e-20) * E(T)])], sy)
    run("equal matrices", T, T[1], T[-1; 0;;], T[1, 0], [C.LinMatrixIneq{T, T}([I4(T), I4(T)])], sy)
    run("WSOSInterpEpiNormOne", T, T[1], T[-1; 0; 0; 0;;], T[1, 1, 0, 0], [C.WSOSInterpEpiNormOne{T}(2, 2, [ones(T, 2, 1)])], sy)
end
T = Float64
G4 = T[1; -2; 2; -1;;]
for M0 in (1e5, 1e6, 1e7, 1e8), st in (S.CombinedStepper{T}(), S.PredOrCentStepper{T}())
    run("large slacks $M0", T, T[-3], G4, M0 * T[1, 1, -1, 0.5] + vec(G4), [C.EpiNormInf{T, T}(4)], S.SymIndefSparseSystemSolver; stepper = st)
end
