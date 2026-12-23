# solves of the example models with one build: solves.jl <chunk> <nchunks>
include("insts.jl")
nr(r, d) = isempty(r) ? 0.0 : norm(r, Inf) / (1 + norm(d, Inf))
function residual(m, s)
    s.has_result || return (NaN, NaN)
    (x, y, z, sl) = (S.get_x(s), S.get_y(s), S.get_z(s), S.get_s(s))
    (p, d) = (dot(m.c, x), -dot(m.b, y) - dot(m.h, z))
    return (max(nr(m.c + m.A' * y + m.G' * z, m.c), nr(m.A * x - m.b, m.b), nr(m.G * x + sl - m.h, m.h)), abs(p - d) / (1 + abs(p)))
end
function solves(name, m0)
    for (nm, mk) in (("dense", () -> S.QRCholDenseSystemSolver{Float64}()), ("sparse", () -> S.SymIndefSparseSystemSolver{Float64}()))
        nm == "sparse" && m0.n + m0.p + m0.q > 3000 && continue
        best = nothing
        for rep in 1:3
            s = S.Solver{Float64}(; verbose = false, time_limit = 60, syssolver = mk())
            S.load(s, fresh(m0)); GC.gc(false)
            al = @allocated S.solve(s)
            t = (s.solve_time, s.time_initx, s.time_inity, s.time_loadsys)
            rep > 1 && (best === nothing || t[1] < best[1][1]) && (best = (t, al, s))
            rep == 1 && s.solve_time > 20 && (best = (t, al, s); break)
        end
        (t, al, s) = best; (r, g) = residual(m0, s)
        @printf("SOLVE %s %s n %d p %d q %d %s it %d obj %.10e res %.1e gap %.1e t %.5f initx %.5f inity %.5f load %.5f alloc %d qr %s\n", name, nm, m0.n, m0.p, m0.q, s.status, s.num_iters, s.primal_obj, r, g, t..., al, s.AG_fact === nothing ? "none" : "yes")
    end
end
foreach_model(solves, parse(Int, ARGS[1]), parse(Int, ARGS[2]))
println("DONE")
