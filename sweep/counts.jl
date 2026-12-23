# counted operations of the default solve of the example models: counts.jl <chunk> <nchunks>
include("insts.jl"); include("counted.jl"); include("convert.jl")
function counts(name, m0)
    (n, p, q) = (m0.n, m0.p, m0.q); m = max(n - p, 0)
    20.0 * (2.0 * q * m^2 + m^3 / 3) + 4.0 * n * p^2 + 4.0 * q * n * p > 6e9 && return println("BIG $name $n $p $q")
    mc = tocf(m0)
    function run(it)
        s = S.Solver{CF}(; verbose = false, iter_limit = it, time_limit = 240, tol_feas = CF(1e-8), tol_rel_opt = CF(1e-8), tol_abs_opt = CF(1e-12), tol_infeas = CF(1e-12), tol_illposed = CF(1e-12))
        S.load(s, mc); NOPS[] = 0; S.solve(s)
        return (NOPS[], s)
    end
    (c0, _) = run(0); (c, s) = run(1000)
    @printf("COUNT %s n %d p %d q %d %s it %d setup %d total %d\n", name, n, p, q, s.status, s.num_iters, c0, c)
end
foreach_model(counts, parse(Int, ARGS[1]), parse(Int, ARGS[2]))
println("DONE")
