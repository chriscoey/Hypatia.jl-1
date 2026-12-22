import Hypatia; const S = Hypatia.Solvers; const Cn = Hypatia.Cones
println(pathof(Hypatia))
function st(c, A, b; reduce = nothing)
    n = length(c); m = Hypatia.Models.Model{Float64}(float(c), float(A), float(b), zeros(1, n), [1.0], Cn.Cone{Float64}[Cn.Nonnegative{Float64}(1)])
    s = S.Solver{Float64}(; verbose = false, reduce); S.load(s, m); S.solve(s); return s.status
end
bad(x) = x in (S.DualInconsistent, S.PrimalInconsistent)
cnt = zeros(Int, 3); shown = 0
for s in (1, 100, 10^4, 10^6, 10^8), a in 2:40, (k, (c, A, b)) in enumerate((
        ([s, s * a], [1 a], [1]),                                        # cost is a multiple of the equality
        ([s, s * a, 1], [1 a 0; 0 0 1], [1, 1]),                         # next to a small cost
        ([s, s * a, s, s], [1 a 0 0; 0 0 1 1], [1, 1])))
    if bad(st(c, A, b))
        cnt[k] += 1; global shown += 1
        shown <= 25 && println("k=$k s=$s a=$a default bad; reduce=false ", st(c, A, b; reduce = false))
    end
end
println("counts of 195 each: ", cnt)
for (nm, c, A, b) in (("t1", 2.0^24 * [1, 25], [1 25], [64]), ("t2", [1, 25, 2.0^-20, 0], [1 25 0 0; 0 0 1 0], [64, 1]))
    println(nm, " ", st(c, A, b), " ", st(c, A, b; reduce = false))
end
