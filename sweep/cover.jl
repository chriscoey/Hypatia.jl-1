# structure that certifies the rank of [A; G], without solves: cover.jl <chunk> <nchunks>
include("insts.jl")
const lsqr = S.IterativeSolvers.lsqr
# peel columns: a row whose only nonzero among the remaining columns is in column j gives j
function peel(M::SparseMatrixCSC)
    (m, n) = size(M); Mt = sparse(M'); cnt = [nnz(Mt[:, i]) for i in 1:m]; done = falses(n)
    order = Int[]; rows = Int[]; level = 0
    while true
        cand = zeros(Int, n); val = zeros(n)
        for i in 1:m
            cnt[i] == 1 || continue
            for k in nzrange(Mt, i)
                j = rowvals(Mt)[k]; done[j] && continue
                abs(nonzeros(Mt)[k]) > val[j] && (val[j] = abs(nonzeros(Mt)[k]); cand[j] = i)
            end
        end
        new = findall(>(0), cand); isempty(new) && break
        level += 1
        for j in new
            done[j] = true; push!(order, j); push!(rows, cand[j])
            for k in nzrange(M, j); cnt[rowvals(M)[k]] -= 1; end
        end
    end
    return (order, rows, level)
end
function cover(name, m0)
    (n, p, q) = (m0.n, m0.p, m0.q); n == 0 && return
    s2 = S.Solver{Float64}(; verbose = false); S.load(s2, fresh(m0)); s2.model = fresh(m0); s2.result = S.Point(s2.model)
    M.convert_operators!(s2.model, true); S.rescale_data(s2)
    (A, G) = (dropzeros!(sparse(s2.model.A)), dropzeros!(sparse(s2.model.G))); AG = vcat(A, G)
    single(X) = (r = vec(sum(!iszero, X; dims = 2)) .== 1; vec(maximum(abs, X[r, :]; dims = 1, init = 0.0)))
    (dG, dAG) = (single(G), single(AG))
    (order, rows, level) = peel(AG); lb = NaN
    if length(order) == n
        # bound on norm(inv(T)) from the comparison matrix of the triangular T
        Tr = AG[rows, order]; Cm = -abs.(Tr); Cm[diagind(Cm)] .= abs.(diag(Tr)); L = LowerTriangular(Cm)
        e = ones(n); lb = 1 / sqrt(maximum(L \ e) * maximum(L' \ e))
    end
    smin = n <= 1500 && p + q <= 6000 ? minimum(svdvals(Matrix(AG))) : NaN
    m = n - p; (it2, tch, tqr, smin2) = (-1, NaN, NaN, NaN)
    if 0 < m <= 2500 && q <= 6000
        Q = p == 0 ? I : qr(Matrix(A'), ColumnNorm()).Q
        GQ2 = p == 0 ? Matrix(G) : (Matrix(G) * Q)[:, (p + 1):end]
        (x, h) = lsqr(GQ2, s2.model.h - ones(q); log = true); it2 = h.iters
        K = zeros(m, m); tch = minimum(@elapsed(begin; BLAS.syrk!('U', 'T', 1.0, GQ2, 0.0, K); cholesky!(Symmetric(K); check = false); end) for _ in 1:2)
        tqr = @elapsed qr(GQ2, ColumnNorm())
    end
    @printf("COVER %s n %d p %d q %d singG %d dG %.1e singAG %d dAG %.1e peel %d level %d bound %.1e smin %.1e lsqr2 %d tchol %.4f tqr %.4f\n", name, n, p, q, count(>(2.2e-13), dG), minimum(dG), count(>(2.2e-13), dAG), minimum(dAG), length(order), level, lb, smin, it2, tch, tqr)
end
foreach_model(cover, parse(Int, ARGS[1]), parse(Int, ARGS[2]))
println("DONE")
