# structure of each example model, shares of the setup in the default solve, and counted work
include("insts.jl")
const lsqr = S.IterativeSolvers.lsqr
nz(M) = M isa SparseMatrixCSC ? count(!iszero, nonzeros(M)) : count(!iszero, Matrix(M))
# smallest over the columns of the largest entry that is alone in its row
function singles(G)
    G = dropzeros!(sparse(G)); (I, J, V) = findnz(G)
    r = zeros(Int, size(G, 1)); foreach(i -> r[i] += 1, I)
    d = zeros(size(G, 2)); foreach(k -> r[I[k]] == 1 && (d[J[k]] = max(d[J[k]], abs(V[k]))), eachindex(I))
    return d
end
function share(name, m0)
    (n, p, q) = (m0.n, m0.p, m0.q)
    m = fresh(m0)
    s = S.Solver{Float64}(; verbose = false, time_limit = 60)
    S.load(s, m); S.solve(s)
    s = S.Solver{Float64}(; verbose = false, time_limit = 60)
    S.load(s, fresh(m0)); GC.gc()
    al = @allocated S.solve(s)
    dx = (s.reduction === nothing ? n : n - length(s.reduction.Rpib0)) - s.model.n
    dy = p - length(s.y_keep_idxs)
    setup = s.time_rescale + s.time_initx + s.time_inity + s.time_loadsys
    t1 = (s.solve_time, s.time_rescale, s.time_initx, s.time_inity, s.time_loadsys, s.time_upsys, s.time_getdir, s.time_search)
    (it1, st1) = (s.num_iters, s.status)
    # re-solve
    alr = 0; tr = 0.0; its2 = 0
    if s.status == S.Optimal
        S.modify_c(s, copy(s.orig_model.c)); tr = @elapsed alr = @allocated S.solve(s); its2 = s.num_iters
    end
    (tsd, alsd) = (0.0, 0)
    for c in m.cones
        tsd += @elapsed alsd += @allocated C.setup_data!(c)
    end
    # rescaled model
    s2 = S.Solver{Float64}(; verbose = false); S.load(s2, fresh(m0)); s2.model = fresh(m0); s2.result = S.Point(s2.model)
    M.convert_operators!(s2.model, true); S.rescale_data(s2)
    (A, G) = (sparse(s2.model.A), sparse(s2.model.G))
    d = singles(G); ncov = count(>(1000eps()), d); mind = n == 0 ? Inf : minimum(d; init = Inf)
    AG = vcat(A, G); b = vcat(s2.model.b, s2.model.h)
    (x, h) = n == 0 ? (zeros(0), (; iters = 0)) : lsqr(AG, b; log = true)
    F = qr(AG, tol = 1000eps()); R = F.R
    rc = zeros(Int, size(R, 1)); foreach(i -> rc[i] += 1, rowvals(R))
    @printf("ROW %s n %d p %d q %d cones %d nnzA %d nnzG %d cov %d mind %.1e dropx %d dropy %d it %d %s t %.4f resc %.4f initx %.4f inity %.4f load %.4f upsys %.4f dir %.4f search %.4f setup %.4f alloc %d resolve_t %.4f resolve_alloc %d it2 %d setupdata_t %.5f setupdata_alloc %d lsqr %d nnzR %d flR %.2e\n",
        name, n, p, q, length(m0.cones), nz(m0.A), nz(m0.G), ncov, mind, dx, dy, it1, st1, t1..., setup, al, tr, alr, its2, tsd, alsd, h.iters, nnz(R), sum(abs2, rc; init = 0))
    # a sparse system solver
    if n + p + q <= 6000
        ss = S.SymIndefSparseSystemSolver{Float64}()
        s = S.Solver{Float64}(; verbose = false, time_limit = 30, syssolver = ss)
        S.load(s, fresh(m0)); S.solve(s)
        s = S.Solver{Float64}(; verbose = false, time_limit = 30, syssolver = ss)
        S.load(s, fresh(m0)); S.solve(s)
        lhs = Symmetric(SparseMatrixCSC{Float64, Int}(ss.lhs_sub), :L)
        L = ldlt(lhs; shift = 0.0, check = false)
        @printf("SPARSE %s it %d %s t %.4f initx %.4f inity %.4f load %.4f upsys %.4f nnzlhs %d nnzL %d nnzR %d\n", name, s.num_iters, s.status, s.solve_time, s.time_initx, s.time_inity, s.time_loadsys, s.time_upsys, nnz(ss.lhs_sub), nnz(L), nnz(R))
    end
end
foreach_model(share, parse(Int, ARGS[1]), parse(Int, ARGS[2]))
println("DONE")
