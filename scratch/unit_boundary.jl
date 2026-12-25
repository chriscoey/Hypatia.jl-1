# error of the PSD square root product for columns with one nonzero near the boundary of the cone,
# relative to a BigFloat product with the same computed factor: branch against master
using LinearAlgebra, Random, Printf, Statistics
import Hypatia; const C = Hypatia.Cones
src = read(`git -C $(pkgdir(Hypatia)) show 5f630084:src/Cones/possemideftri.jl`, String)
from = findfirst("function sqrt_hess_prod!(", src)[1]; to = findnext("function inv_sqrt_hess_prod!(", src, from)[1] - 1
include_string(C, replace(src[from:to], "sqrt_hess_prod!(" => "master!("))
smat(a, n, rt2) = Matrix(Symmetric(C.svec_to_smat!(zeros(eltype(a), n, n), a, rt2), :U))
for T in (Float64, Float32), kind in (:eigen, :factor), logc in (T == Float64 ? (4, 8, 12, 15) : (2, 4, 6))
    Random.seed!(1); em = Float64[]; eb = Float64[]
    for _ in 1:150
        n = rand(2:10); dim = C.svec_length(T, n)
        if kind == :eigen # random eigenvectors, eigenvalues over 10^logc
            Q = Matrix(qr(randn(n, n)).Q); X = Symmetric(Q * Diagonal(10.0 .^ (-logc * range(0, 1; length = n))) * Q')
        else # graded factor as in the reader's example: small last pivots, small integers
            U0 = triu(float.(rand(1:5, n, n))); U0[n, n] = 10.0^(-logc / 2); X = Symmetric(U0' * U0)
        end
        cone = C.PosSemidefTri{T, T}(dim); C.setup_data!(cone)
        C.load_point(cone, C.smat_to_svec!(zeros(T, dim), T.(Matrix(X)), sqrt(T(2)))); C.is_feas(cone) || continue
        U = UpperTriangular(big.(Matrix(cone.fact_mat.U)))
        for i in 1:dim
            arr = zeros(T, dim); arr[i] = kind == :eigen ? randn(T) : T(rand(1:5))
            exact = C.smat_to_svec!(zeros(BigFloat, dim), U' \ big.(smat(arr, n, sqrt(T(2)))) / U, sqrt(big(2)))
            err(f) = Float64(norm(big.(f(zeros(T, dim), arr, cone)) - exact) / norm(exact))
            push!(em, err(C.master!)); push!(eb, err(C.sqrt_hess_prod!))
        end
    end
    r = (eb .+ eps(T) / 4) ./ (em .+ eps(T) / 4)
    @printf("%s %-6s cond 1e%-2d n=%5d | median error master %.1e branch %.1e | 99%% %.1e %.1e | max %.1e %.1e | ratio median %.2f, 1%% %.2f, 99%% %.2f, max %.1e, min %.1e\n", T, kind, logc, length(r), median(em), median(eb), quantile(em, 0.99), quantile(eb, 0.99), maximum(em), maximum(eb), median(r), quantile(r, 0.01), quantile(r, 0.99), maximum(r), minimum(r))
end
