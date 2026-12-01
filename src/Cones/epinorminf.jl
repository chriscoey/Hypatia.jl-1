#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

"""
$(TYPEDEF)

Epigraph of real or complex infinity norm cone of dimension `dim`.

    $(FUNCTIONNAME){T, R}(dim::Int, use_dual::Bool = false)
"""
mutable struct EpiNormInf{T <: Real, R <: RealOrComplex{T}} <: Cone{T}
    use_dual_barrier::Bool
    dim::Int
    d::Int
    is_complex::Bool

    point::Vector{T}
    dual_point::Vector{T}
    grad::Vector{T}
    dder3::Vector{T}
    vec1::Vector{T}
    vec2::Vector{T}
    feas_updated::Bool
    grad_updated::Bool
    hess_updated::Bool
    inv_hess_updated::Bool
    inv_hess_aux_updated::Bool
    is_feas::Bool
    hess::Symmetric{T, SparseMatrixCSC{T, Int}}
    inv_hess::Symmetric{T, Matrix{T}}

    w::Vector{R}
    mu::Vector{R}
    zeta::Vector{T}
    cu::T
    Zu::T
    wumzi::Vector{R}
    zti::Vector{T}

    s1::Vector{T}
    w1::Vector{R}
    w2::Vector{R}

    function EpiNormInf{T, R}(
        dim::Int;
        use_dual::Bool = false,
    ) where {T <: Real, R <: RealOrComplex{T}}
        @assert dim >= 2
        cone = new{T, R}()
        cone.use_dual_barrier = use_dual
        cone.dim = dim
        cone.is_complex = (R <: Complex)
        @assert !cone.is_complex || iseven(dim - 1)
        cone.d = (cone.is_complex ? div(dim - 1, 2) : dim - 1)
        return cone
    end
end

function reset_data(cone::EpiNormInf)
    return (
        cone.feas_updated =
            cone.grad_updated =
                cone.hess_updated =
                    cone.inv_hess_updated = cone.inv_hess_aux_updated = false
    )
end

use_sqrt_hess_oracles(::Int, cone::EpiNormInf) = false

function setup_extra_data!(cone::EpiNormInf{T, R}) where {T <: Real, R <: RealOrComplex{T}}
    d = cone.d
    cone.w = zeros(R, d)
    cone.mu = zeros(R, d)
    cone.zeta = zeros(T, d)
    cone.wumzi = zeros(R, d)
    cone.s1 = zeros(T, d)
    if cone.is_complex
        cone.w1 = zeros(R, d)
        cone.w2 = zeros(R, d)
    else
        cone.zti = zeros(T, d)
    end
    return cone
end

get_nu(cone::EpiNormInf) = 1 + cone.d

function set_initial_point!(arr::AbstractVector{T}, cone::EpiNormInf{T}) where {T <: Real}
    arr .= 0
    arr[1] = sqrt(T(get_nu(cone)))
    return arr
end

function update_feas(cone::EpiNormInf{T}) where {T}
    @assert !cone.feas_updated
    u = cone.point[1]

    if u > eps(T)
        @views vec_copyto!(cone.w, cone.point[2:end])
        cone.is_feas = (u - maximum(abs, cone.w) > eps(T))
    else
        cone.is_feas = false
    end

    cone.feas_updated = true
    return cone.is_feas
end

function is_dual_feas(cone::EpiNormInf{T}) where {T}
    dp = cone.dual_point
    u = dp[1]
    if u > eps(T)
        if cone.is_complex
            @inbounds norm1 = sum(hypot(dp[2i], dp[2i + 1]) for i in 1:(cone.d))
        else
            @views norm1 = sum(abs, dp[2:end])
        end
        return (u - norm1 > eps(T))
    end
    return false
end

remul(a::T, b::T) where {T <: Real} = a * b

function remul(a::Complex{T}, b::Complex{T}) where {T <: Real}
    return (real(a) * real(b) + imag(a) * imag(b))
end

function update_grad(cone::EpiNormInf{T}) where {T}
    @assert cone.is_feas
    u = cone.point[1]
    w = cone.w
    mu = cone.mu
    zeta = cone.zeta
    g = cone.grad

    @. mu = w / u
    exponent_u = exponent(u)
    us = ldexp(u, -exponent_u)
    for i in eachindex(w)
        x = (us, ldexp(real(w[i]), -exponent_u), ldexp(imag(w[i]), -exponent_u))
        hi, lo = lorentz_dot(x, x, false, true)
        zeta[i] = ldexp((hi + lo) / us, exponent_u - 1)
    end
    cone.cu = (cone.d - 1) / u

    g[1] = cone.cu - sum(inv, zeta)

    if cone.is_complex
        @. cone.w1 = mu / zeta
        @views vec_copyto!(g[2:end], cone.w1)
    else
        @. g[2:end] = mu / zeta
    end

    cone.grad_updated = true
    return cone.grad
end

function update_hess(cone::EpiNormInf)
    isdefined(cone, :hess) || alloc_hess!(cone)
    d = cone.d
    u = cone.point[1]
    zeta = cone.zeta
    tzi2 = cone.s1
    g = cone.grad
    Hnz = cone.hess.data.nzval # modify nonzeros of upper triangle

    ui = inv(u)
    @. tzi2 = (inv(zeta) - ui) / zeta
    Hnz[1] = sum(tzi2) - cone.cu / u

    k = 2
    if cone.is_complex
        @inbounds for i in 1:d
            z_i = zeta[i]
            (mur, mui) = reim(cone.mu[i])
            mzir = g[2i]
            mzii = g[2i + 1]
            Hnz[k] = -mzir / z_i
            Hnz[k + 1] = (mur * mzir + ui) / z_i
            Hnz[k + 2] = -mzii / z_i
            Hnz[k + 3] = mzir * mzii
            Hnz[k + 4] = (mui * mzii + ui) / z_i
            k += 5
        end
    else
        @inbounds for i in 1:d
            Hnz[k] = -g[1 + i] / zeta[i]
            Hnz[k + 1] = tzi2[i]
            k += 2
        end
    end

    cone.hess_updated = true
    return cone.hess
end

# Each (u, w_i) contributes a two- or three-dimensional Lorentz barrier.
# Accumulate the arrowhead Schur numerator in two words: a dual weak RHS
# can cancel almost all of its leading scalar against one active block.
function infnorm_lorentz_prod!(out, arr, cone, inverse)
    # Normalize by powers of two before squaring. H has degree -2,
    # H⁻¹ has degree +2, and both actions are linear in the RHS.
    exponent_u = exponent(cone.point[1])
    u = ldexp(cone.point[1], -exponent_u)
    step = cone.is_complex ? 2 : 1
    @inbounds for j in axes(arr, 2)
        _, exponent_dir = frexp(maximum(abs, view(arr, :, j)))
        p = ldexp(arr[1, j], -exponent_dir)
        total = inverse ? p : -(cone.d - 1) * (p / u) / u
        residual = zero(p)
        for i in eachindex(cone.w)
            k = 2 + (i - 1) * step
            wr = ldexp(real(cone.w[i]), -exponent_u)
            wi = ldexp(imag(cone.w[i]), -exponent_u)
            rr = ldexp(arr[k, j], -exponent_dir)
            ri = cone.is_complex ? ldexp(arr[k + 1, j], -exponent_dir) : zero(p)
            x = (u, wr, wi)
            if inverse
                den, dl = lorentz_dot(x, x, false, false)
                n, nl = lorentz_dot((zero(u), wr, wi), (p, rr, ri), false, false)
                num = 2u * n
                high = num / den
                low = (fma(-high, den, num) + (fma(2u, n, -num) + 2u * nl - high * dl)) / den
                # Store the block part until the scalar Schur solve is complete.
                for t in 1:step
                    r, w = t == 1 ? (rr, wr) : (ri, wi)
                    ur = u * r
                    out[k + t - 1, j] = ldexp(cone.zeta[i], -exponent_u) * (fma(-high, w, ur) +
                                                          (fma(u, r, -ur) - low * w))
                end
            else
                den, dl = lorentz_dot(x, x, false, true)
                den /= 2
                dl /= 2
                n, nl = lorentz_dot(x, (p, rr, ri), false, true)
                high = zero(p)
                low = zero(p)
                for t in 0:step
                    a, b = t == 0 ? (u, p) : t == 1 ? (-wr, -rr) : (-wi, -ri)
                    na = n * a
                    y = (fma(-den, b, na) + (fma(n, a, -na) + fma(nl, a, -dl * b))) / den / den
                    if t == 0
                        high = y
                    else
                        out[k + t - 1, j] = y
                    end
                end
            end
            s = total + high
            d = s - total
            residual += (total - (s - d)) + (high - d) + low
            total = s
        end
        total += residual
        if inverse
            total = u * total / ldexp(cone.Zu, exponent_u)
            for i in eachindex(cone.w)
                k = 2 + (i - 1) * step
                out[k, j] = muladd(total, real(cone.wumzi[i]), out[k, j])
                if cone.is_complex
                    out[k + 1, j] = muladd(total, imag(cone.wumzi[i]), out[k + 1, j])
                end
            end
        end
        out[1, j] = total
        power = inverse ? exponent_dir + 2exponent_u : exponent_dir - 2exponent_u
        for i in axes(arr, 1)
            out[i, j] = ldexp(out[i, j], power)
        end
    end
    return out
end

function hess_prod!(prod::AbstractVecOrMat, arr::AbstractVecOrMat, cone::EpiNormInf)
    @assert cone.grad_updated
    return infnorm_lorentz_prod!(prod, arr, cone, false)
end

function update_inv_hess_aux(cone::EpiNormInf)
    @assert !cone.inv_hess_aux_updated
    @assert cone.grad_updated
    u = cone.point[1]
    w = cone.w
    wumzi = cone.wumzi
    umz = cone.s1

    @. umz = u - cone.zeta
    cone.Zu = -cone.cu + sum(inv, umz)

    @. wumzi = w / umz

    if !cone.is_complex
        @. cone.zti = u * (cone.zeta / umz)
    end

    return cone.inv_hess_aux_updated = true
end

function update_inv_hess(cone::EpiNormInf)
    cone.inv_hess_aux_updated || update_inv_hess_aux(cone)
    isdefined(cone, :inv_hess) || alloc_inv_hess!(cone)
    d = cone.d
    u = cone.point[1]
    w = cone.w
    zeta = cone.zeta
    wumzi = cone.wumzi
    Hi = cone.inv_hess.data

    hiuu = Hi[1, 1] = u / cone.Zu

    @views Hiuw = Hi[1, 2:end]
    @views Hiuw2 = Hi[2:end, 1]
    vec_copyto!(Hiuw2, wumzi)
    @. Hiuw = Hiuw2 * hiuu
    @views mul!(Hi[2:end, 2:end], Hiuw2, Hiuw')

    if cone.is_complex
        @inbounds for i in 1:d
            z_i = zeta[i]
            (wr, wi) = reim(w[i])
            (wumzir, wumzii) = reim(wumzi[i])
            k = 2 * i
            k1 = k + 1
            Hi[k, k] += z_i * (u - wumzir * wr)
            Hi[k1, k1] += z_i * (u - wumzii * wi)
            Hi[k, k1] -= z_i * wumzir * wi
        end
    else
        @inbounds for i in 1:d
            k = 1 + i
            Hi[k, k] += zeta[i] * cone.zti[i]
        end
    end

    cone.inv_hess_updated = true
    return cone.inv_hess
end

function inv_hess_prod!(prod::AbstractVecOrMat, arr::AbstractVecOrMat, cone::EpiNormInf)
    cone.inv_hess_aux_updated || update_inv_hess_aux(cone)
    return infnorm_lorentz_prod!(prod, arr, cone, true)
end

# the barrier is a sum over i of second-order cone barriers -log(u^2 - abs2(w_i)),
# plus (d - 1) * log(u); use their dder3 in their Jordan frames
function dder3(cone::EpiNormInf{T, T}, dir::AbstractVector{T}) where {T}
    @assert cone.grad_updated
    u = cone.point[1]
    w = cone.w
    dder3 = cone.dder3

    p = dir[1]
    c1 = -cone.cu * abs2(p / u)
    @inbounds for i in 1:(cone.d)
        # eigenvalues u ± w_i along (1, ±1)
        (c_i, cw_i, _) = soc_frame_dder3(p, dir[1 + i], zero(T), u + w[i], u - w[i])
        c1 += c_i
        dder3[1 + i] = cw_i
    end
    dder3[1] = c1

    return dder3
end

function dder3(cone::EpiNormInf{T, Complex{T}}, dir::AbstractVector{T}) where {T}
    @assert cone.grad_updated
    u = cone.point[1]
    w = cone.w
    r = w2 = cone.w2
    dder3 = cone.dder3

    p = dir[1]
    @views vec_copyto!(r, dir[2:end])

    c1 = -cone.cu * abs2(p / u)
    @inbounds for i in 1:(cone.d)
        # eigenvalues u ± abs(w_i) along (1, ±sign_i); any unit sign_i is exact at w_i = 0
        abs_i = abs(w[i])
        sign_i = (iszero(abs_i) ? one(Complex{T}) : w[i] / abs_i)
        # r_i's components along sign_i and im * sign_i
        z = conj(sign_i) * r[i]
        (c_i, cw_i, cperp_i) =
            soc_frame_dder3(p, real(z), abs2(imag(z)), u + abs_i, u - abs_i)
        c1 += c_i
        w2[i] = sign_i * (cw_i + cperp_i * imag(z) * im)
    end
    dder3[1] = c1
    @views vec_copyto!(dder3[2:end], w2)

    return dder3
end

function alloc_hess!(cone::EpiNormInf{T, T}) where {T <: Real}
    # initialize sparse idxs for upper triangle of Hessian
    dim = cone.dim
    nnz_tri = 2 * dim - 1
    I = Vector{Int}(undef, nnz_tri)
    J = Vector{Int}(undef, nnz_tri)
    idxs1 = 1:dim
    @views I[idxs1] .= 1
    @views J[idxs1] .= idxs1
    idxs2 = (dim + 1):(2 * dim - 1)
    @views I[idxs2] .= 2:dim
    @views J[idxs2] .= 2:dim
    V = ones(T, nnz_tri)
    cone.hess = Symmetric(sparse(I, J, V, dim, dim), :U)
    return
end

function alloc_hess!(cone::EpiNormInf{T, Complex{T}}) where {T <: Real}
    # initialize sparse idxs for upper triangle of Hessian
    dim = cone.dim
    nnz_tri = 2 * dim - 1 + cone.d
    I = Vector{Int}(undef, nnz_tri)
    J = Vector{Int}(undef, nnz_tri)
    idxs1 = 1:dim
    @views I[idxs1] .= 1
    @views J[idxs1] .= idxs1
    idxs2 = (dim + 1):(2 * dim - 1)
    @views I[idxs2] .= 2:dim
    @views J[idxs2] .= 2:dim
    idxs3 = (2 * dim):nnz_tri
    @views I[idxs3] .= 2:2:dim
    @views J[idxs3] .= 3:2:dim
    V = ones(T, nnz_tri)
    cone.hess = Symmetric(sparse(I, J, V, dim, dim), :U)
    return
end

# TODO remove this in favor of new hess_nz_count etc functions
# that directly use uu, uw, ww etc
hess_nz_count(cone::EpiNormInf{<:Real, <:Real}) = 3 * cone.dim - 2

hess_nz_count(cone::EpiNormInf{<:Real, <:Complex}) = 3 * cone.dim - 2 + 2 * cone.d

hess_nz_count_tril(cone::EpiNormInf{<:Real, <:Real}) = 2 * cone.dim - 1

hess_nz_count_tril(cone::EpiNormInf{<:Real, <:Complex}) = 2 * cone.dim - 1 + cone.d

function hess_nz_idxs_col(cone::EpiNormInf{<:Real, <:Real}, j::Int)
    return (j == 1 ? (1:(cone.dim)) : [1, j])
end

function hess_nz_idxs_col(cone::EpiNormInf{<:Real, <:Complex}, j::Int)
    return (j == 1 ? (1:(cone.dim)) : (iseven(j) ? [1, j, j + 1] : [1, j - 1, j]))
end

function hess_nz_idxs_col_tril(cone::EpiNormInf{<:Real, <:Real}, j::Int)
    return (j == 1 ? (1:(cone.dim)) : [j])
end

function hess_nz_idxs_col_tril(cone::EpiNormInf{<:Real, <:Complex}, j::Int)
    return (j == 1 ? (1:(cone.dim)) : (iseven(j) ? [j, j + 1] : [j]))
end

function pretty_name(cone::EpiNormInf)
    realorcomplex = cone.is_complex ? "complex " : "real "
    primalordual = use_dual_barrier(cone) ? "one norm" : "infinity norm"
    return realorcomplex * primalordual
end
