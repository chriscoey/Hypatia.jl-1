#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

"""
$(TYPEDEF)

Hypograph of perspective function of sum-log cone of dimension `dim`.

    $(FUNCTIONNAME){T}(dim::Int, use_dual::Bool = false)
"""
mutable struct HypoPerLog{T <: Real} <: Cone{T}
    use_dual_barrier::Bool
    dim::Int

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
    hess_fact_updated::Bool
    is_feas::Bool
    hess::Symmetric{T, Matrix{T}}
    inv_hess::Symmetric{T, Matrix{T}}
    hess_fact::Cholesky{T, Matrix{T}}

    ϕ::T
    ζ::T
    tempw::Vector{T}

    function HypoPerLog{T}(dim::Int; use_dual::Bool = false) where {T <: Real}
        @assert dim >= 3
        cone = new{T}()
        cone.use_dual_barrier = use_dual
        cone.dim = dim
        return cone
    end
end

function setup_extra_data!(cone::HypoPerLog{T}) where {T <: Real}
    d = cone.dim - 2
    cone.tempw = zeros(T, d)
    return cone
end

get_nu(cone::HypoPerLog) = cone.dim

function set_initial_point!(arr::AbstractVector, cone::HypoPerLog{T}) where {T <: Real}
    (arr[1], arr[2], w) = get_central_ray_hypoperlog(T(cone.dim - 2))
    @views arr[3:end] .= w
    return arr
end

function update_feas(cone::HypoPerLog{T}) where {T <: Real}
    @assert !cone.feas_updated
    v = cone.point[2]
    @views w = cone.point[3:end]

    if v > eps(T) && all(>(eps(T)), w)
        u = cone.point[1]
        # Form each ratio in a bounded exponent range. Retain the division
        # residual and the log tail until after subtracting the epigraph value.
        mv, ev = frexp(v)
        phi = low = zero(T)
        for wi in w
            mw, ew = frexp(wi)
            ratio = mw / mv
            h, l = log_parts(ratio)
            h, l = add_log_scale(h, l + fma(-ratio, mv, mw) / mw, ew - ev)
            phi, rem = sum_parts(phi, h)
            low += rem + l
        end
        phi, low = sum_parts(phi, low)
        cone.ϕ = phi
        cone.ζ = fma(v, phi, -u) + v * low
        cone.is_feas = (cone.ζ > eps(T))
    else
        cone.is_feas = false
    end

    cone.feas_updated = true
    return cone.is_feas
end

function is_dual_feas(cone::HypoPerLog{T}) where {T <: Real}
    u = cone.dual_point[1]
    @views w = cone.dual_point[3:end]

    if all(>(eps(T)), w) && u < -eps(T)
        v = cone.dual_point[2]
        sumlog = sum(log(w_i / -u) for w_i in w)
        return (v - u * (sumlog + length(w)) > eps(T))
    end

    return false
end

function update_grad(cone::HypoPerLog)
    @assert cone.is_feas
    u = cone.point[1]
    v = cone.point[2]
    @views w = cone.point[3:end]
    d = length(w)
    ζ = cone.ζ
    g = cone.grad

    g[1] = inv(cone.ζ)
    g[2] = -(cone.ϕ - d) / ζ - inv(v)
    vζi1 = -1 - v / ζ
    @. g[3:end] = vζi1 / w

    cone.grad_updated = true
    return cone.grad
end

# Factor q² + Σ(rᵢ² + tᵢ(rᵢ-q)²), with q = dv/v and rᵢ = dwᵢ/wᵢ.
# After eliminating q the remaining block is diagonal minus rank one.
# Its successive pivots use positive suffix sums, including the last pivot.
function perspective_gram_tail!(U, v, w, t)
    T = eltype(U)
    remaining = one(T)
    @inbounds for i in eachindex(w)
        remaining += t[i] / (1 + t[i])
        U[2, i + 2] = -t[i] / w[i]
    end
    @inbounds for i in reverse(eachindex(w))
        b = sqrt(1 + t[i])
        s = t[i] / b
        before = remaining + abs2(s)
        ratio = sqrt(remaining / before)
        U[i + 2, i + 2] = b * ratio / w[i]
        coeff = (s / sqrt(before)) / sqrt(remaining)
        for j in (i + 1):length(w)
            U[i + 2, j + 2] = coeff * U[2, j + 2]
        end
        remaining = before
    end
    pivot = sqrt(remaining)
    U[2, 2] = pivot / v
    @views U[2, 3:end] ./= pivot
    return U
end

update_hess_fact(cone::HypoPerLog) = update_gram_fact(cone)

function hess_gram_upper!(U, cone::HypoPerLog)
    v = cone.point[2]
    @views w = cone.point[3:end]
    ζ = cone.ζ
    t = v / ζ
    # First row is -∇ζ / ζ. The remaining rows factor the perspective curvature
    # and the diagonal log barriers, independently of this large normal row.
    U[1, 1] = inv(ζ)
    U[1, 2] = (length(w) - cone.ϕ) / ζ
    @. @views U[1, 3:end] = -t / w
    return perspective_gram_tail!(U, v, w, fill!(cone.tempw, t))
end

function update_hess(cone::HypoPerLog)
    @assert cone.grad_updated
    isdefined(cone, :hess) || alloc_hess!(cone)
    v = cone.point[2]
    @views w = cone.point[3:end]
    H = cone.hess.data
    ζ = cone.ζ
    d = length(w)
    σζi = (cone.ϕ - d) / ζ
    vζi = v / ζ

    # u, v
    H[1, 1] = ζ^-2
    H[1, 2] = -σζi / ζ
    H[2, 2] = v^-2 + abs2(σζi) + d / (ζ * v)

    # u, v, w
    vζi2 = -vζi / ζ
    c1 = ((cone.ϕ - d) * vζi - 1) / ζ
    @. H[1, 3:end] = vζi2 / w
    @. H[2, 3:end] = c1 / w

    # w, w
    @inbounds for j in eachindex(w)
        j2 = 2 + j
        wj = w[j]
        c2 = vζi / wj
        for i in 1:(j - 1)
            H[2 + i, j2] = vζi / w[i] * c2
        end
        H[j2, j2] = (c2 + c2 * vζi + inv(wj)) / wj
    end

    cone.hess_updated = true
    return cone.hess
end

# In relative coordinates eᵢ = dwᵢ/wᵢ − dv/v, homogeneity gives
# Dζ = (dv/v)ζ + u(dv/v) − du + vΣeᵢ. Center before summing and
# restore the radial contribution before the final division by ζ.
function perlog_normal!(e, dir, x, z)
    u, v = x[1], x[2]
    a = dir[2] / v
    al = fma(-a, v, dir[2]) / v
    s = sl = zero(a)
    for i in eachindex(e)
        w = x[i + 2]
        res = fma(-a, w, dir[i + 2])
        r = res / w
        rl = fma(-r, w, res) / w - al
        e[i] = r + rl
        s, rem = sum_parts(s, r)
        sl += rl + rem
    end
    h, rem = sum_parts(fma(a, u, -dir[1]), v * s)
    l = rem + fma(v, s, -(v * s)) + al * u + v * sl
    return (fma(a, z, h) + (l + al * z)) / z
end

function hess_prod!(prod::AbstractVecOrMat, arr::AbstractVecOrMat, cone::HypoPerLog)
    x, z, e = cone.point, cone.ζ, cone.tempw
    v = x[2]
    sigma = cone.ϕ - length(e)
    @views for j in axes(arr, 2)
        dir = arr[:, j]
        a = dir[2] / v
        k = perlog_normal!(e, dir, x, z)
        prod[1, j] = -k / z
        prod[2, j] = fma(sigma, k, -sum(e)) / z + a / v
        for i in eachindex(e)
            prod[i + 2, j] = fma(v / z, k + e[i], a + e[i]) / x[i + 2]
        end
    end
    return prod
end

function update_inv_hess(cone::HypoPerLog)
    @assert cone.grad_updated
    @assert !cone.inv_hess_updated
    isdefined(cone, :inv_hess) || alloc_inv_hess!(cone)
    v = cone.point[2]
    @views w = cone.point[3:end]
    d = length(w)
    Hi = cone.inv_hess.data
    ζ = cone.ζ
    ϕ = cone.ϕ
    ζv = ζ + v
    ζζvi = ζ / ζv
    c1 = v / (ζv + d * v) * v
    c2 = c1 / ζv

    # u, v
    Hi12 = Hi[1, 2] = c1 * (ζv * ϕ - d * ζ)
    Hi[1, 1] = ζζvi * d * v^2 + ζ^2 + (ϕ - ζζvi * d) * Hi12
    Hi[2, 2] = c1 * ζv

    # u, v, w
    c3 = (v * ζ + Hi12) / ζv
    @. Hi[1, 3:end] = c3 * w
    @. Hi[2, 3:end] = c1 * w

    # w, w
    @inbounds for j in eachindex(w)
        j2 = 2 + j
        wj = w[j]
        c4 = c2 * wj
        for i in 1:j
            Hi[2 + i, j2] = c4 * w[i]
        end
        Hi[j2, j2] += wj * ζζvi * wj
    end

    cone.inv_hess_updated = true
    return cone.inv_hess
end

function inv_hess_prod!(prod::AbstractVecOrMat, arr::AbstractVecOrMat, cone::HypoPerLog)
    @assert cone.grad_updated
    x, z, b = cone.point, cone.ζ, cone.tempw
    u, v = x[1], x[2]
    g = v / (v + z)
    t = z / (v + z)
    @views for j in axes(arr, 2)
        dir = arr[:, j]
        p = dir[1]
        vp = v * p
        vpl = fma(v, p, -vp)
        for i in eachindex(b)
            b[i] = fma(x[i + 2], dir[i + 2], vp) + vpl
        end
        # Eliminate the diagonal block first. Its scalar Schur complement
        # is 1+d*g; use the homogeneous pairing x'dir in its numerator.
        h, l = lorentz_dot(x, dir, false, false)
        q = (fma(z, p - sum(b) / (v + z), h) + l) / (1 + length(b) * g)
        correction = zero(q)
        for i in eachindex(b)
            delta = b[i] - q
            correction += delta
            prod[i + 2, j] = fma(t, delta, q) * x[i + 2]
        end
        prod[2, j] = v * q
        prod[1, j] = fma(u, q, z * fma(z, p, q)) + (v * t) * correction
    end
    return prod
end

function dder3(cone::HypoPerLog{T}, dir::AbstractVector{T}) where {T <: Real}
    @assert cone.grad_updated
    v = cone.point[2]
    @views w = cone.point[3:end]
    dder3 = cone.dder3
    q = dir[2]
    ζ = cone.ζ
    d = length(w)
    σ = cone.ϕ - d
    viq = q / v
    vζi1 = (v + ζ) / ζ
    rwi = cone.tempw

    # the second derivative of ζ is -v * ∑ rwi²
    χ = perlog_normal!(rwi, dir, cone.point, ζ)
    tr1 = sum(rwi)
    tr2 = sum(abs2, rwi)

    c1 = viq + χ
    c2 = (abs2(χ) + v * tr2 / (2 * ζ)) / ζ
    c3 = v * c1 / ζ + 2 * viq
    c4 = abs2(viq) + c2 * v

    dder3[1] = -c2
    dder3[2] = c2 * σ + abs2(viq) / v - (tr2 / 2 + tr1 * c1) / ζ
    @. dder3[3:end] = (c4 + rwi * (c3 + vζi1 * rwi)) / w

    return dder3
end

function get_central_ray_hypoperlog(d::T) where {T <: AbstractFloat}
    v = 0.553978 + 0.251124 / d
    tol = sqrt(eps(T))
    maxiter = 2ceil(log2(-log2(tol)))
    counter = 0
    while counter < maxiter
        counter += 1
        step = _newton_ratio_log(v, d)
        v -= step
        if abs(step) < tol
            break
        end
    end
    counter == maxiter && error("Failed to compute initial point.")
    u = v * d / 2 - sqrt(2 + v^2 * (d^2 / 4 - 1))
    w = sqrt(1 - u * v)
    return (u, v, w)
end

function _newton_ratio_log(v, d)
    rt = sqrt(2 + v^2 * (d^2 / 4 - 1))
    u = v * d / 2 - rt
    f = v^2 - 1 + u * v * d * (log((1 - u * v) / v^2) / 2 - 1)
    du = d / 2 - v * (d^2 / 4 - 1) / rt
    df =
        2 * v +
        d * (v * du + u) * (log((1 - u * v) / v^2) / 2 - 1) +
        u * d * (-2 + u * v - v^2 * du) / (2 - 2 * u * v)
    return f / df
end

pretty_name(cone::HypoPerLog) = (use_dual_barrier(cone) ? "dual " : "") * "sum-log"
