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
    ill_scaled::Bool
    wide_gram::Union{Nothing, UpperTriangular{BigFloat, Matrix{BigFloat}}}
    log_slack::Union{Nothing, Tuple{BigFloat, BigFloat}}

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

    cone.log_slack = nothing
    cone.wide_gram = nothing
    cone.ill_scaled = false
    if v > eps(T) && all(>(eps(T)), w)
        u = cone.point[1]
        cone.ϕ = sum(log(wi / v) for wi in w)
        cone.ζ = v * cone.ϕ - u
        # The logarithms and the subtraction can both lose the small slack.
        # Retain the unrounded normal coefficient for nearly tangent products.
        cone.ill_scaled = T == Float64 && min(v, minimum(w)) <= sqrt(eps(T)) * max(v, maximum(w))
        if T == Float64 && precision(BigFloat) >= 128 &&
           (cone.ill_scaled || abs(cone.ζ) <= sqrt(sqrt(eps(T))) * max(abs(u), v * length(w)))
            vb = big(v)
            phi = sum(wi -> log(big(wi) / vb), w)
            z = vb * phi - u
            cone.log_slack = (phi, z)
            cone.ϕ, cone.ζ = phi, z
        end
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

# A square root can still lose a tangent RHS in the dot with its first
# row. Rebuild the same triangular factor from the unrounded scalar slack
# on demand and keep it for all weak RHS at this point.
function perlog_root_prod!(out, arr, c, inverse)
    Base.mightalias(out, arr) && (arr = copy(arr))
    c.hess_fact_updated || update_hess_fact(c)
    U = c.hess_fact.U
    inverse ? ldiv!(out, U', arr) : mul!(out, U, arr)
    isnothing(c.log_slack) && return out
    gain = norm(inverse ? c.point : c.grad, Inf)
    @views for j in axes(arr, 2)
        dir = arr[:, j]
        norm(out[:, j], Inf) > c.dim * cbrt(eps(Float64)) * gain * norm(dir, Inf) && continue
        if isnothing(c.wide_gram)
            v, w = big(c.point[2]), big.(c.point[3:end])
            phi, z = c.log_slack
            t = v / z
            wide = Matrix{BigFloat}(undef, c.dim, c.dim)
            wide[1, 1] = inv(z)
            wide[1, 2] = (length(w) - phi) / z
            @. wide[1, 3:end] = -t / w
            perspective_gram_tail!(wide, v, w, fill(t, length(w)))
            c.wide_gram = UpperTriangular(wide)
        end
        rhs = big.(dir)
        out[:, j] .= inverse ? (c.wide_gram' \ rhs) : c.wide_gram * rhs
    end
    return out
end

function sqrt_hess_prod!(out::AbstractVecOrMat, arr::AbstractVecOrMat, c::HypoPerLog)
    return perlog_root_prod!(out, arr, c, false)
end

function inv_sqrt_hess_prod!(out::AbstractVecOrMat, arr::AbstractVecOrMat, c::HypoPerLog)
    return perlog_root_prod!(out, arr, c, true)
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

# Relative perspective coordinates separate the barrier normal from the
# curvature of log(w/v). Use wider scalar contractions only when a weak
# direction cancels the normal at a point with a poorly separated slack.
function perlog_hess_column!(out, p, q, r, v, w, phi, z)
    sigma = phi - length(w)
    qv = q / v
    k = (muladd(sigma, q, -p) + v * sum(r)) / z
    out[1] = -k / z
    out[2] = (sigma * k + sum(ri -> qv - ri, r)) / z + qv / v
    @. out[3:end] = (v / z * (k + (r - qv)) + r) / w
    return out
end

function hess_prod!(prod::AbstractVecOrMat, arr::AbstractVecOrMat, cone::HypoPerLog)
    v = cone.point[2]
    w = @view cone.point[3:end]
    r = cone.tempw
    @views for j in axes(arr, 2)
        p, q = arr[1, j], arr[2, j]
        @. r = arr[3:end, j] / w
        if !isnothing(cone.log_slack)
            sigma = cone.ϕ - length(w)
            n = muladd(sigma, q, -p) + v * sum(r)
            scale = abs(p) + abs(sigma * q) + v * sum(abs, r)
            if cone.ill_scaled || abs(n) <= cbrt(eps(Float64)) * scale
                rb = big.(arr[3:end, j]) ./ w
                perlog_hess_column!(prod[:, j], big(p), big(q), rb, big(v), w, cone.log_slack...)
                continue
            end
        end
        perlog_hess_column!(prod[:, j], p, q, r, v, w, cone.ϕ, cone.ζ)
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
    v = cone.point[2]
    @views w = cone.point[3:end]
    d = length(w)
    ζ = cone.ζ
    ϕ = cone.ϕ
    ζv = ζ + v
    ζζvi = ζ / ζv
    c1 = ζv / v + d
    rw = cone.tempw

    @inbounds for j in 1:size(arr, 2)
        p = arr[1, j]
        q = arr[2, j]
        @. @views rw = arr[3:end, j] * w

        trrw = sum(rw)
        c2 = v * (ζv * (ϕ * p + q) - d * ζ * p + trrw) / c1
        if !isnothing(cone.log_slack)
            scale = v^2 * (abs(ϕ * p) + abs(q) + sum(abs, rw) / ζv + d * abs(p))
            if cone.ill_scaled || abs(c2) <= cbrt(eps(Float64)) * scale
                # Solve the arrowhead Schur complement in relative coordinates.
                phi, z = cone.log_slack
                vb, pb = big(v), big(p)
                t = vb / z
                b = big.(view(arr, 3:cone.dim, j)) .* w .+ vb * pb
                gamma = vb / (vb + z)
                qv = (vb * (q + (phi - d) * pb) + gamma * sum(b)) / (1 + d * gamma)
                r = (b .+ t * qv) ./ (1 + t)
                prod[2, j] = vb * qv
                prod[1, j] = z^2 * pb + vb * ((phi - d) * qv + sum(r))
                @. prod[3:end, j] = r * w
                continue
            end
        end
        c3 = (c2 + ζ * v * p) / ζv

        prod[1, j] = ζ * ((v * (d * p * v + trrw) - d * c2) / ζv + ζ * p) + ϕ * c2
        prod[2, j] = c2
        @. prod[3:end, j] = (c3 + ζζvi * rw) * w
    end

    return prod
end

function dder3(cone::HypoPerLog{T}, dir::AbstractVector{T}) where {T <: Real}
    @assert cone.grad_updated
    v = cone.point[2]
    @views w = cone.point[3:end]
    p, q = dir[1], dir[2]
    rwi = cone.tempw
    @. @views rwi = dir[3:end] / w - q / v
    if !isnothing(cone.log_slack)
        n = muladd(cone.ϕ, q, -p) + v * sum(rwi)
        scale = abs(p) + abs(cone.ϕ * q) + v * sum(abs, rwi)
        if cone.ill_scaled || abs(n) <= cbrt(eps(Float64)) * scale
            vb, qb = big(v), big(q)
            rb = big.(view(dir, 3:cone.dim)) ./ w .- qb / vb
            return perlog_third!(cone.dder3, big(p), qb, rb, vb, w, cone.log_slack...)
        end
    end
    return perlog_third!(cone.dder3, p, q, rwi, v, w, cone.ϕ, cone.ζ)
end

function perlog_third!(dder3, p, q, rwi, v, w, phi, ζ)
    σ = phi - length(w)
    viq = q / v
    vζi1 = (v + ζ) / ζ
    tr1 = sum(rwi)
    tr2 = sum(abs2, rwi)

    χ = (-p + phi * q + tr1 * v) / ζ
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
