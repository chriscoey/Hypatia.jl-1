#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

#=
oracles shared by the two quadratic cones EpiNormEucl and EpiPerSquare

Both cones have the barrier -log(dist) with dist = x'Jx / 2, J symmetric with J^2 = I:
J = diag(1, -I) for EpiNormEucl and J = [0 1; 1 0] ⊕ -I for EpiPerSquare. The gradient is
-Jx / dist, the Hessian is gg' - J / dist and the inverse Hessian is xx' - dist * J. The
leading entries are the one or two that J does not simply negate.
=#

const QuadraticCone{T <: Real} = Union{EpiNormEucl{T}, EpiPerSquare{T}}

# number of leading entries
num_lead(::EpiNormEucl) = 1
num_lead(::EpiPerSquare) = 2

# the leading entries' contribution to x'Jd
lead_prod(::EpiNormEucl, x::AbstractVector, d::AbstractVector) = x[1] * d[1]
lead_prod(::EpiPerSquare, x::AbstractVector, d::AbstractVector) = x[1] * d[2] + x[2] * d[1]

function inv_hess_prod!(prod::AbstractVecOrMat, arr::AbstractVecOrMat, cone::QuadraticCone)
    @assert cone.is_feas
    k = num_lead(cone)

    @inbounds @views for j in 1:size(prod, 2)
        pa = dot(cone.point, arr[:, j])
        @. prod[:, j] = pa * cone.point
        for i in 1:k
            prod[i, j] -= cone.dist * arr[k + 1 - i, j]
        end
        @. prod[(k + 1):end, j] += cone.dist * arr[(k + 1):end, j]
    end

    return prod
end

function dder3(cone::QuadraticCone, dir::AbstractVector)
    @assert cone.grad_updated
    dder3 = cone.dder3
    point = cone.point
    k = num_lead(cone)
    @views w = point[(k + 1):end]
    @views w_dir = dir[(k + 1):end]

    jdotpd = lead_prod(cone, point, dir) - dot(w, w_dir)
    hess_prod!(dder3, dir, cone)
    dotdHd = -dot(dir, dder3)
    dotpHd = dot(point, dder3)
    dder3 .*= jdotpd
    @. @views dder3[(k + 1):end] += dotdHd * w + dotpHd * w_dir
    for i in 1:k
        dder3[i] += -dotdHd * point[k + 1 - i] - dotpHd * dir[k + 1 - i]
    end
    dder3 ./= 2 * cone.dist

    return dder3
end
