#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

#=
forms of the loaded model that can be solved: the loaded model itself or its dual
=#

# the loaded model
struct PrimalForm{T <: Real} <: ModelForm{T}
    model::Models.Model{T}
end

#=
the dual of the loaded model
    min cᵀx + o  s.t.  A x = b,  G x + s = h,  s ∈ K

A pivot is a row of G with a single nonzero d and a zero in h, which gives xⱼ = -sᵢ / d. For
the pivot rows P and their variables u, the other rows R and variables v, and D = G[P, u],
the dual with z_P eliminated is a model over (y, z_R)
    min bᵀy + h_Rᵀz_R - o  s.t.  A_vᵀy + G_Rvᵀz_R = -c_v,  z ∈ K*,
    z_P = -D⁻¹ (c_u + A_uᵀy + G_Ruᵀz_R)
Its slack is z, its conic dual variable is s, and its equality dual variable is -x_v
=#
struct DualForm{T <: Real} <: ModelForm{T}
    loaded::Models.Model{T}
    model::Models.Model{T}
    u::Vector{Int}
    v::Vector{Int}
    P::Vector{Int}
    R::Vector{Int}
    d::Vector{<:Real} # may have a wider type than T, like G
end

function DualForm(loaded::Models.Model{T}) where {T <: Real}
    (; A, G) = Models.convert_operators!(copy(loaded), false)
    if !isa(A, AbstractMatrix) || !isa(G, AbstractMatrix)
        error("the dual form requires A and G to be matrices, not linear operators")
    end
    # keep a wider type than T, since a pivot may make the entries representable
    S = promote_type(T, eltype(A), eltype(G))
    (A, G) = (dropzeros!(SparseMatrixCSC{S, Int}(sparse(M))) for M in (A, G))
    (u, P) = find_pivots(A, G, loaded.h)
    v = setdiff(1:(loaded.n), u)
    R = setdiff(1:(loaded.q), P)
    d = S[G[i, j] for (i, j) in zip(P, u)]

    # constraint matrices over (y, z_R)
    AG = vcat(A, G[R, :])
    (p, q, r) = (loaded.p, loaded.q, length(R))
    dual_G = spzeros(S, q, p + r)
    dual_G[P, :] = Diagonal(d) \ sparse(AG[:, u]')
    dual_G[R, (p + 1):end] = -one(T) * sparse(I, r, r)

    cones = Cones.Cone{T}[Cones.dual_cone(cone) for cone in loaded.cones]
    (c, b, h) = (zeros(T, p + r), zeros(T, length(v)), zeros(T, q))
    model = Models.Model{T}(c, sparse(AG[:, v]'), b, dual_G, h, cones)
    form = DualForm{T}(loaded, model, u, v, P, R, d)
    update_form(form)
    return form
end

# columns and rows of the pivots of G, at most one per column; a pivot that is very small or
# very large relative to the rest of its column of [A; G] would lose accuracy
function find_pivots(A::SparseMatrixCSC, G::SparseMatrixCSC, h::Vector{T}) where {T <: Real}
    is_pivot_row = (vec(sum(!iszero, G, dims = 2)) .== 1) .& iszero.(h)
    (cols, rows) = (Int[], Int[])
    for j in axes(G, 2)
        G_j = nzrange(G, j)
        candidates = filter(k -> is_pivot_row[rowvals(G)[k]], G_j)
        isempty(candidates) && continue
        k = argmax(k -> abs(nonzeros(G)[k]), candidates)
        others = maximum(abs, view(nonzeros(A), nzrange(A, j)), init = zero(T))
        others = maximum(l -> l == k ? zero(T) : abs(nonzeros(G)[l]), G_j, init = others)
        ratio = others / abs(nonzeros(G)[k])
        if iszero(ratio) || sqrt(eps(T)) <= ratio <= inv(sqrt(eps(T)))
            push!(cols, j)
            push!(rows, rowvals(G)[k])
        end
    end
    return (cols, rows)
end

# update the form's model after a change of b, c, h or the objective offset of the loaded
# model; false if the form has to be built again
update_form(::PrimalForm) = true

function update_form(form::DualForm)
    (; loaded, model, u, v, P, R, d) = form
    all(iszero, view(loaded.h, P)) || return false
    model.c = vcat(loaded.b, loaded.h[R])
    model.b = -loaded.c[v]
    model.h[P] = -loaded.c[u] ./ d
    model.obj_offset = -loaded.obj_offset
    return true
end

# status for the loaded model
loaded_status(::PrimalForm, status::Status) = status

function loaded_status(::DualForm, status::Status)
    status == PrimalInfeasible && return DualInfeasible
    status == DualInfeasible && return PrimalInfeasible
    status == NearPrimalInfeasible && return NearDualInfeasible
    status == NearDualInfeasible && return NearPrimalInfeasible
    return status
end

# set the result and objective values for the loaded model from a point for the form's model
recover_result(::PrimalForm, solver::Solver, point::Point) = (solver.result = point)

function recover_result(form::DualForm, solver::Solver, point::Point)
    (; loaded, u, v, P, d) = form
    result = solver.result = Point(loaded)
    copyto!(result.s, point.z)
    copyto!(result.z, point.s)
    copyto!(result.y, view(point.x, 1:(loaded.p)))
    @views result.x[u] = -result.s[P] ./ d
    result.x[v] = -point.y
    solver.has_result &= all(isfinite, result.vec)

    (solver.primal_obj, solver.dual_obj) = objectives(loaded, result)
    if !in(solver.status, infeas_statuses)
        solver.primal_obj += loaded.obj_offset
        solver.dual_obj += loaded.obj_offset
    end
    return
end

# primal and dual objective values without the offset
function objectives(model::Models.Model, point::Point)
    return (dot(model.c, point.x), -dot(model.b, point.y) - dot(model.h, point.z))
end

# whether the solver's status holds for the loaded model with tolerances relaxed by near_factor
confirm_status(::PrimalForm, ::Solver, ::Real) = true

function confirm_status(form::DualForm{T}, solver::Solver{T}, near_factor::T) where {T}
    solver.status in (IllPosed, NearIllPosed) && return true
    postprocess(solver)
    (primal_obj, dual_obj) = objectives(form.loaded, solver.result)
    (solver.has_result && isfinite(primal_obj) && isfinite(dual_obj)) || return false
    (; c, A, b, G, h) = form.loaded
    (; x, y, z, s) = solver.result
    (x_res, y_res, z_res) = (A' * y + G' * z, A * x, G * x + s)

    if solver.status in infeas_statuses
        tol = near_factor * solver.tol_infeas
        if solver.status in (PrimalInfeasible, NearPrimalInfeasible)
            return is_certificate(dual_obj, norm(x_res, Inf), tol)
        end
        yz_res = max(norm(y_res, Inf), norm(z_res, Inf))
        return is_certificate(-primal_obj, yz_res, tol)
    end

    worst_feas = maximum(
        norm(res - rhs, Inf) / (1 + norm(rhs, Inf)) for
        (res, rhs) in ((x_res, -c), (y_res, b), (z_res, h))
    )
    return is_optimal(
        solver,
        worst_feas,
        dot(s, z),
        primal_obj,
        dual_obj,
        one(T),
        near_factor,
    )
end
