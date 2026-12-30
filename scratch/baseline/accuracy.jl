# accuracy of the returned primal and dual points, on the model as read, the same for every solver
# for each constraint s = f(x), shifted so that s must be in a cone K, and the dual y must be in K*

# whether v is in the cone
in_cone(::Val{:exp}, v, a) =
    v[2] > 0 ? (v[3] > 0 && v[1] / v[2] + log(v[2]) <= log(v[3])) : (v[2] == 0 && v[1] <= 0 && v[3] >= 0)
in_cone(::Val{:dualexp}, v, a) =
    v[1] < 0 ? (v[3] > 0 && log(-v[1]) + v[2] / v[1] <= 1 + log(v[3])) : (v[1] == 0 && v[2] >= 0 && v[3] >= 0)
function in_cone(::Val{:power}, v, a)
    (x, y, z) = v
    (x >= 0 && y >= 0) || return false
    return z == 0 || (x > 0 && y > 0 && a * log(x) + (1 - a) * log(y) >= log(abs(z)))
end
function in_cone(::Val{:dualpower}, v, a)
    return in_cone(Val(:power), [v[1] / a, v[2] / (1 - a), v[3]], a)
end

# smallest t >= 0 with v + t e in the cone, for a unit vector e inside the cone (bisection)
function shift_to_cone(cone, v, e, a = 0.5)
    all(isfinite, v) || return Inf
    member(t) = in_cone(Val(cone), v .+ t .* e, a)
    member(0.0) && return 0.0
    hi = 1e-16
    while !member(hi)
        hi *= 4
        hi > 1e30 && return Inf
    end
    lo = 0.0
    for _ in 1:100
        mid = (lo + hi) / 2
        member(mid) ? (hi = mid) : (lo = mid)
    end
    return hi
end

unit(x) = x / norm(x)
const E_EXP = unit([-1.0, 1.0, 2.0])
const E_DUALEXP = unit([-1.0, 1.0, 1.0])
const E_POW = unit([1.0, 1.0, 0.0])

soc(t, x) = max(0.0, norm(x) - t)
function psd(v, d)
    M = zeros(d, d)
    k = 0
    for j in 1:d, i in 1:j
        M[i, j] = v[k += 1]
    end
    all(isfinite, M) || return Inf
    return max(0.0, -eigmin(Symmetric(M, :U)))
end

nonneg(v) = max(0.0, -minimum(v; init = 0.0))
nonpos(v) = max(0.0, maximum(v; init = 0.0))
absmax(v) = maximum(abs, v; init = 0.0)

# distance of s from K and of y from the dual cone K*
viol(::MOI.Zeros, s) = absmax(s)
dviol(::MOI.Zeros, y) = 0.0
viol(::MOI.Reals, s) = 0.0
dviol(::MOI.Reals, y) = absmax(y)
viol(::MOI.Nonnegatives, s) = nonneg(s)
dviol(::MOI.Nonnegatives, y) = nonneg(y)
viol(::MOI.Nonpositives, s) = nonpos(s)
dviol(::MOI.Nonpositives, y) = nonpos(y)
viol(::MOI.SecondOrderCone, s) = soc(s[1], @view s[2:end])
dviol(c::MOI.SecondOrderCone, y) = viol(c, y)
viol(::MOI.RotatedSecondOrderCone, s) =
    soc((s[1] + s[2]) / sqrt(2), vcat((s[1] - s[2]) / sqrt(2), s[3:end]))
dviol(c::MOI.RotatedSecondOrderCone, y) = viol(c, y)
viol(c::MOI.PositiveSemidefiniteConeTriangle, s) = psd(s, c.side_dimension)
dviol(c::MOI.PositiveSemidefiniteConeTriangle, y) = psd(y, c.side_dimension)
viol(::MOI.ExponentialCone, s) = shift_to_cone(:exp, s, E_EXP)
dviol(::MOI.ExponentialCone, y) = shift_to_cone(:dualexp, y, E_DUALEXP)
viol(::MOI.DualExponentialCone, s) = shift_to_cone(:dualexp, s, E_DUALEXP)
dviol(::MOI.DualExponentialCone, y) = shift_to_cone(:exp, y, E_EXP)
viol(c::MOI.PowerCone, s) = shift_to_cone(:power, s, E_POW, c.exponent)
dviol(c::MOI.PowerCone, y) = shift_to_cone(:dualpower, y, E_POW, c.exponent)
viol(c::MOI.DualPowerCone, s) = shift_to_cone(:dualpower, s, E_POW, c.exponent)
dviol(c::MOI.DualPowerCone, y) = shift_to_cone(:power, y, E_POW, c.exponent)

# scalar sets as a shifted cone
as_cone(s::MOI.EqualTo) = (s.value, MOI.Zeros(1))
as_cone(s::MOI.GreaterThan) = (s.lower, MOI.Nonnegatives(1))
as_cone(s::MOI.LessThan) = (s.upper, MOI.Nonpositives(1))

# add A' y to r
function add_adjoint!(r, pos, f::MOI.VectorOfVariables, y)
    for (k, v) in enumerate(f.variables)
        r[pos[v]] += y[k]
    end
end
function add_adjoint!(r, pos, f::MOI.VectorAffineFunction, y)
    for t in f.terms
        r[pos[t.scalar_term.variable]] += t.scalar_term.coefficient * y[t.output_index]
    end
end
add_adjoint!(r, pos, f::MOI.VariableIndex, y) = (r[pos[f]] += y[1])
function add_adjoint!(r, pos, f::MOI.ScalarAffineFunction, y)
    for t in f.terms
        r[pos[t.variable]] += t.coefficient * y[1]
    end
end

vec1(v::Real) = [float(v)]
vec1(v) = v

function accuracy(src, opt, idx)
    vars = MOI.get(src, MOI.ListOfVariableIndices())
    pos = Dict(v => i for (i, v) in enumerate(vars))
    n = length(vars)
    x = MOI.get(opt, MOI.VariablePrimal(), [idx[v] for v in vars])
    xf(v) = x[pos[v]]

    sense = MOI.get(src, MOI.ObjectiveSense())
    sgn = sense == MOI.MAX_SENSE ? -1.0 : 1.0
    c = zeros(n)
    c0 = 0.0
    if sense != MOI.FEASIBILITY_SENSE
        F = MOI.get(src, MOI.ObjectiveFunctionType())
        obj = MOI.get(src, MOI.ObjectiveFunction{F}())
        if obj isa MOI.VariableIndex
            c[pos[obj]] = 1
        else
            for t in obj.terms
                c[pos[t.variable]] += t.coefficient
            end
            c0 = obj.constant
        end
    end

    Aty = zeros(n) # A' y
    (bnorm, by) = (0.0, 0.0)
    (p_res, p_cone, d_cone, ray_cone) = (0.0, 0.0, 0.0, 0.0)
    for (F, S) in MOI.get(src, MOI.ListOfConstraintTypesPresent())
        for ci in MOI.get(src, MOI.ListOfConstraintIndices{F, S}())
            f = MOI.get(src, MOI.ConstraintFunction(), ci)
            set = MOI.get(src, MOI.ConstraintSet(), ci)
            s = vec1(MOI.Utilities.eval_variables(xf, f))
            b = vec1(MOI.Utilities.eval_variables(v -> 0.0, f))
            if set isa MOI.AbstractScalarSet
                (shift, cone) = as_cone(set)
                (s, b) = (s .- shift, b .- shift)
            else
                cone = set
            end
            y = vec1(MOI.get(opt, MOI.ConstraintDual(), idx[ci]))
            # the triangle counts off diagonal entries twice in the inner product
            w = copy(y)
            if cone isa MOI.PositiveSemidefiniteConeTriangle
                k = 0
                for j in 1:cone.side_dimension, i in 1:j
                    k += 1
                    i == j || (w[k] *= 2)
                end
            end
            add_adjoint!(Aty, pos, f, w)
            bnorm = max(bnorm, absmax(b))
            by += dot(b, w)
            if cone isa MOI.Zeros
                p_res = max(p_res, viol(cone, s))
            else
                p_cone = max(p_cone, viol(cone, s))
            end
            d_cone = max(d_cone, dviol(cone, y))
            ray_cone = max(ray_cone, viol(cone, s - b))
        end
    end

    cnorm = absmax(c)
    pobj = dot(c, x) + c0
    dobj = c0 - sgn * by
    nanmax(a...) = any(isnan, a) ? Inf : max(a...)
    pres = p_res / (1 + bnorm)
    pcone = p_cone / (1 + bnorm)
    dres = absmax(sgn * c - Aty) / (1 + cnorm)
    dcone = d_cone / (1 + cnorm)
    gap = abs(pobj - dobj) / max(1.0, min(abs(pobj), abs(dobj)))
    err_opt = nanmax(pres, pcone, dres, dcone, gap)
    # certificates: a dual ray proves primal infeasibility, a primal ray dual infeasibility
    err_pinf = -by > 0 ? nanmax(absmax(Aty), d_cone) / (-by) : Inf
    ctx = -sgn * dot(c, x)
    err_dinf = ctx > 0 ? ray_cone / ctx : Inf
    return Pair{String, Any}[
        "pobj" => pobj, "dobj" => dobj, "pres" => pres, "pcone" => pcone, "dres" => dres,
        "dcone" => dcone, "gap" => gap, "err_opt" => err_opt, "err_pinf" => err_pinf,
        "err_dinf" => err_dinf,
    ]
end
