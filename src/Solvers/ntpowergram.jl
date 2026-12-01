# Square root of the generalized-power Hessian. Complete squares in the norm
# variables, then take the square root of the remaining rank-one downdate.
struct NTPowerGram{T}
    scale::Vector{T}
    v::Vector{T}
    vu::Vector{T}
    wu::Vector{T}
    col::Vector{T}
    root_rem::T
    root_t::T
    tail_scale::T
    at_point::Vector{T}
end
function nt_r4_gram(c::Cones.GeneralizedPower)
    u, w = c.point[c.u_idxs], c.point[c.w_idxs]
    a, t = c.α, c.zwzwi
    d = sqrt.(1 .+ t .* a)
    v = a ./ d
    rem = sqrt(sum(a .* (1 .+ a ./ t) ./ (1 .+ t .* a)))
    ts, rt = sqrt(2 / c.zw), sqrt(t)
    wu = iszero(norm(w)) ? zero(w) : w / norm(w)
    at = [(1 .+ a .* ((t*rem + inv(t))/(1+rem))) ./ d; -(ts/rt) .* w]
    return NTPowerGram(d ./ u,v,v/norm(v),wu,-((t+1)*ts/rt) .* w,rem,rt,ts,at)
end
nt_stretch(x, v, f) = x + ((f-1)*dot(v,x)) * v
gram_at(R::NTPowerGram, x) = R.at_point
function gram_mul(R::NTPowerGram,x)
    n = length(R.v)
    b = R.scale .* x[1:n]
    return [nt_stretch(b,R.vu,R.root_rem);
        R.tail_scale*nt_stretch(x[n+1:end],R.wu,R.root_t) + R.col*dot(R.v,b)]
end
function gram_tmul(R::NTPowerGram,x)
    n = length(R.v)
    tail = x[n+1:end]
    return [R.scale .* (nt_stretch(x[1:n],R.vu,R.root_rem) + R.v*dot(R.col,tail));
        R.tail_scale*nt_stretch(tail,R.wu,R.root_t)]
end
function gram_solve(R::NTPowerGram,x)
    n = length(R.v)
    b = nt_stretch(x[1:n],R.vu,inv(R.root_rem))
    return [b ./ R.scale;
        nt_stretch(x[n+1:end]-R.col*dot(R.v,b),R.wu,inv(R.root_t)) / R.tail_scale]
end
function gram_tsolve(R::NTPowerGram,x)
    n = length(R.v)
    tail = nt_stretch(x[n+1:end],R.wu,inv(R.root_t)) / R.tail_scale
    return [nt_stretch(x[1:n]./R.scale - R.v*dot(R.col,tail),R.vu,inv(R.root_rem)); tail]
end
