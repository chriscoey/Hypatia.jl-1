# a real type that counts its additions, multiplications, divisions and square roots
using LinearAlgebra
struct CF <: AbstractFloat; v::Float64; end
const NOPS = Ref(0)
@inline tick(k) = (NOPS[] += k; nothing)
CF(x::CF) = x
for S in (Integer, Rational, AbstractFloat, AbstractIrrational); @eval CF(x::$S) = CF(Float64(x)::Float64); end
for F in (:Float64, :Float32, :BigFloat); @eval Base.$F(x::CF) = $F(x.v); end
(::Type{I})(x::CF) where {I <: Integer} = I(x.v)
Base.convert(::Type{CF}, x::CF) = x
Base.convert(::Type{CF}, x::Real) = CF(x)
Base.promote_rule(::Type{CF}, ::Type{<:Union{Integer, Rational, Float64, Float32, Float16, AbstractIrrational}}) = CF
Base.promote_rule(::Type{BigFloat}, ::Type{CF}) = BigFloat
for op in (:+, :-, :*, :/); @eval @inline Base.$op(a::CF, b::CF) = (tick(1); CF($op(a.v, b.v))); end
@inline Base.muladd(a::CF, b::CF, c::CF) = (tick(2); CF(muladd(a.v, b.v, c.v)))
@inline Base.fma(a::CF, b::CF, c::CF) = (tick(2); CF(fma(a.v, b.v, c.v)))
@inline Base.:-(a::CF) = CF(-a.v)
@inline Base.abs(a::CF) = CF(abs(a.v))
for f in (:sqrt, :cbrt, :inv); @eval @inline Base.$f(a::CF) = (tick(1); CF($f(a.v))); end
for f in (:exp, :log, :log1p, :expm1, :log2, :log10, :exp2, :sin, :cos, :tan, :atan, :asin, :acos, :sinh, :cosh, :tanh, :asinh, :atanh, :acosh); @eval Base.$f(a::CF) = (tick(10); CF($f(a.v))); end
Base.:^(a::CF, b::CF) = (tick(20); CF(a.v^b.v)); Base.:^(a::CF, b::Integer) = (tick(2); CF(a.v^b))
Base.:^(a::CF, b::Float64) = (tick(20); CF(a.v^b))
Base.atan(a::CF, b::CF) = (tick(10); CF(atan(a.v, b.v)))
Base.hypot(a::CF, b::CF) = (tick(4); CF(hypot(a.v, b.v)))
for op in (:<, :<=, :(==), :isless, :isequal); @eval @inline Base.$op(a::CF, b::CF) = $op(a.v, b.v); end
for f in (:isnan, :isinf, :isfinite, :signbit, :iszero, :isone, :isinteger); @eval @inline Base.$f(a::CF) = $f(a.v); end
for f in (:floor, :ceil, :trunc, :round); @eval Base.$f(a::CF) = CF($f(a.v)); @eval Base.$f(::Type{I}, a::CF) where {I <: Integer} = $f(I, a.v); end
Base.round(a::CF, r::RoundingMode) = CF(round(a.v, r))
Base.copysign(a::CF, b::CF) = CF(copysign(a.v, b.v)); Base.flipsign(a::CF, b::CF) = CF(flipsign(a.v, b.v)); Base.sign(a::CF) = CF(sign(a.v))
for f in (:eps, :floatmin, :floatmax, :typemin, :typemax, :maxintfloat); @eval Base.$f(::Type{CF}) = CF($f(Float64)); end
Base.eps(a::CF) = CF(eps(a.v)); Base.precision(::Type{CF}) = 53; Base.zero(::Type{CF}) = CF(0.0); Base.one(::Type{CF}) = CF(1.0)
Base.exponent(a::CF) = exponent(a.v); Base.significand(a::CF) = CF(significand(a.v)); Base.ldexp(a::CF, n::Integer) = CF(ldexp(a.v, n)); Base.frexp(a::CF) = ((x, n) = frexp(a.v); (CF(x), n))
Base.nextfloat(a::CF) = CF(nextfloat(a.v)); Base.prevfloat(a::CF) = CF(prevfloat(a.v)); Base.rem(a::CF, b::CF) = CF(rem(a.v, b.v)); Base.mod(a::CF, b::CF) = CF(mod(a.v, b.v))
Base.show(io::IO, a::CF) = show(io, a.v); Base.hash(a::CF, h::UInt) = hash(a.v, h)
import Printf; Printf.tofloat(a::CF) = a.v
import Hypatia
# only the upper triangle, like syrk
function Hypatia.outer_prod!(A::AbstractMatrix{R}, B::AbstractMatrix{R}, alpha::Real, beta::Real) where {R <: Union{CF, Complex{CF}}}
    @inbounds for j in axes(A, 2), i in 1:j
        t = zero(R)
        for k in axes(A, 1); t += conj(A[k, i]) * A[k, j]; end
        B[i, j] = (iszero(beta) ? alpha * t : muladd(alpha, t, beta * B[i, j]))
    end
    return B
end
