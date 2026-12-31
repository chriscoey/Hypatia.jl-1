# one line per model: set|model|version|status|iterations|primal value|dual value|error in tolerances|class
# class: right, weaker or wrong against a known status; "-" if the status is not known
using Printf
const ROWS = open(ENV["OUT"], "a")
num(x::Nothing) = "-"
num(x::AbstractFloat) = isnan(x) ? "-" : x isa BigFloat ? @sprintf("%.20e", x) : @sprintf("%.17g", x)
# distance of the worse of the two values from the known value v, in tolerances
errtol(p, d, v, tol = 2.0^-26) = isfinite(p) && isfinite(d) ? Float64(max(abs(big(p) - v), abs(big(d) - v)) / (tol * max(1, abs(v)))) : Inf
function classify(status, expected)
    status == expected && return "right"
    status in ("Optimal", "PrimalInfeasible", "DualInfeasible") && return "wrong"
    return "weaker"
end
function row(set, model, status, iters, p, d, err, class)
    println(ROWS, join((set, replace(string(model), "|" => "/"), ENV["NAME"], status, iters, num(p), num(d), err === nothing || isnan(err) ? "-" : @sprintf("%.3g", err), class), "|"))
    flush(ROWS)
    if string(status) == "Optimal" && haskey(ENV, "CERT")
        try
            Base.invokelatest(certify, set, model, iters, err)
        catch ex
            println(CERT_OUT, join((set, replace(string(model), "|" => "/"), ENV["NAME"], "ERROR " * first(replace(sprint(showerror, ex), "|" => "/", "\n" => " "), 200)), "|"))
        end
        flush(CERT_OUT)
    end
    haskey(ENV, "CERT") && (LAST[] = nothing)
end
if haskey(ENV, "CERT")
    include("cert.jl")
else
    const LAST = Ref{Any}(nothing)
end
const ONLY = Regex(get(ENV, "ONLY", "."))
