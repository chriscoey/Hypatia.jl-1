# run the testsets of test/runnativetests.jl whose names match a regex; args: regex, then the test folder
using Test
file = joinpath(ARGS[2], get(ARGS, 3, "runnativetests.jl")); re = Regex(ARGS[1])
ex = Meta.parseall(read(file, String); filename = file)
istest(e) = e isa Expr && e.head == :macrocall && e.args[1] == Symbol("@testset")
titles(e) = string(filter(a -> a isa String || (a isa Expr && a.head == :string), e.args)...)
function filt(e)
    e isa Expr || return e
    if istest(e) && !(titles(e) in ("native tests", "MathOptInterface wrapper tests"))
        occursin(re, titles(e)) && (println("select: ", titles(e)); return e)
        return any(has, e.args) ? Expr(e.head, map(filt, e.args)...) : nothing
    end
    return Expr(e.head, map(filt, e.args)...)
end
has(e) = e isa Expr && ((istest(e) && occursin(re, titles(e))) || any(has, e.args))
dirfix(e) = e isa Expr ? (e.head == :macrocall && e.args[1] == Symbol("@__DIR__") ? ARGS[2] : Expr(e.head, map(dirfix, e.args)...)) : e
flat(e) = e isa Expr && e.head == :toplevel ? reduce(vcat, map(flat, e.args); init = []) : [e]
for e in flat(ex)
    if e isa Expr && e.head == :function || e isa Expr && e.head in (:struct, :using, :import, :(=)); Core.eval(Main, e); continue; end
    e isa Expr && e.head == :macrocall && istest(e) && (Core.eval(Main, filt(e)); continue)
    Core.eval(Main, e isa Expr ? dirfix(e) : e)
end
