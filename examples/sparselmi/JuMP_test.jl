#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

insts = OrderedDict()
insts["minimal"] = [
    ((1, 3, 2, false, :psd),),
    ((1, 3, 2, false, :linmatrixineq),),
    ((1, 3, 2, true, :dense),),
    ((1, 3, 2, true, :linmatrixineq),),
    ((1, 3, 2, true, :cholmod),),
    ((1, 3, 2, true, :chordal),),
]
insts["fast"] = [
    ((3, 10, 5, false, :psd),),
    ((3, 10, 5, false, :linmatrixineq),),
    ((3, 10, 5, true, :dense),),
    ((3, 10, 5, true, :linmatrixineq),),
    ((3, 10, 5, true, :cholmod),),
    ((3, 10, 5, true, :chordal),),
]
insts["various"] = [
    ((5, 20, 20, false, :psd),),
    ((5, 20, 20, false, :linmatrixineq),),
    ((5, 20, 20, true, :dense),),
    ((5, 20, 20, true, :linmatrixineq),),
    ((5, 20, 20, true, :cholmod),),
    ((5, 20, 20, true, :chordal),),
    ((10, 30, 20, false, :psd),),
    ((10, 30, 20, false, :linmatrixineq),),
    ((10, 30, 20, true, :dense),),
    ((10, 30, 20, true, :linmatrixineq),),
    ((10, 30, 20, true, :cholmod),),
    ((10, 30, 20, true, :chordal),),
    ((8, 50, 30, false, :psd),),
    ((8, 50, 30, false, :linmatrixineq),),
    ((8, 50, 30, true, :dense),),
    ((8, 50, 30, true, :linmatrixineq),),
    ((8, 50, 30, true, :cholmod),),
    ((8, 50, 30, true, :chordal),),
]
return (SparseLMIJuMP, insts)
