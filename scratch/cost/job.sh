#!/bin/bash
# times of three versions on one machine, in the order A B C C B A
set -euo pipefail
lscpu | grep 'Model name'
add() {
    git worktree add -q "/tmp/$1" "$2"
    mkdir "/tmp/env-$1"
    julia --project="/tmp/env-$1" -e 'using Pkg; Pkg.develop(PackageSpec(path=ARGS[1])); Pkg.add(["LinearAlgebra", "Printf", "Random", "SparseArrays"]); using Hypatia' "/tmp/$1" > /dev/null 2>&1
}
add master 56c0cb66
add dual 585b31a42281f885ecdc12493435aff1b74af880
add block d9cf1a1080db7945370b934071feff08813b966d
for n in master dual block block dual master; do
    echo "== $n"
    julia --project="/tmp/env-$n" scratch/cost/cost.jl
done
for n in master dual; do
    echo "== $n"
    julia --project="/tmp/env-$n" scratch/cost/sparse.jl
done
