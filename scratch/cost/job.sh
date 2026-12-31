#!/bin/bash
# times of two versions on one machine, in the order A B B A
set -euo pipefail
lscpu | grep 'Model name'
add() {
    git worktree add -q "/tmp/$1" "$2"
    mkdir "/tmp/env-$1"
    julia --project="/tmp/env-$1" -e 'using Pkg; Pkg.develop(PackageSpec(path=ARGS[1])); Pkg.add(["LinearAlgebra", "Printf", "Random", "SparseArrays"]); using Hypatia' "/tmp/$1" > /dev/null 2>&1
}
add master 56c0cb66
add final ee788dc8aba7089173fe3a09d20cbd34d23377b0
for n in master final final master; do
    echo "== $n"
    julia --project="/tmp/env-$n" scratch/cost/cost.jl
done
