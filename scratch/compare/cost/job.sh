#!/bin/bash
# whole solves with one cone of dimension 100 000, two versions on one machine, in the order A B B A
set -euo pipefail
lscpu | grep 'Model name'
sudo sysctl -q kernel.perf_event_paranoid=-1 || true
{ sudo apt-get install -y -q linux-tools-common "linux-tools-$(uname -r)" > /dev/null 2>&1 && perf stat -e instructions:u true 2>&1 | grep -i instr; } || echo "no counter of instructions"
add() {
    git worktree add -q "/tmp/$1" "$2"
    mkdir "/tmp/env-$1"
    julia --project="/tmp/env-$1" -e 'using Pkg; Pkg.develop(PackageSpec(path=ARGS[1])); Pkg.add(["LinearAlgebra", "Printf", "Random"]); using Hypatia' "/tmp/$1" > /dev/null 2>&1
}
while read -r n sha; do [ "${n:0:1}" = "#" ] || add "$n" "$sha"; done < scratch/compare/commits.txt
for n in master sign sign master; do
    echo "== $n"
    julia --project="/tmp/env-$n" scratch/compare/cost/cost.jl
done
