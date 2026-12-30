#!/bin/bash
# usage: job.sh <set> <name> <commit>. Solve the models of one set with one version of Hypatia
set -euo pipefail
set=$1; D=$PWD/scratch/compare
export NAME=$2 OUT=$PWD/rows/$2-$1.txt
mkdir -p rows; : > "$OUT"
git worktree add -q /tmp/src "$3"
cp -r examples /tmp/env
julia --project=/tmp/env -e 'using Pkg; Pkg.develop(PackageSpec(path="/tmp/src")); Pkg.add("GenericLinearAlgebra"); using Hypatia; println(pkgdir(Hypatia))'
run() { julia --project=/tmp/env "$@"; }
option() { # tag and solver options
    run "$D/families/run.jl" opts "$@"
}
case $set in
    families) for f in rand app1 app2 ill f2; do run "$D/families/run.jl" "$f"; done ;;
    options1) option r10 default_tol_relax=10; option r1000 default_tol_relax=1000 ;;
    options2) option r01 default_tol_relax=0.01; option t10 tol_rel_opt=1e-10 tol_feas=1e-10 tol_abs_opt=1e-12 ;;
    large1) run "$D/large/sweep.jl"; run "$D/large/bigbx.jl" ;;
    large2) run "$D/large/bigm.jl"; run "$D/large/infeas.jl"; run "$D/large/nearrows.jl" ;;
    accuracy1) run "$D/examples/accuracy.jl" 5 heldout:109 heldout:97 heldout:93 heldout:70 heldout:52 heldout2:48 "regionofattr:(10,true)" ;;
    accuracy2) run "$D/examples/accuracy.jl" 3 "lotkavolterra:(4,)" ;;
    known*) last=$((5 * ${set#known})); run "$D/known/run.jl" $((last - 4)) "$last" ;;
    examples*) run "$D/examples/run.jl" "${set#examples}" 6 ;;
esac
wc -l "$OUT"
