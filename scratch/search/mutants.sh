# the new tests must pass with the change and fail without each part of it
C0=c76ab1b45d17e2b515385c2543baaded41698daa; C1=45f314359b045e62b97c4f9de3df97f982fc1558; C2=54163362b57e8a72286a62a4b53d58580e5862da; C3=f0be211900b1b1fdf7312039eeb8b868ada482c0
run() { # name sha file sed
  rm -rf /tmp/m; git worktree prune; git worktree add -q -f --detach /tmp/m $2
  [ -n "$3" ] && { sed -i "$4" /tmp/m/src/Solvers/$3; git -C /tmp/m diff --quiet && echo "MUTANT $1 changed nothing"; }
  julia --project=/tmp/e scratch/search/searchtest.jl > out-$1.txt 2>&1 && r=pass || r=fail
  echo "RESULT $1 $r" | tee -a results.txt; grep -E 'Test Failed|Error During|Expression' out-$1.txt | sort | uniq -c | head -8
}
git worktree add -q -f --detach /tmp/m $C3
julia --project=/tmp/e -e 'using Pkg; Pkg.develop(PackageSpec(path="/tmp/m")); Pkg.add("GenericLinearAlgebra")' > /dev/null 2>&1
run full $C3
head -n 60 out-full.txt | cut -c1-250
grep -q "RESULT full pass" results.txt || exit 1
run base $C0
run commit1 $C1
run commit2 $C2
run start $C3 steppers/combined.jl 's/prev_sched - 2/prev_sched - 0/'
run centstart $C3 steppers/combined.jl 's/stepper.cent_only ? 1 : max/false ? 1 : max/'
run failstart $C3 search.jl 's/^    return zero(T)$/    searcher.prev_sched = 1; return zero(T)/'
run ratio $C3 search.jl 's/T(0.75)/T(0.7)/'
run top $C3 search.jl 's/T(0.9999)/T(0.999)/'
run bottom $C3 search.jl 's/T(0.0005)/T(0.005)/'
run nurow $C3 search.jl 's/cones\[k\] isa Cones.Nonnegative ? one(T) : nu_k/false ? one(T) : nu_k/'
run bound99 $C3 search.jl 's/(proxsqr_k < 1)/(proxsqr_k < 0.98)/'
run bound99tau $C3 search.jl 's/    (proxsqr < 1)/    (proxsqr < 0.98)/'
run notau $C3 search.jl 's/    (proxsqr < 1)/    (proxsqr < 100)/'
