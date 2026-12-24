# run the script with every version, at most four at a time, two for the standard set because of the memory
one() {
  v=$1; t=$2; export ARM=$v REAL=$t
  p="julia --project=/tmp/env-$v"
  if [ $SCRIPT = status ]; then
    mkdir -p rows/$v
    for r in Float64 Float32 BigFloat; do $p scratch/search/structured.jl $r rows/$v/structured-$r.txt; $p scratch/search/illposed.jl $r 300 rows/$v/illposed-$r.txt; done
    for r in Float64 Float32; do $p scratch/search/unit.jl $r rows/$v/unit-$r.txt; done
    $p scratch/search/known.jl Float64 1:4 rows/$v/known-Float64.txt
  else
    $p scratch/search/$SCRIPT.jl
  fi > rows/log-$v-$t.txt 2>&1 || echo "failed $v $t"
}
export -f one
for t in $REALS; do for v in $ARMS; do echo $v $t; done; done | xargs -P $([ $SCRIPT = std ] && echo 2 || echo 4) -L 1 bash -c 'one $0 $1'
grep -h '^ROW' rows/log-*.txt | cut -c1-200 | tail -n 300 || true
for f in rows/log-*.txt; do echo "== $f"; grep -v '^ROW' $f | tail -n 3 | cut -c1-300; done
