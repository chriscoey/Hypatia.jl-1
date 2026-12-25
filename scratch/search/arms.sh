# one instrumented checkout and one environment for each version in ARMS
set -e
mkdir -p rows; lscpu | grep "Model name" | tee rows/machine.txt
first=
for v in $ARMS; do
  sha=$FULL; edits=()
  case $v in
    base) sha=$BASE;; seq) sha=$SEQ;; full) ;;
    v1) sha=$ONE;;
    v3) sha=$ONE; edits=("const PATH_BOUND = 1=>const PATH_BOUND = 3");;
    v10) sha=$ONE; edits=("const PATH_BOUND = 1=>const PATH_BOUND = 10");;
    v1p) sha=$ONE; edits=("const USE_WEIGHTS = true=>const USE_WEIGHTS = false");;
    vm) sha=$ONE; edits=("const USE_WEIGHTS = true=>const USE_WEIGHTS = false" "const USE_SUM = true=>const USE_SUM = false");;
    d0) sha=$ONE; edits=("    cent = (1 - alpha) * sqrt(alpha)=>    cent = 1 - alpha");;
    d2) sha=$ONE; edits=("    cent = (1 - alpha) * sqrt(alpha)=>    cent = (1 - alpha) * min(one(T), sqrt(100 * alpha))");;
    dn) sha=$ONE; edits=("    cent = (1 - alpha) * sqrt(alpha)=>    cent = (1 - alpha) * min(one(T), sqrt(stepper.searcher.num_factors * alpha))");;
    dnp) sha=$ONE; edits=("    cent = (1 - alpha) * sqrt(alpha)=>    cent = (1 - alpha) * min(one(T), sqrt(stepper.searcher.num_factors * alpha))" "const USE_WEIGHTS = true=>const USE_WEIGHTS = false");;
    dx) sha=9b5bb904e7c1c5dd877e62a4f2f7bcb4a2a6d755;;
    dxp) sha=9b5bb904e7c1c5dd877e62a4f2f7bcb4a2a6d755; edits=("const USE_WEIGHTS = true=>const USE_WEIGHTS = false");;
    e5) sha=3196847b1a4c358741a076adc90cfda5b6e92f34; edits=();;
    e4) sha=3196847b1a4c358741a076adc90cfda5b6e92f34; edits=("const USE_CENTADJ = true=>const USE_CENTADJ = false");;
    e5p) sha=3196847b1a4c358741a076adc90cfda5b6e92f34; edits=("const USE_WEIGHTS = true=>const USE_WEIGHTS = false");;
    e4p) sha=3196847b1a4c358741a076adc90cfda5b6e92f34; edits=("const USE_WEIGHTS = true=>const USE_WEIGHTS = false" "const USE_CENTADJ = true=>const USE_CENTADJ = false");;
    da) sha=6c367dc61214b33eeaf3b2eda4193471a9ed0905;;
    db) sha=7bd5fe40eb6867596f6ba780fc7470eaec456e9a;;
    ds) sha=702811428bc87ae1e135efe6223ea55fb09748df;;
    dc) sha=36957e285f5009ff0629654fa33fd37fb236a708;;
    dw) sha=b9cd185bb771fec48dcc553694739753727f5646;;
    di) sha=3ef7a61c36084df40edd64d2f66474e58b608821;;
    de) sha=868d33df6d3619328eae493151ea8afc6cca4b4e;;
    df) sha=ed4d5a971a9b62ba71c4f8ee5fddf8420752e221;;
    ms) sha=2a1fd587c8f302ac707c5641fe82d17b61036d7d;;
    row) edits=("(proxsqr_k < 1)=>(proxsqr_k < abs2(T(0.99)))" "    (proxsqr < 1) ||=>    (proxsqr < abs2(T(0.99))) ||");;
    n1) edits=("prev_sched - 2=>prev_sched - 1");; n3) edits=("prev_sched - 2=>prev_sched - 3");;
    r60) edits=("T(0.75)=>T(0.6)");; r85) edits=("T(0.75)=>T(0.85)");;
    a3) edits=("T(0.9999)=>T(0.999)");; a5) edits=("T(0.9999)=>T(0.99999)");;
  esac
  git worktree add -q -f --detach /tmp/src-$v $sha
  python3 scratch/search/instrument.py /tmp/src-$v "${edits[@]}" | tee -a rows/arms.txt
  if [ -z "$first" ]; then
    first=$v; cp -r examples /tmp/env-$v
    julia --project=/tmp/env-$v -e 'using Pkg; Pkg.develop(PackageSpec(path=ARGS[1])); Pkg.add(["GenericLinearAlgebra", "LinearMaps", "ForwardDiff", "CliqueTrees", "IterativeSolvers", "DynamicPolynomials"])' /tmp/src-$v >> rows/pkg.log 2>&1 || { cat rows/pkg.log; exit 1; }
  else
    cp -r /tmp/env-$first /tmp/env-$v; sed -i "s#/tmp/src-$first#/tmp/src-$v#" /tmp/env-$v/*.toml
  fi
done
for v in $ARMS; do julia --project=/tmp/env-$v -e 'using Hypatia; println(pathof(Hypatia)); pathof(Hypatia) == "/tmp/src-$(ARGS[1])/src/Hypatia.jl" || exit(1)' $v; done
