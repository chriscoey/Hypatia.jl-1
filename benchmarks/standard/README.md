# standard benchmark set

`instances.jl` lists 145 instances of the problems in the `examples/` folder, for comparing versions or options of Hypatia.
Together they use every cone that the examples have.

Run the set from the Hypatia directory with

```shell
julia --project=examples benchmarks/standard/run.jl
```

which writes one row per instance to `benchmarks/standard/raw/bench.csv`, including instances that fail.
All instances use the default tolerances and the same limits on time and iterations.

## how the instances were selected

The rule only uses the example, the cones, and the size of the model, which has `n` variables, `p` equalities, and `q` conic rows.
It never uses a status, a time, or an iteration count.

1. Start from the `fast` and `various` instances of all examples except CBLIB.
2. Keep those with `n + p + q >= 100` and `(n - p)^2 * q <= 1e11`, where the second quantity estimates the cost of one factorization.
3. Group them by example and set of cone types. From each group take the instance with the largest `n + p + q`, and the one nearest a tenth of that.
4. Take at most four per example. Order its groups by how many instances the rarest cone of the group has, take both instances of the first two groups, and then the larger ones of the others.
5. For every cone that has fewer than three instances, add the largest remaining ones that use it.

The two WSOS norm cones have one instance each, since the examples have no other instance of sufficient size.

## what to report

- The number of instances solved, nearly solved, and failed, with infeasible ones counted apart.
- Shifted geometric means of iterations and time, over the instances that all variants solve, and over all instances with failures counted at twice the limit.
- The version of Hypatia and of Julia, the number of threads, and the machine.
