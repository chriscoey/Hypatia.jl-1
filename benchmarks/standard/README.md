# standard benchmark set

`instances.jl` lists 145 instances of the problems in the `examples/` folder, for comparing versions or options of Hypatia.
Together they use every cone that the `fast` and `various` instances of the examples use.

Run the set from the Hypatia directory with

```shell
julia --project=examples benchmarks/standard/run.jl
```

after adding this copy of Hypatia to the examples environment with `Pkg.develop`.
This writes one row per instance to `benchmarks/standard/raw/bench.csv`, or to the path given as an argument.
An instance that fails also has a row.
All instances use the default tolerances and the same limits on time and iterations.

To compare two versions of Hypatia, use the same `examples/` folder and the same package versions for both.

## how the instances were selected

The rule uses only the example, the cone types, and the number of variables `n`, equalities `p`, and conic rows `q`.
It uses no status, time, or iteration count.
The size of an instance is `n + p + q`, and ties go to the instance whose name and data sort first.

1. Start from the `fast` and `various` instances of all examples except CBLIB, native and JuMP, each distinct one once. The options of an instance are dropped.
2. Keep those of size at least 100 with `n > p` and `(n - p)^2 * q <= 1e11`. The last quantity estimates the cost of forming the reduced linear system. It does not count the cost of the cone oracles.
3. Group them by example and set of cone types. From each group take the largest instance, and the other one with size nearest a tenth of the largest.
4. Order the groups of each example by the number of instances from step 2 that use the group's rarest cone, fewest first, and then by the size of the largest instance, largest first. Take both instances of the first two groups and the largest of each other group, up to four per example.
5. For each cone, rarest first, add the largest remaining instances that use it until it has three. This can give an example more than four.

The two WSOS norm cones have one instance each, since no other instance with them passes step 2.

## what to report

- The number of instances solved, nearly solved, and failed.
  - Solved, if all of the named values are finite and at most `1e-5` in size:
    `Optimal` with `x_viol`, `y_viol`, `z_viol`, and `rel_obj_diff`; `PrimalInfeasible` with `x_viol`; `DualInfeasible` with `y_viol` and `z_viol`.
  - Nearly solved: `NearOptimal`, `NearPrimalInfeasible`, or `NearDualInfeasible`.
  - Failed: all others, including rows without a `status`. The column `script_status` only says whether the script finished.
- Shifted geometric means of `iters` (shift 1) and `solve_time` (shift 1 second), over the instances that all variants solve, and over all instances, with twice the limit for each one not solved.
- The commit of Hypatia, the version of Julia, the number of threads, and the machine.
