# stepper comparisons

Scripts in this directory are used for comparing stepping procedures in Hypatia
on problems in the `examples/` folder.
The following instructions should work from a Linux/macOS shell/terminal.

## All-cone CombinedStepper ladder

From the checkout root, use Julia 1.11 or newer. The examples environment resolves Hypatia from this checkout. The ten compressed CBLIB files listed below must be in one directory.

```sh
julia -t1 --project=examples -e 'using Pkg; Pkg.instantiate()'
julia -t1 --project=examples benchmarks/stepper/run.jl --list
julia -t1 --project=examples benchmarks/stepper/run.jl \
  --cblib "$CBLIB_DIR" --configs 0,1,2,3,4,5,6,7,fifth,transport,exact \
  --tolerances default,1e-10 --output results/stepper.csv
```

The full matrix has 396 models and 8,712 rows on the round-7 catalog. Each process verifies one Julia thread and sets BLAS to one thread. To run eight independent shards, with one writer per output file, use the following shell commands. Repeating the command resumes completed rows. The CSV stores the checkout SHA and a content hash of the tracked solver, examples and driver inputs. A different source or measurement mode requires a separate output file.

```sh
export HYPATIA_CBLIB_DIR="$CBLIB_DIR"
for i in 1 2 3 4 5 6 7 8; do
  julia -t1 --project=examples benchmarks/stepper/run.jl \
    --shard "$i/8" --output results/stepper.csv > "stepper-$i.log" 2>&1 &
done
wait
```

The default config and tolerance lists in shard mode are the full lists above. Each worker writes `results/stepper.i-of-8.csv` by atomic replacement after every row. Pass `--instances JuMP/signomialmin/1,CBLIB/expdesign_D_8_4` to select model IDs printed by `--list`. Sharding strides the selected model list before solving. `--real Float64|Double64` sets the solver precision (default `Float64`) and fills the CSV `real` column. For `Double64` the model is built in Float64, promoted, and solved with the same configuration and the Float64 tolerance values; sparse `LinMatrixIneq` data are made dense because CHOLMOD has no `Double64` method. `--counts-only` skips the phase instrumentation and leaves time fields empty. No-argument invocation retains the historical benchmark below.

| Config | Change from the preceding numbered rung |
|---|---|
| 0 | Master CombinedStepper |
| 1 | N1 point and its native Hessian, master adjustments at the accepted point |
| 2 | Matched mixed third derivative |
| 3 | Degree-two division and scalar gap repair |
| 4 | Rank-two secant polish |
| 5 | Radial normalization |
| 6 | Gram-coordinate evaluation of mixed products |
| 7 | Homogeneous output modification |
| fifth, transport, exact | Rung 3 with the forward fifth point, with transport, or with the native NT point for supported self-scaled types, respectively |

The driver preserves the example formulation and random seed. Default means native solver tolerances. Tight sets feasibility and both optimality tolerances to `1e-10`. Objective uses the example's optimization sense. Solve seconds come from Hypatia, setup seconds cover constructing the point and metric, corrector seconds exclude the polynomial division, and division seconds cover its two applications of the mixed tensor and the scalar gap repair. The instrumented phases are contained in solve time. Native KKT factorization and line search are included in solve time. Timings include any first-use compilation inside a solve. A build or solver exception is recorded with its diagnostic.

## install Julia and dependencies

Download the CBLIB instances (see https://cblib.zib.de/download/readme.txt)
for the CBLIB example (at `Hypatia/examples/CBLIB/JuMP_test.jl`) by running in
the shell (from the home directory):

```shell
cd ~
mkdir -p cblib
cd cblib
wget -r -l1 -np http://cblib.zib.de/download/all/ -A expdesign_D_8_4.cbf.gz,port_12_9_3_a_1.cbf.gz,tls4.cbf.gz,ck_n25_m10_o1_1.cbf.gz,rsyn0805h.cbf.gz,2x3_3bars.cbf.gz,HMCR-n20-m400.cbf.gz,classical_20_0.cbf.gz,achtziger_stolpe06-6.1flowc.cbf.gz,LogExpCR-n100-m400.cbf.gz
```

Check that these `.cbf.gz` files (and possibly some extra files that can be
ignored) are in a new folder `~/cblib/cblib.zib.de/download/all/`.

Install the selected version of Julia (e.g. v1.7) from
https://julialang.org/downloads/.

Start Julia (e.g. `~/julia/julia`) from the shell and enter Julia's pkg mode by typing `]`.
Install Hypatia and the script dependencies:

```
pkg> dev Hypatia
pkg> add Combinatorics CSV DataFrames DataStructures DelimitedFiles Distributions
pkg> add DynamicPolynomials ForwardDiff JuMP PolyJuMP Random SemialgebraicSets
pkg> add SpecialFunctions SumOfSquares Test Printf BenchmarkProfiles
```

Exit Julia.
Set the desired version of Hypatia (e.g. v0.5.2-patch) with:

```shell
cd ~/.julia/dev/Hypatia
git checkout v0.5.2-patch
```

Update packages by starting Julia again and typing `]`, then:

```
pkg> up
```

Exit Julia, and change directory to the benchmarks/stepper folder:

```shell
cd ~/.julia/dev/Hypatia/benchmarks/stepper
```

## run.jl script

This script does not spawn processes, as it should not encounter fatal errors and
should not require time limits.
It puts output files into the `raw/` folder, specifically a csv file that is used
by the analysis script, and a txt file of script progress and solver printouts.

Start a GNU Screen from the shell by typing `screen`
(see https://www.gnu.org/software/screen/ for installation).

Run (from the benchmarks/stepper directory):

```shell
mkdir -p raw
killall julia; ~/julia/julia run.jl &> raw/bench.txt
```

If the script errors in the next few minutes, follow the error messages to debug,
or if that fails, try starting Julia and running:

```julia
include("run.jl")
```

Follow any prompts or error instructions (e.g. to install missing packages).

If the script does not error after a few minutes, detach from the GNU Screen
session by typing `ctrl+a` then `d` (to later reattach, type `screen -r`).
Monitor the progress of the script by typing:

```shell
cat raw/bench.txt
tail -f raw/bench.txt
```

The script should take a day or two to finish.

## analyze.jl script

This script reads the csv output of the run.jl script, `raw/bench.csv`, and
analyzes these results, outputting analysis/summaries into files in the
`analysis/` folder and printing some information to the shell.

Start Julia (from the benchmarks/stepper directory) and run:

```julia
include("analyze.jl")
```

Follow any error messages to debug.
The script should take at most a couple of minutes.
When finished, inspect the files in the `analysis/` folder.
