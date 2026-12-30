#!/bin/bash
# a copy of the sources of each version with timers, and an environment on it
set -euo pipefail
D=$(cd "$(dirname "$0")" && pwd)
while read -r name sha; do
    mkdir -p "/tmp/src-$name"
    git archive "$sha" | tar -x -C "/tmp/src-$name"
    python3 -I "$D/add_timers.py" "/tmp/src-$name"
    julia --project="/tmp/env-$name" -e 'using Pkg; Pkg.develop(path=ARGS[1]); Pkg.add([PackageSpec(name="JuMP", version="1.33.0"), PackageSpec(name="MathOptInterface", version="1.56.1"), PackageSpec(name="OrderedCollections", version="1.8.2")]); Pkg.precompile(); Pkg.status()' "/tmp/src-$name"
done < "$D/commits.txt"
