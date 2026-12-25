# count trial points and perturb the step lengths in a checkout: instrument.py <dir> [old=>new ...], the
# replacements are for the runs with other constants
import re, sys
d = sys.argv[1] + '/src/Solvers/'
def edit(f, reps):
    s = open(d + f).read()
    for a, b in reps:
        assert s.count(a) >= 1, (f, s.count(a), a)
        s = s.replace(a, b)
    open(d + f, 'w').write(s)
for r in sys.argv[2:]:
    a, b = r.split('=>')
    f = 'steppers/combined.jl' if 'prev_sched' in a or 'cent =' in a else 'search.jl'
    edit(f, [(a, b)])
    print('replaced', a, 'by', b)
s = open(d + 'search.jl').read()
s = re.sub(r'(alpha = searcher\.alpha_sched\[\w+\])', r'\1 * (1 - STUDY.k[] * T(1e-13))', s, count=1)
assert 'STUDY.k[]' in s
open(d + 'search.jl', 'w').write(s)
edit('search.jl', [
    ('mutable struct StepSearcher', 'const STUDY = (; k = Ref(0), trials = Ref(0), checks = Ref(0), exact = Ref(0), steps = Any[])\n\nmutable struct StepSearcher'),
    ('    cand = stepper.temp\n', '    cand = stepper.temp\n    STUDY.trials[] += 1\n'),
    ('    Cones.load_point(cone_k, cand.primal_views[k], irtmu)\n', '    STUDY.checks[] += 1\n    Cones.load_point(cone_k, cand.primal_views[k], irtmu)\n'),
    ('Cones.check_numerics(cone_k)', '(STUDY.exact[] += 1; Cones.check_numerics(cone_k))'),
])
kind = 'stepper.unadj_only, stepper.cent_only' if 'cent_only' in open(d + 'steppers/combined.jl').read() else 'false, false'
edit('steppers/combined.jl', [('    update_stepper_points(alpha, point, stepper, false)\n',
    '    push!(STUDY.steps, (Float64(alpha), ' + kind + '))\n    update_stepper_points(alpha, point, stepper, false)\n')])
