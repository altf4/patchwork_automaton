"""Load isolated cached A/B modules for read-only paired game analysis."""
import runpy
import sys

import patchwork_automaton.neural as neural

root = '/home/altf4/benchmarks/standard-action-roles-20261030'
neural.__path__.insert(0, root + '/modules')
sys.argv[0] = root + '/scripts/analyze_standard_role_ab.py'
runpy.run_path(sys.argv[0], run_name='__main__')
