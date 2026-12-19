"""Load isolated exact-role modules for read-only pre-extraction gate."""
import runpy
import sys

import patchwork_automaton.neural as neural

root = '/home/altf4/benchmarks/standard-action-roles-20261030'
neural.__path__.insert(0, root + '/modules')
sys.argv[0] = root + '/scripts/check_standard_role_sidecar.py'
runpy.run_path(sys.argv[0], run_name='__main__')
