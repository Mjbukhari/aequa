"""Coupled models (heat, thixotropy, FENE-P) against exact developed solutions, small budgets:
every certified bound must contain the true error. (Larger budgets: benchmarks/b5_coupled_exact.py.)"""
import subprocess, sys, json, os

def test_coupled_bounds_contain_true_errors():
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    subprocess.run([sys.executable, '-W', 'ignore', 'benchmarks/b5_coupled_exact.py', '200', '1'], cwd=here, check=True)
    out = json.load(open(os.path.join(here, 'benchmarks/results/b5_coupled_exact_200_1.json')))
    for name, r in out.items():
        bf = r['bound_flow']; ba = r.get('bound_T', r.get('bound_aux'))
        ta = r.get('true_T', r.get('true_aux'))
        assert bf is not None and ba is not None, f"{name}: no certificate"
        assert bf >= r['true_flow'], f"{name}: flow bound {bf} < true {r['true_flow']}"
        assert ba >= ta, f"{name}: aux bound {ba} < true {ta}"
