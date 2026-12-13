"""Data alarm on Poiseuille flow (small budget): the certified lower bound never exceeds the true misfit,
clean data give no alarm, corrupted data and a wrong model give an alarm."""
import subprocess, sys, json, os

def test_data_alarm():
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    subprocess.run([sys.executable, '-W', 'ignore', 'benchmarks/b6_data_alarm.py', '60'], cwd=here, check=True)
    out = json.load(open(os.path.join(here, 'benchmarks/results/b6_data_alarm_60.json')))
    for r in out.values():
        assert r['M_lower'] <= r['M_true'] + 1e-12
    assert out['clean']['verdict'].startswith('no alarm')
    assert out['corrupt']['verdict'].startswith('ALARM')
    assert out['wrong']['verdict'].startswith('ALARM')
