from pathlib import Path
root = Path(__file__).resolve().parents[1]
backend = root / 'external' / 'RNN_generation'
required = [
    'configs.py',
    'launcher_of_clm.py',
    'data/guacamol_train.csv',
    'data/emsmiles.csv',
    'models/clm_rnn.py',
    'models/reg_rnn.py',
    'record/gutl-0050-12.2942.pth',
    'utils/smi_tools.py',
]
print('Backend path:', backend)
for rel in required:
    p = backend / rel
    print(('OK       ' if p.exists() else 'MISSING  ') + rel)
