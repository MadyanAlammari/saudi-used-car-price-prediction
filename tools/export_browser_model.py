"""Export the evaluated artifacts for serverless inference; never retrain a model."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'release'))
import inference

numeric = inference.preprocessor.named_transformers_['numeric']
imputer, scaler = numeric.named_steps['impute'], numeric.named_steps['scale']
encoder = inference.preprocessor.named_transformers_['categorical']
state = inference.estimator.state_dict()
payload = {
    'format': 'saudi-car-mlp-v1',
    'schema': inference.schema,
    'evaluation': inference.report['holdout'],
    'test_rows': inference.report['test_rows'],
    'scope': inference.report['scope'],
    'numeric': {
        'imputer_statistics': imputer.statistics_.tolist(),
        'missing_indicators': imputer.indicator_.features_.tolist(),
        'mean': scaler.mean_.tolist(), 'scale': scaler.scale_.tolist(),
    },
    'categorical': [values.tolist() for values in encoder.categories_],
    'target': {
        'mean': float(inference.target_scaler.mean_[0]),
        'scale': float(inference.target_scaler.scale_[0]),
    },
    'layers': [
        {'weight': state[f'{index}.weight'].tolist(), 'bias': state[f'{index}.bias'].tolist()}
        for index in [0, 3, 6]
    ],
    'source_network_sha256': hashlib.sha256((ROOT / 'release/network.pt').read_bytes()).hexdigest(),
}
(ROOT / 'web/model.json').write_text(json.dumps(payload, separators=(',', ':')), encoding='utf-8')

# Generate fictional inputs from the schema, not source advertisement records.
rng = np.random.default_rng(42)
cases = [dict(inference.schema['example'])]
for index in range(250):
    row = {name: str(rng.choice(values)) for name, values in inference.schema['options'].items()}
    row['Type'] = str(rng.choice(inference.schema['model_pairs'][row['Make']]))
    for name in inference.schema['numeric']:
        low, high = inference.schema['ranges'][name]
        row[name] = float(rng.uniform(low, high))
    row['Year'] = int(round(row['Year']))
    row['Mileage'] = int(round(row['Mileage']))
    if index % 25 == 0:
        row['Engine_Size'] = None
    cases.append(row)
predictions = inference.predict(pd.DataFrame(cases))
fixtures = [{'input': row, 'expected_SAR': float(prediction)} for row, prediction in zip(cases, predictions)]
(ROOT / 'tests/inference_fixtures.json').write_text(json.dumps(fixtures, indent=2), encoding='utf-8')
print('Exported original fitted network and', len(fixtures), 'synthetic parity fixtures.')
