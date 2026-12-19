from pathlib import Path
import json
import joblib
import numpy as np
ROOT = Path(__file__).resolve().parent
schema = json.loads((ROOT/'schema.json').read_text())
report = json.loads((ROOT/'evaluation.json').read_text())
preprocessor = joblib.load(ROOT/'preprocessor.joblib')
target_scaler = joblib.load(ROOT/'target_scaler.joblib')
if report['selected_model'] == 'Neural network':
    import torch
    from torch import nn
    saved = torch.load(ROOT/'network.pt', map_location='cpu', weights_only=True)
    estimator = nn.Sequential(nn.Linear(saved['input_size'],64),nn.ReLU(),nn.Dropout(0.10),
        nn.Linear(64,32),nn.ReLU(),nn.Dropout(0.10),nn.Linear(32,1))
    estimator.load_state_dict({key.removeprefix('layers.'):value for key,value in saved['state_dict'].items()})
    estimator.eval()
else:
    estimator = joblib.load(ROOT/'estimator.joblib')
def predict(frame):
    encoded = preprocessor.transform(frame[schema['features']]).astype(np.float32)
    if report['selected_model'] == 'Neural network':
        with torch.no_grad():
            scaled = estimator(torch.from_numpy(encoded)).numpy().ravel()
    else:
        scaled = estimator.predict(encoded)
    log_price = target_scaler.inverse_transform(np.asarray(scaled).reshape(-1,1)).ravel()
    return np.maximum(0,np.expm1(np.clip(log_price,-20,20)))
