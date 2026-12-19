import csv, joblib, numpy as np
from starter import rows, load

# --- Диагностика forecast vs история [0, 20) с на test ---
print('query_id     | last   | mean20 | pred_5 | pred_10 | delta_5 | delta_10')
print('-'*72)
with open('submission/forecast.csv', encoding='utf-8-sig') as f:
    sub_f = list(csv.DictReader(f))
pred_map = {(r['query_id'], int(r['horizon_s'])): float(r['predicted_index']) for r in sub_f}

test_qids = sorted(set(r['query_id'] for r in rows('history') if r['split'] == 'test'))
for q in test_qids:
    yh, _ = history_series(load(q))
    p5, p10 = pred_map[(q, 5)], pred_map[(q, 10)]
    print(f'{q} | {yh[-1]:.4f} | {yh.mean():.4f} | {p5:.4f} |  {p10:.4f} | {p5-yh[-1]:+.4f} |  {p10-yh[-1]:+.4f}')

# --- Веса обученных Ridge ---
bundle = joblib.load('model_forecast.joblib')
for h in (5, 10):
    info = bundle['models'][h]
    ridge = info['model'].named_steps['ridge']
    print(f"\nh={h} ({info['feat_name']}, alpha={info['alpha']:.3f}): intercept={ridge.intercept_:.4f}, coef={np.round(ridge.coef_, 4)}")