#!/usr/bin/env python3
"""데모용 경량 모델 학습 + 시연 세션 추출.  python demo/train_demo_model.py  ->  demo/demo_data.js
사람 병원(1~4번 묶음)과 동물병원 데이터의 train 분할로 랜덤포레스트를 학습하고, test 분할 세션을 시연용으로 뽑는다.
브라우저에서 그대로 추론할 수 있게 트리를 배열로 내보낸다."""
import glob, json, numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import f1_score, mean_absolute_error as mae, accuracy_score

LABELS = ['normal', 'sway', 'slow_flow', 'occlusion', 'fast_flow', 'low_volume', 'line_pull', 'sensor_error', 'complete']
FEATS = ['weight_g', 'delta_w_g', 'weight_mean_g', 'weight_median_g', 'weight_std_g', 'weight_p2p_g', 'weight_ema_g',
         'weight_slope_1min_g_per_min', 'weight_slope_5min_g_per_min', 'weight_slope_15min_g_per_min',
         'acc_x_rms_g', 'acc_y_rms_g', 'acc_z_rms_g', 'acc_z_p2p_g', 'gyro_rms_dps', 'gyro_max_dps', 'sway_freq_hz',
         'weight_2f_amp_g', 'weight_gyro2_corr', 'motion_sec_5min', 'sec_since_motion',
         'drop_count_30s', 'gtt_per_min_5min', 'drop_interval_mean_s', 'drop_interval_cv',
         'flow_weight_ml_per_h', 'flow_drop_ml_per_h', 'flow_mismatch_pct',
         'bag_volume_ml', 'target_volume_ml', 'density_g_per_ml', 'viscosity_mpas', 'fluid_temp_c',
         'drop_factor_gtt_per_ml', 'catheter_gauge', 'prescribed_gtt_per_min', 'prescribed_ml_per_h', 'head_height_cm',
         'est_volume_ml', 'est_delivered_ml', 'est_remaining_ml', 'remain_time_gtt_min', 'remain_time_weight_min', 'remain_time_plan_min',
         'is_dial', 'flow_ratio_drop', 'est_remaining_pct']
SHOW = ['t_sec', 'hour_of_day', 'label', 'y_true_weight_g', 'y_true_volume_ml', 'y_remaining_to_target_ml', 'y_remaining_time_actual_min',
        'y_flow_ratio', 'y_sway_amp_max_deg', 'y_motion', 'y_event']
MISSING = -999.0

def prep(d):
    d = d.copy()
    d['is_dial'] = (d.set_type == 'dial_regulator').astype(float)
    d['flow_ratio_drop'] = d.flow_drop_ml_per_h / d.prescribed_ml_per_h          # 방울 기준 유속 / 처방 유속
    d['est_remaining_pct'] = 100 * d.est_remaining_ml / d.target_volume_ml
    return d

def X(d): return d[FEATS].fillna(MISSING).to_numpy(np.float32)

def export(rf, is_clf):
    out = []
    for est in rf.estimators_:
        t = est.tree_
        v = t.value[:, 0, :]
        out.append(dict(f=t.feature.tolist(), t=[round(float(x), 4) for x in t.threshold], l=t.children_left.tolist(), r=t.children_right.tolist(),
                        v=(v / v.sum(1, keepdims=True)).argmax(1).tolist() if is_clf else [round(float(x), 2) for x in v[:, 0]]))
    return out

def pick(te, targets, max_rows):
    """시연 세션 고르기: test 분할에서 80분 이상인 세션 가운데, 병상마다 대표 상황 하나가 뚜렷한 것. 조건에 맞는 세션이 없으면 조건을 차례로 푼다."""
    sh = te.groupby('session_id').label.value_counts(normalize=True).unstack(fill_value=0).reindex(columns=LABELS, fill_value=0)
    info = te.groupby('session_id').agg(rows=('label', 'size'), done=('y_remaining_time_actual_min', 'count'), fluid=('fluid_type', 'first')).reindex(sh.index)
    sh = sh[((info.rows >= 160) & (info.rows <= max_rows) & (info.done > 0) & ~info.fluid.isin(['PRBC', 'WholeBlood', 'FFP'])).to_numpy()]
    faults = ['slow_flow', 'occlusion', 'fast_flow', 'line_pull']; ids = []
    for tgt in targets:
        base = sh[~sh.index.isin(ids)]; c = base
        for lim in (.02, .05, .10, .20, 1.):
            other = base[[f for f in faults if f != tgt]].sum(1) <= lim
            c = base[other & (base.sway <= .03)] if tgt == 'calm' else base[other & base.sway.between(.08, .30)] if tgt == 'sway' \
                else base[other & (base.normal >= .45) & base[tgt].between(.04, .25)]
            if len(c): break
        if not len(c): c = base
        ids.append(c.normal.idxmax() if tgt == 'calm' else c.sway.idxmax() if tgt == 'sway' else (c[tgt] - .12).abs().idxmin())
    rest = sh[~sh.index.isin(ids)]; up = rest[rest.occlusion.between(.03, .15) & (rest.normal >= .6)]
    return ids, (up.index[0] if len(up) else rest.index[0])                # 뒤의 것은 업로드 체험용 세션

def run(name, files, targets, max_rows):
    D = prep(pd.concat([pd.read_csv(f) for f in files], ignore_index=True))
    tr, te = D[D.split == 'train'], D[D.split == 'test']
    ids, up = pick(te, targets, max_rows); print(name, 'demo sessions', ids, 'upload sample', up)
    a = tr.sample(min(len(tr), 400000), random_state=0)
    clf = RandomForestClassifier(24, max_leaf_nodes=400, min_samples_leaf=5, class_weight='balanced_subsample', n_jobs=2, random_state=0).fit(X(a), a.label)
    p = clf.predict(X(te))
    b = tr[tr.y_remaining_time_actual_min.notna()]; b = b.sample(min(len(b), 400000), random_state=1)
    reg = RandomForestRegressor(24, max_leaf_nodes=600, min_samples_leaf=5, n_jobs=2, random_state=0).fit(X(b), b.y_remaining_time_actual_min)
    c = te[te.y_remaining_time_actual_min.notna() & te.remain_time_gtt_min.notna()]; y = c.y_remaining_time_actual_min; pr = reg.predict(X(c))
    met = dict(train_rows=int(len(tr)), test_rows=int(len(te)), train_sessions=int(tr.session_id.nunique()), test_sessions=int(te.session_id.nunique()),
               label_macro_f1=round(f1_score(te.label, p, average='macro'), 3), label_accuracy=round(accuracy_score(te.label, p), 3),
               label_f1={k: round(v, 2) for k, v in zip(clf.classes_, f1_score(te.label, p, average=None, labels=clf.classes_))},
               remain_mae_ai=round(mae(y, pr), 1), remain_mae_gtt=round(mae(y, c.remain_time_gtt_min), 1), remain_mae_plan=round(mae(y, c.remain_time_plan_min), 1),
               remain_medae_ai=round(float(np.median(np.abs(y - pr))), 1), remain_medae_gtt=round(float((y - c.remain_time_gtt_min).abs().median()), 1),
               remain_medae_plan=round(float((y - c.remain_time_plan_min).abs().median()), 1))
    print(name, json.dumps(met, ensure_ascii=False))
    D[D.session_id == up].drop(columns=['is_dial', 'flow_ratio_drop', 'est_remaining_pct']).to_csv(f'demo/sample_upload_{name}.csv', index=False, encoding='utf-8-sig')
    keep =['session_id', 'fluid_type', 'container_type', 'set_type', 'care_setting', 'pole_type'] + [c for c in ('patient_group', 'species', 'body_weight_kg', 'plan_type') if c in D]
    sess = []
    for s in ids:
        d = te[te.session_id == s]
        row0 = d.iloc[0]
        sess.append(dict(meta={k: (row0[k].item() if hasattr(row0[k], 'item') else row0[k]) for k in keep} | dict(bag_volume_ml=int(row0.bag_volume_ml), target_volume_ml=float(row0.target_volume_ml),
                         drop_factor=int(row0.drop_factor_gtt_per_ml), prescribed_ml_per_h=float(row0.prescribed_ml_per_h), prescribed_gtt=float(row0.prescribed_gtt_per_min)),
                         x=[[None if v == MISSING else round(float(v), 3) for v in r] for r in X(d)],
                         show={k: [None if pd.isna(v) else (v if isinstance(v, str) else round(float(v), 2)) for v in d[k]] for k in SHOW}))
    return dict(labels=clf.classes_.tolist(), clf=export(clf, True), reg=export(reg, False), metrics=met, sessions=sess)

if __name__ == '__main__':
    out = dict(features=FEATS, missing=MISSING,
               human=run('human', sorted(glob.glob('human/csv/human_2_full_30s_part0[1-4].csv')), ['calm', 'sway', 'occlusion', 'fast_flow', 'slow_flow', 'line_pull'], 600),
               vet=run('vet', ['vet/vet_2_full_30s.csv'], ['sway', 'occlusion', 'slow_flow', 'line_pull'], 900))
    js = 'window.DEMO_DATA = ' + json.dumps(out, ensure_ascii=False, separators=(',', ':')) + ';\n'
    open('demo/demo_data.js', 'w', encoding='utf-8').write(js); print('demo_data.js', round(len(js) / 1e6, 2), 'MB')
