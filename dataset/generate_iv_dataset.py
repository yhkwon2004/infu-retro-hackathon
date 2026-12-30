#!/usr/bin/env python3
"""수액(IV) 무게-흔들림 합성 데이터셋 생성기 v2

    python generate_iv_dataset.py human 20000 out/human     # 사람 병원
    python generate_iv_dataset.py vet   250   out/vet       # 동물병원

세션 하나를 10 Hz 로 연속 시뮬레이션한 뒤 10초/30초 창으로 집계하고, 세션당 60초 원파형 클립 2개를 따로 저장한다.
전부 물리 모델로 만든 합성 데이터이며 실측값은 들어 있지 않다. 같은 인자로 실행하면 같은 결과가 나온다."""
import sys, os, math, numpy as np, pandas as pd
from multiprocessing import Pool

SEED, FS, G, PART, CAP_H = 20261230, 10, 9.80665, 800, 24      # PART: 파일 하나에 담는 세션 수, CAP_H: 최대 기록 시간
nan = np.nan
visc_w = lambda T: 0.02414 * 10 ** (247.8 / (T + 273.15 - 140))          # 물의 점도(mPa·s), 온도 보정에 사용

# 수액: (분류, 점도 mPa·s @20C, 밀도 g/mL, 방울 크기 보정, 용기 후보)
FLUIDS = {
    'NS_0.9%':         ('crystalloid', 1.07, 1.005, 1.00, ('soft_bag', 'plastic_bottle')),
    'NS_0.45%':        ('crystalloid', 1.04, 1.002, 1.00, ('soft_bag', 'plastic_bottle')),
    'NaCl_3%':         ('hypertonic',  1.10, 1.020, 1.00, ('soft_bag', 'plastic_bottle')),
    'Hartmann_LR':     ('crystalloid', 1.09, 1.005, 1.00, ('soft_bag', 'plastic_bottle')),
    'PlasmaSolutionA': ('crystalloid', 1.10, 1.005, 1.00, ('soft_bag',)),
    'D5W':             ('dextrose',    1.15, 1.018, 1.00, ('soft_bag', 'plastic_bottle')),
    'D5NS':            ('dextrose',    1.18, 1.022, 1.00, ('soft_bag', 'plastic_bottle')),
    'D5_0.45NS':       ('dextrose',    1.16, 1.020, 1.00, ('soft_bag', 'plastic_bottle')),
    'D2.5_0.45NS':     ('dextrose',    1.10, 1.011, 1.00, ('soft_bag', 'plastic_bottle')),
    'Hartmann_D5':     ('dextrose',    1.20, 1.022, 1.00, ('soft_bag', 'plastic_bottle')),
    'D10W':            ('dextrose',    1.32, 1.037, 1.01, ('soft_bag', 'plastic_bottle')),
    'Mannitol_20%':    ('hypertonic',  1.75, 1.065, 1.02, ('soft_bag', 'glass_bottle')),
    'AminoAcid_10%':   ('nutrition',   1.45, 1.030, 1.03, ('soft_bag', 'glass_bottle')),
    'TPN_3in1':        ('nutrition',   2.00, 1.050, 1.08, ('soft_bag',)),
    'Lipid_20%':       ('nutrition',   2.60, 0.987, 1.15, ('soft_bag', 'glass_bottle')),
    'Albumin_5%':      ('colloid',     1.86, 1.015, 1.08, ('glass_bottle',)),
    'Albumin_20%':     ('colloid',     3.60, 1.055, 1.12, ('glass_bottle',)),
    'HES_6%':          ('colloid',     2.77, 1.025, 1.05, ('soft_bag',)),
    'Antibiotic_NS':   ('medication',  1.08, 1.006, 1.00, ('soft_bag', 'plastic_bottle')),
    'PRBC':            ('blood',       8.00, 1.075, 1.12, ('blood_bag',)),
    'WholeBlood':      ('blood',       4.50, 1.055, 1.10, ('blood_bag',)),
    'FFP':             ('blood',       1.65, 1.027, 1.05, ('blood_bag',)),
}
# 사람 병원 처방: (수액, 확률, 용량 후보 mL, 투여 시간 범위 분)
HUMAN_RX = [
    ('NS_0.9%', .20, (100, 250, 500, 1000), (30, 600)), ('Hartmann_LR', .12, (500, 1000), (60, 600)),
    ('PlasmaSolutionA', .06, (500, 1000), (60, 600)), ('NS_0.45%', .02, (500, 1000), (120, 720)),
    ('NaCl_3%', .01, (100, 250, 500), (60, 480)), ('D5W', .08, (100, 250, 500, 1000), (30, 600)),
    ('D5NS', .06, (500, 1000), (120, 720)), ('D5_0.45NS', .04, (500, 1000), (120, 720)), ('D10W', .04, (250, 500), (120, 600)),
    ('Antibiotic_NS', .13, (50, 100), (20, 60)), ('Mannitol_20%', .03, (100, 250, 500), (15, 60)),
    ('AminoAcid_10%', .04, (250, 500), (120, 480)), ('TPN_3in1', .03, (1000, 1500), (720, 1440)),
    ('Lipid_20%', .02, (100, 250, 500), (240, 720)), ('Albumin_5%', .02, (250, 500), (60, 240)),
    ('Albumin_20%', .03, (50, 100), (30, 120)), ('HES_6%', .03, (500,), (30, 240)),
    ('PRBC', .03, (250, 320, 400), (90, 240)), ('FFP', .01, (200, 250), (30, 90))]
VET_CRYSTALLOID = [('Hartmann_LR', .45), ('NS_0.9%', .20), ('PlasmaSolutionA', .10), ('Hartmann_D5', .10),
                   ('D2.5_0.45NS', .09), ('D5W', .04), ('NS_0.45%', .02)]
CATH_QMAX = {16: 180, 18: 100, 20: 60, 22: 35, 24: 20, 26: 13}           # 카테터 최대 유량 mL/min (물, 100 cmH2O)
LABEL_KO = {0: '정상', 1: '흔들림', 2: '저속', 3: '막힘', 4: '과속', 5: '잔량부족', 6: '라인당김', 7: '센서오류', 8: '투여완료'}
LABEL_EN = {0: 'normal', 1: 'sway', 2: 'slow_flow', 3: 'occlusion', 4: 'fast_flow', 5: 'low_volume', 6: 'line_pull',
            7: 'sensor_error', 8: 'complete'}
EVENT = ['none', 'occlusion', 'kink', 'free_flow', 'infiltration', 'positional', 'additive', 'complete']
MOTION = {'human': ['still', 'arm_move', 'bed_move', 'bump', 'walking', 'handling'],
          'vet':   ['still', 'limb_move', 'cage_move', 'bump', 'transport', 'handling']}
pick = lambda r, pairs: pairs[r.choice(len(pairs), p=np.array([p for _, p in pairs]) / sum(p for _, p in pairs))][0]


def tare_nominal(container, vol):
    """빈 용기 + 세트 일부(12 g)의 표준 무게"""
    if container == 'glass_bottle': return 70 + .55 * vol + 12
    if container == 'plastic_bottle': return 1.3 * (9 + 1.05 * math.sqrt(vol)) + 12
    return 9 + 1.05 * math.sqrt(vol) + 12


def rx_human(r):
    """사람 병원: 수액, 용량, 속도, 환경을 뽑는다"""
    i = r.choice(len(HUMAN_RX), p=np.array([x[1] for x in HUMAN_RX]) / sum(x[1] for x in HUMAN_RX)); fl, _, vols, (lo, hi) = HUMAN_RX[i]
    cls = FLUIDS[fl][0]; vol = int(r.choice(vols))
    group = str(r.choice(['adult', 'elderly', 'pediatric'], p=[.62, .25, .13]))
    setting = str(r.choice(['ward', 'icu', 'er', 'outpatient', 'recovery'], p=[.55, .10, .15, .12, .08]))
    if group == 'pediatric': vol = min(vol, 500)
    dur = math.exp(r.uniform(math.log(lo), math.log(hi)))
    if setting in ('er', 'recovery') and cls == 'crystalloid' and r.random() < .5: dur = r.uniform(20, 90)   # 급속 수액
    rate = vol / dur * 60
    gf = 15 if cls == 'blood' else 60 if (rate <= 60 and r.random() < .7) or (group == 'pediatric' and rate <= 120) else 20
    lim = lambda x: min(max(x, 5 * 60 / gf), 130 * 60 / gf)                 # 5~130 gtt/min 범위로 제한
    rate = lim(rate); phases = [(0., rate)]
    if dur > 60 and r.random() < .08:                                       # 중간에 처방 속도 변경
        phases.append((r.uniform(.15, .6) * vol / rate * 60, lim(rate * (r.uniform(.5, .8) if r.random() < .5 else r.uniform(1.25, 1.8)))))
    gauge = int(r.choice([24, 22])) if group == 'pediatric' else int(r.choice([18, 20])) if cls == 'blood' \
        else int(r.choice([18, 20, 22, 24], p=[.15, .40, .35, .10]))
    pole = str(r.choice(['wheeled_pole', 'bed_pole', 'ceiling_hook'], p={'ward': [.70, .15, .15], 'icu': [.20, .30, .50],
                        'er': [.50, .40, .10], 'outpatient': [.60, 0, .40], 'recovery': [.60, 0, .40]}[setting]))
    act = str(r.choice(['resting', 'normal', 'active'], p={'ward': [.30, .50, .20], 'icu': [.80, .20, 0], 'er': [.30, .50, .20],
                       'outpatient': [.50, .45, .05], 'recovery': [.70, .30, 0]}[setting]))
    if group == 'pediatric' and act == 'resting' and r.random() < .5: act = 'normal'
    return dict(fluid=fl, vol=vol, phases=phases, target=None, gf=gf, gauge=gauge, dial_p=.3, activity=act, pole=pole,
                ctx=dict(care_setting=setting, pole_type=pole, patient_group=group),
                ev_rate={'resting': 1., 'normal': 3.5, 'active': 8.}[act],
                ev_mix={'wheeled_pole': [.40, .12, .20, .28], 'bed_pole': [.45, .35, .15, .05], 'ceiling_hook': [.60, 0, .40, 0]}[pole],
                night_mult=.3, limb_sd=8., limb_clip=25., pos_p=.08,
                pull_rate={'resting': .2, 'normal': .6, 'active': 1.3}[act], pull_g=(15, 250), pull_dur=(3, 45),
                check_day=(45, 150), check_night=(90, 240), fault=(.5, .12), fault_mix=[.28, .30, .32, .10], fault_max=30,
                add_p=.04, L=(.30, .60) if pole == 'ceiling_hook' else (.17, .34), decay=(8, 40),
                H=(65, 105), pv=(5, 14), start_h=float(r.choice(24, p=np.r_[[.015] * 7, [.06] * 13, [.03] * 4] / 1.005)) + r.random())


def rx_vet(r):
    """동물병원: 종, 체중, 수액 계획을 뽑는다 (속도는 2024 AAHA 수액요법 지침 범위)"""
    sp = 'dog' if r.random() < .62 else 'cat'; dog = sp == 'dog'
    bw = float(np.clip(r.lognormal(math.log(6.5), .7), 1.5, 45)) if dog else float(np.clip(r.normal(4.3, 1.), 2, 8))
    plan = str(r.choice(['maintenance', 'surgery', 'shock', 'colloid', 'mannitol', 'transfusion', 'nutrition', 'drug'],
                        p=[.50, .20, .07, .03, .03, .07, .04, .06]))
    maint = bw * (2.5 if dog else 1.7) * r.uniform(.8, 1.2)                 # 유지량: 개 60, 고양이 40 mL/kg/일
    vols = (100, 250, 500, 1000); full = False
    if plan == 'maintenance':
        fl = pick(r, VET_CRYSTALLOID); q = maint * (r.uniform(1.2, 2.5) if r.random() < .5 else 1.)          # 탈수 교정분 포함
        phases = [(0., q)]; target = q * math.exp(r.uniform(math.log(3), math.log(24)))
    elif plan == 'surgery':
        fl = pick(r, VET_CRYSTALLOID[:3]); q = bw * (r.uniform(3, 7) if dog else r.uniform(2, 4))             # 마취 중: 개 5, 고양이 3 mL/kg/h 안팎
        phases = [(0., q)]; target = q * r.uniform(.5, 3)
    elif plan == 'shock':
        fl = pick(r, VET_CRYSTALLOID[:3]); b = bw * (r.uniform(15, 20) if dog else r.uniform(5, 10)); bd = r.uniform(12, 20)
        phases = [(0., b / bd * 60), (bd, maint * r.uniform(1., 2.))]; target = b + phases[1][1] * r.uniform(2, 12)
    elif plan == 'colloid':
        fl = 'HES_6%'; vols = (500,); target = bw * r.uniform(2, 5); phases = [(0., target / r.uniform(15, 60) * 60)]
    elif plan == 'mannitol':
        fl = 'Mannitol_20%'; vols = (100, 250); target = bw * r.uniform(2.5, 5); phases = [(0., target / r.uniform(15, 30) * 60)]
    elif plan == 'transfusion':
        fl = 'PRBC' if dog and r.random() < .8 else 'WholeBlood'; vols = (50, 125, 250, 450)
        target = bw * r.uniform(6, 12); h = r.uniform(2, 4)                 # 처음 30분은 천천히
        phases = [(0., bw * .5), (30., (target - bw * .25) / (h - .5))]
    elif plan == 'nutrition':
        fl = 'AminoAcid_10%' if r.random() < .8 else 'Lipid_20%'; vols = (100, 250, 500)
        q = bw * r.uniform(1, 3); phases = [(0., q)]; target = q * r.uniform(4, 12)
    else:
        fl = 'Antibiotic_NS'
        if r.random() < .5: vols = (50, 100); full = True; target = float(r.choice(vols)); phases = [(0., target / r.uniform(20, 60) * 60)]
        else: vols = (100, 250); q = bw * r.uniform(.5, 2); phases = [(0., q)]; target = q * r.uniform(4, 12)
    cand = [v for v in vols if v >= target]
    vol = int(target) if full else (cand[0] if r.random() < .6 else int(r.choice(cand))) if cand else vols[-1]
    target = min(target, vol); full = full or target >= .97 * vol
    gf = 20 if FLUIDS[fl][0] == 'blood' or max(q for _, q in phases) >= 100 else 60                     # 소형 환자는 60 gtt/mL 세트
    phases = [(t, min(max(q, 3.), 130 * 60 / gf)) for t, q in phases]        # 최소 3 mL/h, 최대 130 gtt/min
    gauge = int(r.choice([26, 24], p=[.3, .7])) if bw < 3 else int(r.choice([24, 22], p=[.6, .4])) if bw < 8 \
        else int(r.choice([22, 20])) if bw < 20 else int(r.choice([20, 18]))
    surg = plan == 'surgery'
    setting = 'surgery' if surg else 'treatment_room' if plan in ('shock', 'mannitol', 'colloid') else str(r.choice(['ward_cage', 'icu_cage'], p=[.75, .25]))
    pole = 'table_pole' if surg else str(r.choice(['cage_hook', 'floor_pole'], p=[.65, .35]))
    act = 'anesthetized' if surg else str(r.choice(['calm', 'normal', 'restless'], p=[.30, .45, .25]))
    return dict(fluid=fl, vol=vol, phases=phases, target=None if full else target, gf=gf, gauge=gauge, dial_p=.4, activity=act, pole=pole,
                ctx=dict(care_setting=setting, pole_type=pole, species=sp, body_weight_kg=round(bw, 1), plan_type=plan),
                ev_rate={'anesthetized': .8, 'calm': 2., 'normal': 6., 'restless': 14.}[act],
                ev_mix=[.20, 0, .70, .10] if surg else [.50, .25, .22, .03],
                night_mult=.5, limb_sd=7., limb_clip=20., pos_p=.05 if surg else .20,
                pull_rate={'anesthetized': .2, 'calm': .5, 'normal': 2., 'restless': 5.}[act], pull_g=(15, 400), pull_dur=(1, 30),
                check_day=(15, 40) if surg else (40, 120), check_night=(90, 300), fault=(.5, .15), fault_mix=[.32, .33, .23, .12], fault_max=45,
                add_p=.08, L=(.12, .25) if pole == 'cage_hook' else (.17, .34), decay=(6, 30),
                H=(40, 95) if pole == 'cage_hook' else (70, 125), pv=(3, 8),
                start_h=float(r.choice(24, p=np.r_[[.01] * 8, [.07] * 12, [.02] * 4] / 1.0)) + r.random())


def flow_sim(r, n, V0, vtbi, full, qrx, lvl_h, H, pv, Tf, mu20, dial, arm, fac, nurse, add, gauge, low_k):
    """10초 간격 유량. 유량 = 클램프 설정 x 유효 수두 x 크리프 / 점도 계수 x 이상 계수, 카테터 최대 유량으로 제한"""
    dt = 1 / 6; dP0 = H + lvl_h - pv
    mu = mu20 * visc_w(Tf) / visc_w(20.)
    if dial:   # 다이얼식 조절기: 눈금대로 맞추므로 점도가 높을수록 실제 유속이 낮다 (지수 0.4, 알부민 실측 비율 기준)
        vf = (mu / 1.07) ** .4; creep = r.uniform(0, .05); err = .07
    else:      # 롤러클램프: 방울을 세어 맞춘다. 저유량일수록 설정 오차와 크리프가 크다
        vf = mu / mu[0]; creep = min(r.uniform(.02, .16) * low_k, .6); err = min(.06 * low_k, .25)
    tau = r.uniform(1.5, 8); lt = math.log1p(120 / tau)
    qcap = (CATH_QMAX[gauge] * .7 / mu / 100).tolist(); vf = vf.tolist(); arm = arm.tolist(); fac = fac.tolist(); q0 = qrx.tolist(); nz = nurse.tolist()
    V, deliv, since, base = V0, 0., 0., q0[0] * r.normal(1, err)
    Vs = np.empty(n); Qs = np.empty(n)
    for i in range(n):
        dP = max(H + lvl_h * min(V / V0, 1.) - pv + arm[i], 3.); head = dP / dP0
        cr = max(1 - creep * math.log1p(since / tau) / lt, .3)
        if nz[i] and i:                                                     # 의료진 재조정
            if dial and r.random() < .7: base = q0[i] * r.normal(1, .05)    # 다이얼만 다시 맞춤
            else: base = q0[i] * r.normal(1, err) * vf[i] / head            # 방울을 세어 처방 속도로 맞춤
            since = 0.; cr = 1.
        q = min(max(base * cr * head / vf[i] * fac[i], 0.), qcap[i] * dP)
        if add and i == add[0]: V += add[1]; vtbi += add[1] if full else 0  # 약물 혼합 주입
        Vs[i], Qs[i] = V, q
        V -= q * dt; deliv += q * dt; since += dt
        if V <= .5 or deliv >= vtbi: return i + 1, Vs, Qs, max(V, 0.), True
    return n, Vs, Qs, V, False


def session(arg):
    prof, sid = arg; vet = prof == 'vet'
    r = np.random.default_rng([SEED, int(vet), sid])
    P = (rx_vet if vet else rx_human)(r)
    fl, vol, gf, gauge = P['fluid'], P['vol'], P['gf'], P['gauge']; cls, mu_nom, rho_nom, dk, conts = FLUIDS[fl]
    mu20 = mu_nom * r.normal(1, .15 if cls == 'blood' else .02); rho = rho_nom * r.normal(1, .0015)
    gf_true = gf * dk * r.normal(1, .03); dial = cls != 'blood' and r.random() < P['dial_p']
    cont = str(r.choice(conts)); V0 = vol * r.uniform(1.01, 1.06)
    full = P['target'] is None; vtbi = V0 if full else P['target']; target_nom = float(vol) if full else round(P['target'], 1)
    n10 = CAP_H * 360; start_h = P['start_h']; hod = (start_h + np.arange(n10) / 360) % 24; night = (hod >= 22) | (hod < 6)
    # --- 온도 ---
    Ta0 = r.uniform(20, 27)
    Ta = Ta0 + 1.2 * (np.sin(2 * np.pi * (hod - 9) / 24) - math.sin(2 * math.pi * (start_h - 9) / 24)) + np.cumsum(r.normal(0, .01, n10))
    Tf0 = r.uniform(25, 34) if fl == 'FFP' else r.uniform(4, 12) if cls == 'blood' and r.random() < .6 else Ta0 + r.normal(0, 1)
    Tf = Ta + (Tf0 - Ta0) * np.exp(-np.arange(n10) / 360.)                  # 수액 온도는 60분 시정수로 실온에 접근
    # --- 처방 속도 (mL/min), 카테터가 감당할 수 있는 범위로 조정 ---
    H = r.uniform(*P['H']); pv = r.uniform(*P['pv']); lvl_h = 3 + .6 * math.sqrt(vol)
    phases = P['phases']; qc0 = CATH_QMAX[gauge] * .7 / (mu20 * visc_w(Tf0) / visc_w(20.)) * (H + lvl_h - pv) / 100
    k = min(1., .8 * qc0 * 60 / max(q for _, q in phases)); phases = [(t, q * k) for t, q in phases]
    qrx = np.empty(n10)
    for tm, q in phases: qrx[int(tm * 6):] = q / 60
    main_q = phases[-1][1]; span = min(n10, int(1.15 * vtbi / main_q * 360) + 12)
    # --- 의료진 순회 ---
    nurse = np.zeros(n10, bool); tt = 0.
    while True:
        h = (start_h + tt / 60) % 24; tt += r.uniform(*(P['check_night'] if h >= 22 or h < 6 else P['check_day']))
        if tt * 6 >= n10: break
        nurse[int(tt * 6)] = True
    for tm, _ in phases[1:]: nurse[min(int(tm * 6), n10 - 1)] = True
    # --- 유량 이상 ---
    fac = np.ones(n10); code = np.zeros(n10, np.int8); nf = min(r.poisson(P['fault'][0] + P['fault'][1] * span / 360), 10)
    for _ in range(nf):
        s = int(r.integers(6, max(span - 6, 8))); kind = int(r.choice(4, p=P['fault_mix'])) + 1
        if kind == 4:                                                       # 침윤: 서서히 느려지고 다음 순회 때 발견
            d = int(r.uniform(10, 40) * 6); lv = r.uniform(.1, .5); e = min(s + d, n10)
            fac[s:e] = np.minimum(fac[s:e], np.linspace(1, lv, d)[:e - s]); nx = np.flatnonzero(nurse[e:]); e2 = e + nx[0] if len(nx) else n10
            fac[e:e2] = np.minimum(fac[e:e2], lv); code[s:e2] = 4
        else:
            d = int(r.uniform(2, P['fault_max'] if kind < 3 else 20) * 6)
            fac[s:s + d] = r.uniform(0, .05) if kind == 1 else r.uniform(.2, .55) if kind == 2 else r.uniform(1.6, 3.); code[s:s + d] = kind
            if s + d < n10: nurse[s + d] = True
    # --- 움직임 사건: (시작 s, 길이 s, 진폭 도, 종류, 수직 가속도 g, 감쇠 s) ---
    ev = []; arm = np.zeros(n10)
    for _ in range(r.poisson(P['ev_rate'] * CAP_H)):
        s = r.uniform(0, n10 * 10); i0 = int(s // 10)
        if night[i0] and r.random() > P['night_mult']: continue
        kind = int(r.choice(4, p=P['ev_mix'])) + 1
        d, a, vb = {1: (r.uniform(5, 60), r.uniform(1, 8), .004), 2: (r.uniform(20, 240), r.uniform(3, 15), .02),
                    3: (1., r.uniform(4, 32), .01), 4: (r.uniform(60, 900), r.uniform(5, 26), r.uniform(.02, .07))}[kind]
        ev.append((s, d, a, kind, vb, r.uniform(*P['decay'])))
        if kind == 1:
            arm[i0:] += r.normal(0, P['limb_sd'])                           # 자세가 바뀌면 카테터 높이가 달라진 채 유지
            if r.random() < P['pos_p']:                                     # 관절이 굽어 생기는 자세성 막힘
                i1 = i0 + int(r.uniform(.5, 10) * 6); fac[i0:i1] = np.minimum(fac[i0:i1], r.uniform(0, .5)); code[i0:i1] = np.where(code[i0:i1] == 0, 5, code[i0:i1])
        elif kind == 4: arm[i0:int((s + d) // 10) + 1] += r.normal(0, 6)
    arm = np.clip(arm, -P['limb_clip'], P['limb_clip'])
    pulls = [(r.uniform(0, n10 * 10), r.uniform(*P['pull_dur']), r.uniform(*P['pull_g'])) for _ in range(r.poisson(P['pull_rate'] * CAP_H))]
    for i in np.flatnonzero(nurse):                                         # 순회할 때 백과 라인을 만진다
        s = i * 10. + r.uniform(0, 5); ev.append((s, r.uniform(10, 60), r.uniform(1, 8), 5, .008, r.uniform(*P['decay'])))
        if r.random() < .5: pulls.append((s + r.uniform(0, 8), r.uniform(2, 10), r.uniform(10, 120) * (1 if r.random() < .6 else -1)))
    add = None
    if r.random() < P['add_p'] and nurse[:span].any(): add = (int(r.choice(np.flatnonzero(nurse[:span]))), r.uniform(2, 20))
    # --- 유량 시뮬레이션 ---
    low_k = 1 + 10 / max(main_q, 5.)
    kq, Vs, Qs, Vend, done = flow_sim(r, n10, V0, vtbi, full, qrx, lvl_h, H, pv, Tf, mu20, dial, arm, fac, nurse, add, gauge, low_k)
    tail = int(r.uniform(2, 8) * 6) if done else 0                          # 끝난 뒤 떼기 전까지의 기록
    n = min(kq + tail, n10) // 3 * 3
    if n < 30: return sid, None
    tail = n - min(kq, n)
    V10 = np.r_[Vs[:kq], np.full(tail, Vend)][:n]; Q10 = np.r_[Qs[:kq], np.zeros(tail)][:n]; code = code[:n].copy()
    if add and add[0] < n: code[add[0]:add[0] + 3] = np.where(code[add[0]:add[0] + 3] == 0, 6, code[add[0]:add[0] + 3])
    if tail: code[n - tail:] = 7
    rem10 = V10 - .5 if full else np.minimum(V10, vtbi - np.r_[0, np.cumsum(Qs[:kq] / 6)][:kq + 1][np.minimum(np.arange(n), kq)])
    rem10 = np.clip(rem10, 0, None)
    if tail: rem10[n - tail:] = 0
    ratio10 = Q10 / qrx[:n]; t_end = min(kq, n) / 6
    low = np.flatnonzero(rem10 < .1 * vtbi); t_low = low[0] / 6 if len(low) else nan
    M = n * 10 * FS; t = np.arange(M) / FS; t10 = np.arange(n) * 10.
    V = np.interp(t, t10, V10); Q = np.interp(t, t10, Q10)
    tare_nom = tare_nominal(cont, vol); tare = (tare_nom - 12) * r.normal(1, .06) + r.uniform(8, 16)
    m = V * rho + tare
    # --- 흔들림(진자) ---
    amp = np.full(M, abs(r.normal(.15, .08))); mot = np.zeros(M, np.int8); az_r = np.full(M, .0006)
    for s, d, a, kind, vb, td in ev:
        i0 = int(s * FS)
        if i0 >= M: continue
        i1 = min(int((s + d) * FS), M); i2 = min(int((s + d + 5 * td) * FS), M)
        x = t[i0:i1] - s; e = a * (1 - np.exp(-x / (.3 if kind == 3 else 3))) * (1 + .2 * np.sin(2 * np.pi * x / r.uniform(6, 20) + r.uniform(0, 6)))
        amp[i0:i1] = np.maximum(amp[i0:i1], e); mot[i0:i1] = kind; az_r[i0:i1] = np.maximum(az_r[i0:i1], vb)
        if i2 > i1: amp[i1:i2] = np.maximum(amp[i1:i2], (e[-1] if len(e) else a) * np.exp(-(t[i1:i2] - t[i1]) / td))
    L = r.uniform(*P['L']) * (1 + .08 * (1 - np.clip(V / V0, 0, 1))); f = np.sqrt(G / L) / (2 * np.pi)
    ph = 2 * np.pi * np.cumsum(f) / FS + r.uniform(0, 6.28)
    A = np.radians(amp); th = A * np.sin(ph); w = A * 2 * np.pi * f * np.cos(ph)
    az = az_r * r.standard_normal(M) + np.where(mot == 4, .6 * az_r * np.sin(2 * np.pi * 1.8 * t), 0)
    Fv = m * (np.cos(th) + L * w * w / G) * np.cos(th) + m * az             # 장력의 수직 성분 + 수직 충격
    Fv += m * r.normal(0, .012) * np.sin(th)                                # 로드셀 횡축 간섭
    pull = np.zeros(M)
    for s, d, g in pulls:
        i0 = int(s * FS); seg = pull[i0:i0 + int(d * FS)]
        if len(seg): seg += g * np.sin(np.pi * np.arange(len(seg)) / len(seg)) ** .5
    # --- 로드셀 ---
    gross = V0 * rho + tare; cap = next(c for c in (1000, 2000, 5000) if c >= 1.5 * gross or c == 5000) if r.random() < .6 else 5000
    sd = r.uniform(.06, .30) * math.sqrt(cap / 2000); off = r.normal(0, 1.5); gain = r.normal(1, .0015); tc = r.normal(0, .1)
    nd = n // 30 + 2; drift = np.interp(t, np.arange(nd) * 300., np.cumsum(r.normal(0, .12, nd))) + tc * np.interp(t, t10, Ta[:n] - Ta0)
    W = (Fv + pull) * gain + off + drift + sd * r.standard_normal(M)
    spike = np.zeros(M, np.int8); ns = r.poisson(1.5 * n / 360)             # ADC 튐
    if ns: si = r.integers(0, M, ns); W[si] += r.uniform(30, 400, ns) * r.choice([-1, 1], ns); spike[si] = 1
    ok = np.ones(n, bool)
    for _ in range(r.poisson(.12 * n / 360)): i0 = r.integers(n); ok[i0:i0 + r.integers(1, 13)] = False
    # --- IMU (걸이 상단, 회전축에서 5 cm) ---
    h = .05; al = np.gradient(w) * FS
    ax = np.sin(th) + h * al / G + .004 * r.standard_normal(M); ay = .25 * A * np.sin(ph + 1.1) + .004 * r.standard_normal(M)
    aZ = np.cos(th) + h * w * w / G + az + .004 * r.standard_normal(M); gy = np.degrees(w) + .15 * r.standard_normal(M)
    # --- 점적 센서: 방울 시각을 만들고 흔들림에 따라 누락/이중 검출 ---
    cum = np.r_[0, np.cumsum(Q / 60 / FS) * gf_true]; nd_ = int(cum[-1]); det = np.empty(0)
    if nd_ >= 2:
        td_ = np.interp(np.arange(1, nd_ + 1), cum, np.arange(M + 1) / FS); td_ += .0013 * np.gradient(td_) * r.standard_normal(nd_)
        pm = np.clip(.002 + .004 * amp[np.minimum((td_ * FS).astype(int), M - 1)], 0, .12); u = r.random(nd_); dbl = r.random(nd_) < .4 * pm
        det = np.sort(np.r_[td_[u > pm], td_[dbl] + r.uniform(.03, .08, dbl.sum())]); det = det[(det >= 0) & (det < M / FS)]
    di = (det * FS).astype(int); dgap = np.diff(det)

    def base(win):
        k = win * FS; nw = M // k; g = win // 10
        R = lambda x: x[:nw * k].reshape(nw, k); S = lambda x: x[:nw * g].reshape(nw, g)
        good = S(ok).all(1); w_ = R(W); ix = (np.arange(nw) + 1) * k - 1
        o = dict(k=k, nw=nw, R=R, S=S, good=good, w_=w_, ix=ix, t=(np.arange(nw) + 1) * win, inst=np.where(good, w_[:, -1], nan),
                 ampmax=R(amp).max(1), pmax=np.abs(R(pull)).max(1), ratio=S(ratio10).mean(1), rem=S(rem10)[:, -1], ev=S(code).max(1))
        lab = np.zeros(nw, int); lab[o['rem'] < .1 * vtbi] = 5; lab[o['ampmax'] >= 5] = 1; lab[o['pmax'] > 10] = 6
        lab[o['ratio'] > 1.4] = 4; lab[o['ratio'] < .6] = 2; lab[o['ratio'] < .1] = 3; lab[o['ev'] == 7] = 8; lab[~good] = 7
        o['lab'] = lab; return o

    split = 'train' if sid % 10 < 7 else 'val' if sid % 10 == 7 else 'test'; S_ = f'{"V" if vet else "H"}{sid:05d}'
    # ===== 1. 기본 10초 =====
    a = base(10); first = a['inst'][np.isfinite(a['inst'])][0]
    basic = pd.DataFrame({'s': S_, 't': a['t'], 'w': a['inst'].round(2), 'd': np.diff(a['inst'], prepend=nan).round(2), 'c': (first - a['inst']).round(2),
                          'l': [LABEL_KO[x] for x in a['lab']], 'lc': a['lab'], 'sp': split})
    # ===== 2. 전체 30초 =====
    a = base(30); R, S, nw, k, g, ix = a['R'], a['S'], a['nw'], a['k'], a['good'], a['ix']; nz = lambda x, q: np.where(g, x, nan).round(q)
    first = a['inst'][np.isfinite(a['inst'])][0]; w_ = a['w_']; mean = np.where(g, w_.mean(1), nan); med = pd.Series(np.where(g, np.median(w_, 1), nan))
    wd = w_ - w_.mean(1, keepdims=True); slope = lambda j: ((med - med.shift(j)) / (j * .5)).to_numpy()
    gyc = R(gy); hw = np.hanning(k); sp = np.abs(np.fft.rfft(gyc * hw, axis=1)); sp[:, :6] = 0; b = sp.argmax(1)
    grms = np.sqrt((gyc ** 2).mean(1)); sway = grms > 1.; fdom = np.where(sway, b / 30, nan)
    wsp = np.abs(np.fft.rfft(wd * hw, axis=1)) * 4 / k; b2 = np.clip(2 * b, 1, k // 2 - 1); rows = np.arange(nw)
    a2f = np.where(sway, np.maximum.reduce([wsp[rows, b2 - 1], wsp[rows, b2], wsp[rows, b2 + 1]]), nan)   # 흔들림 주파수 2배 성분
    g2 = gyc ** 2; g2 -= g2.mean(1, keepdims=True); corr = (wd * g2).mean(1) / (wd.std(1) * g2.std(1) + 1e-12)
    moving = grms > 2.; last = np.maximum.accumulate(np.where(moving, rows, -1))
    since_m = np.where(last >= 0, (rows - last) * 30, a['t']); mot5 = pd.Series(moving.astype(float)).rolling(10, min_periods=1).sum().to_numpy() * 30
    win_i = di // k; drops = np.bincount(win_i, minlength=nw)[:nw].astype(float)
    wi = win_i[1:]; cnt = np.bincount(wi, minlength=nw)[:nw]; s1 = np.bincount(wi, dgap, nw)[:nw]; s2 = np.bincount(wi, dgap ** 2, nw)[:nw]
    with np.errstate(all='ignore'):
        im = np.where(cnt > 0, s1 / cnt, nan); icv = np.where(cnt > 2, np.sqrt(np.clip(s2 / cnt - im ** 2, 0, None)) / im, nan)
    gm = drops * 2; g5 = pd.Series(gm).rolling(10, min_periods=1).mean().to_numpy()
    Tm = S(Tf[:n]).mean(1) + r.normal(0, .3, nw); Tam = S(Ta[:n]).mean(1) + r.normal(0, .2, nw); qr = S(qrx[:n])[:, -1]
    s5 = slope(10); fw = -s5 / rho_nom * 60; fd = g5 / gf * 60
    est = (mean - tare_nom) / rho_nom; w0 = mean[np.isfinite(mean)][0]; est_del = (w0 - mean) / rho_nom
    est_rem = np.clip(est if full else np.minimum(est, target_nom - est_del), 0, None)
    with np.errstate(all='ignore'):
        rt_gtt = np.where(g5 >= .5, est_rem * gf / g5, nan); rt_w = np.where(fw > 1, est_rem / fw * 60, nan)
    Vt = V[ix]; tmin = a['t'] / 60; amean = R(amp).mean(1)
    main = {'session_id': S_, 'split': split, 't_sec': a['t'], 'hour_of_day': np.floor((start_h + a['t'] / 3600) % 24 * 100) / 100,
            'weight_g': a['inst'].round(2), 'delta_w_g': np.diff(a['inst'], prepend=nan).round(2), 'cum_loss_g': (first - a['inst']).round(2),
            'label': [LABEL_EN[x] for x in a['lab']],
            'weight_mean_g': mean.round(2), 'weight_median_g': med.round(2).to_numpy(), 'weight_std_g': nz(wd.std(1), 3), 'weight_p2p_g': nz(np.ptp(w_, axis=1), 2),
            'weight_ema_g': med.ewm(alpha=.25, ignore_na=True).mean().round(2).to_numpy(),
            'weight_slope_1min_g_per_min': slope(2).round(3), 'weight_slope_5min_g_per_min': s5.round(3), 'weight_slope_15min_g_per_min': slope(30).round(3),
            'acc_x_rms_g': R(ax).std(1).round(4), 'acc_y_rms_g': R(ay).std(1).round(4), 'acc_z_rms_g': R(aZ).std(1).round(4), 'acc_z_p2p_g': np.ptp(R(aZ), axis=1).round(4),
            'gyro_rms_dps': grms.round(2), 'gyro_max_dps': np.abs(gyc).max(1).round(1), 'sway_freq_hz': fdom.round(2),
            'weight_2f_amp_g': nz(a2f, 3), 'weight_gyro2_corr': nz(corr, 3), 'motion_sec_5min': mot5.astype(int), 'sec_since_motion': since_m.astype(int),
            'drop_count_30s': drops.astype(int), 'drop_count_cum': np.cumsum(drops).astype(int), 'gtt_per_min': gm.astype(int), 'gtt_per_min_5min': g5.round(1),
            'drop_interval_mean_s': im.round(3), 'drop_interval_cv': icv.round(4),
            'flow_weight_ml_per_h': fw.round(1), 'flow_drop_ml_per_h': fd.round(1), 'flow_mismatch_pct': np.clip((fw - fd) / (qr * 60) * 100, -500, 500).round(1),
            'fluid_type': fl, 'container_type': cont, 'bag_volume_ml': vol, 'target_volume_ml': target_nom, 'density_g_per_ml': rho_nom,
            'viscosity_mpas': (mu_nom * visc_w(Tm) / visc_w(20.)).round(3), 'fluid_temp_c': Tm.round(1), 'ambient_temp_c': Tam.round(1),
            'drop_factor_gtt_per_ml': gf, 'set_type': 'dial_regulator' if dial else 'roller_clamp', 'catheter_gauge': gauge,
            'prescribed_gtt_per_min': (qr * gf).round(1), 'prescribed_ml_per_h': (qr * 60).round(1), 'head_height_cm': round(H, 1), **P['ctx'],
            'est_volume_ml': est.round(2), 'est_delivered_ml': est_del.round(2), 'est_remaining_ml': est_rem.round(2),
            'remain_time_gtt_min': rt_gtt.round(2), 'remain_time_weight_min': rt_w.round(2), 'remain_time_plan_min': (est_rem / qr).round(2),
            'y_true_weight_g': m[ix].round(2), 'y_true_volume_ml': Vt.round(2), 'y_remaining_to_target_ml': a['rem'].round(2), 'y_remaining_pct': (100 * a['rem'] / vtbi).round(2),
            'y_true_flow_ml_per_h': (R(Q).mean(1) * 60).round(2), 'y_flow_ratio': a['ratio'].round(3),
            'y_remaining_time_actual_min': np.clip(t_end - tmin, 0, None).round(2) if done else nan,
            'y_time_to_low_volume_min': np.clip(t_low - tmin, 0, None).round(2),
            'y_sway_amp_mean_deg': amean.round(2), 'y_sway_amp_max_deg': a['ampmax'].round(2), 'y_sway_level': np.digitize(a['ampmax'], [1, 5, 15]),
            'y_motion': [MOTION[prof][x] for x in R(mot).max(1)], 'y_event': [EVENT[x] for x in a['ev']],
            'y_line_pull_max_g': a['pmax'].round(1), 'y_spike_count': R(spike).sum(1),
            'y_weight_error_g': (a['inst'] - m[ix]).round(2), 'y_mean_weight_error_g': (mean - R(m).mean(1)).round(2), 'y_volume_error_ml': (est - Vt).round(2)}
    main = pd.DataFrame(main)
    # ===== 3. 10 Hz 원파형 60초 클립 2개 (하나는 가능하면 흔들림 구간) =====
    dcount = np.bincount(di, minlength=M)[:M]; c = np.flatnonzero(amp >= 3)
    starts = [int(r.integers(0, M - 600)), int(np.clip(r.choice(c) - 300, 0, M - 600)) if len(c) else int(r.integers(0, M - 600))]
    raws = []
    for j, s in enumerate(starts):
        q = slice(s, s + 600); nn = np.repeat(ok, 100)[q]
        raws.append(pd.DataFrame({'clip_id': f'{S_}_{j}', 'session_id': S_, 'split': split, 't_sec': t[q], 'weight_raw_g': np.where(nn, W[q], nan).round(2),
                                  'acc_x_g': ax[q].round(4), 'acc_y_g': ay[q].round(4), 'acc_z_g': aZ[q].round(4), 'gyro_dps': gy[q].round(2), 'drop_detected': dcount[q],
                                  'y_true_weight_g': m[q].round(2), 'y_angle_deg': np.degrees(th[q]).round(2), 'y_sway_amp_deg': amp[q].round(2),
                                  'y_line_pull_g': pull[q].round(1), 'y_flow_ml_per_h': (Q[q] * 60).round(1), 'y_motion': [MOTION[prof][x] for x in mot[q]]}))
    meta = dict(session_id=S_, split=split, data_source='synthetic', profile=prof, **P['ctx'], activity_profile=P['activity'], start_hour=round(start_h, 2),
                fluid_type=fl, fluid_class=cls, container_type=cont, bag_volume_ml=vol, initial_volume_ml=round(V0, 2), target_volume_ml=target_nom, run_to_empty=int(full),
                density_g_per_ml=rho_nom, actual_density_g_per_ml=round(rho, 4), viscosity_mpas_20c=mu_nom, actual_viscosity_mpas_20c=round(mu20, 3),
                drop_factor_gtt_per_ml=gf, actual_drop_factor_gtt_per_ml=round(gf_true, 2), set_type='dial_regulator' if dial else 'roller_clamp', catheter_gauge=gauge,
                rate_phases_min_mlh=';'.join(f'{tm:.0f}:{q:.1f}' for tm, q in phases), prescribed_gtt_per_min=round(phases[0][1] * gf / 60, 1),
                room_temp_c=round(Ta0, 1), initial_fluid_temp_c=round(Tf0, 1), head_height_cm=round(H, 1), venous_pressure_cmh2o=round(pv, 1),
                nominal_tare_g=round(tare_nom, 1), actual_tare_g=round(tare, 2), loadcell_capacity_g=cap, loadcell_noise_sd_g=round(sd, 3),
                loadcell_offset_g=round(off, 2), loadcell_temp_coef_g_per_c=round(tc, 3), infusion_min=round(t_end, 1), record_min=round(n / 6, 1), completed=int(done),
                staff_checks=int(nurse[:n].sum()), flow_faults=int(nf), motion_events=sum(e[0] < n * 10 for e in ev), line_pulls=sum(p[0] < n * 10 for p in pulls),
                additive_ml=round(add[1], 1) if add and add[0] < n else 0, adc_spikes=int(ns), n_rows_30s=len(main), n_rows_10s=len(basic))
    csv = lambda x: x.to_csv(index=False, header=False)
    return sid, (csv(basic), csv(main), ''.join(csv(x) for x in raws), meta, list(main), list(raws[0]))


if __name__ == '__main__':
    prof = sys.argv[1]; ns = int(sys.argv[2]); out = sys.argv[3]
    os.makedirs(out, exist_ok=True); metas = []; fh = {}; cur = None
    KO = ['세션ID', '타임스탬프(t)', '측정 무게(g)', '무게 변화량(Δw)', '누적 감소량(g)', '상태 라벨(Label)', '라벨코드', '분할']

    def put(name, hdr, txt):
        if name not in fh:
            fh[name] = open(os.path.join(out, name), 'w', encoding='utf-8-sig', newline=''); fh[name].write(','.join(hdr) + '\n')
        fh[name].write(txt)

    with Pool() as p:
        for sid, x in p.imap(session, [(prof, i) for i in range(1, ns + 1)], chunksize=4):
            if x is None: continue
            part = f'_part{(sid - 1) // PART + 1:02d}' if ns > PART else ''
            if part != cur:
                for f in fh.values(): f.close()
                fh = {}; cur = part
            a, b, c, m, hb, hc = x; metas.append(m)
            put(f'{prof}_1_basic_10s{part}.csv', KO, a); put(f'{prof}_2_full_30s{part}.csv', hb, b); put(f'{prof}_3_raw_10hz{part}.csv', hc, c)
    for f in fh.values(): f.close()
    pd.DataFrame(metas).to_csv(os.path.join(out, f'{prof}_4_sessions.csv'), index=False, encoding='utf-8-sig')
