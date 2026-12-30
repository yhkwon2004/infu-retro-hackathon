#!/usr/bin/env python3
"""10 Hz 원파형 클립의 각 샘플에 그 시각의 10초 구간 상태 라벨을 붙이고 상태별 파일로 나눈다.
    python split_raw_by_state.py <10초 파일 글롭> <10 Hz 파일 글롭> <출력 폴더>"""
import sys, os, glob, shutil, pandas as pd
from multiprocessing import Pool
NAMES = ['normal', 'sway', 'slow_flow', 'occlusion', 'fast_flow', 'low_volume', 'line_pull', 'sensor_error', 'complete']

def one(a):
    i, fb, fr, tmp = a
    b = pd.read_csv(fb, usecols=[0, 1, 6]); b.columns = ['session_id', 'win_end', 'code']
    r = pd.read_csv(fr); r['win_end'] = ((r.t_sec * 10).round().astype(int) // 100 + 1) * 10       # 샘플이 속한 10초 구간의 끝 시각
    r = r.merge(b, on=['session_id', 'win_end'], how='left', validate='many_to_one')
    assert r.code.notna().all(), fr
    r.insert(4, 'label', r.code.astype(int).map(dict(enumerate(NAMES)))); cols = [c for c in r.columns if c not in ('win_end', 'code')]
    for c, g in r.groupby(r.code.astype(int)): g[cols].to_csv(f'{tmp}/{i:03d}_{c}.csv', index=False, header=False)
    return cols

if __name__ == '__main__':
    fb, fr, out = sorted(glob.glob(sys.argv[1])), sorted(glob.glob(sys.argv[2])), sys.argv[3]
    assert len(fb) == len(fr) and fb; tmp = out + '/_tmp'; os.makedirs(tmp, exist_ok=True)
    with Pool(4) as p: cols = p.map(one, [(i, b, r, tmp) for i, (b, r) in enumerate(zip(fb, fr))])[0]
    for c, name in enumerate(NAMES):
        with open(f'{out}/{c}_{name}.csv', 'wb') as o:
            o.write(('\ufeff' + ','.join(cols) + '\n').encode())
            for i in range(len(fb)):
                f = f'{tmp}/{i:03d}_{c}.csv'
                if os.path.exists(f):
                    with open(f, 'rb') as s: shutil.copyfileobj(s, o, 1 << 24)
    shutil.rmtree(tmp)
