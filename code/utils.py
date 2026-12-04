"""工具模块：数据加载、清洗、农历映射等共享函数"""
import pandas as pd
import numpy as np
import os
import warnings
from datetime import datetime, timedelta

warnings.filterwarnings('ignore')

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PATH_2025 = os.path.join(BASE, '附件', '附件1  2025数据集')
PATH_2026 = os.path.join(BASE, '附件', '附件2  2026数据集')

# ── 列名映射 ───────────────────────────────────────────
COLMAP = {'Data': 'DATE', 'Time': 'TIME', 'River Level': 'RIVER LEVEL'}

# 21列标准格式
COLS21 = ['DATE', 'TIME', 'RIVER LEVEL', 'R/W PUMP DUTY', 'R/W FLOW',
          'R/W NTU', 'R/W CLR', 'R/W PH', 'FILT. NTU', 'C/W WELL LEVEL',
          'PH', 'NTU', 'CLR', 'CL2', 'F/RIDE', 'ALUM', 'T/W PUMP DUTY',
          'T/W FLOW', '18ML LEVEL', '18ML FLOW', 'REMARKS']

# 17列格式的公共列
COMMON17 = ['DATE', 'TIME', 'RIVER LEVEL', 'R/W FLOW', 'R/W NTU', 'R/W CLR',
            'FILT. NTU', 'C/W WELL LEVEL', 'NTU', 'CLR', 'T/W FLOW']

NUM_COLS = ['RIVER LEVEL', 'R/W PUMP DUTY', 'R/W FLOW', 'R/W NTU', 'R/W CLR',
            'R/W PH', 'FILT. NTU', 'C/W WELL LEVEL', 'PH', 'NTU', 'CLR',
            'CL2', 'F/RIDE', 'ALUM', 'T/W PUMP DUTY', 'T/W FLOW',
            '18ML LEVEL', '18ML FLOW']

MONTH_ORDER = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'July', 'Aug',
               'Sep', 'Oct', 'Nov', 'Dec']

MONTH_MAP = {'Jan':1,'Feb':2,'Mar':3,'Apr':4,'May':5,'Jun':6,
             'July':7,'Aug':8,'Sep':9,'Oct':10,'Nov':11,'Dec':12}


def load_2025_data():
    """加载并清洗2025年全部12个月数据，返回统一DataFrame"""
    all_dfs = []
    for fn in sorted(os.listdir(PATH_2025)):
        if not fn.endswith('.xlsx'):
            continue
        f = os.path.join(PATH_2025, fn)
        df_raw = pd.read_excel(f)
        df_raw = df_raw.rename(columns=COLMAP)
        month_name = fn.replace('JBALB_', '').replace('2025.xlsx', '')
        cols = list(df_raw.columns)

        if 'R/W PUMP DUTY' in cols:
            df = df_raw[COLS21].copy()
        else:
            df = df_raw[COMMON17].copy()
            for extra in ['R/W PUMP DUTY', 'R/W PH', 'PH', 'CL2', 'F/RIDE',
                          'ALUM', 'T/W PUMP DUTY', '18ML LEVEL', '18ML FLOW',
                          'REMARKS']:
                df[extra] = np.nan

        df['MONTH'] = month_name
        all_dfs.append(df)

    merged = pd.concat(all_dfs, ignore_index=True)
    merged['DATE'] = pd.to_datetime(merged['DATE'], errors='coerce', dayfirst=True)

    # 清洗TIME列
    def clean_time(v):
        try:
            s = str(v).strip()
            if s.endswith('.0'):
                s = s[:-2]  # 去掉 ".0" (float 值)
            if s.endswith('.'):
                s = s[:-1]
            if s in ['nan', 'None', '']:
                return None
            s = s.zfill(4)
            h = int(s[:2])
            return h if 0 <= h <= 23 else None
        except:
            return None

    merged['HOUR'] = merged['TIME'].apply(clean_time)
    merged['DATETIME'] = merged.apply(
        lambda r: r['DATE'] + pd.Timedelta(hours=int(r['HOUR']))
        if pd.notna(r['DATE']) and pd.notna(r['HOUR']) else pd.NaT, axis=1)
    merged = merged.dropna(subset=['DATETIME'])
    merged = merged[merged['DATETIME'] > '2024-01-01']
    merged = merged.sort_values('DATETIME').reset_index(drop=True)

    # 转换数值列
    for c in NUM_COLS:
        merged[c] = pd.to_numeric(merged[c], errors='coerce')

    # 派生字段
    merged['DAY'] = merged['DATETIME'].dt.date
    merged['MONTH_NUM'] = merged['MONTH'].map(MONTH_MAP)
    merged['DAY_OF_WEEK'] = merged['DATETIME'].dt.dayofweek

    return merged


def load_2026_data():
    """加载2026年1-3月预测数据，返回统一DataFrame"""
    all_dfs = []
    for fn in sorted(os.listdir(PATH_2026)):
        if not fn.endswith('.xls'):
            continue
        f = os.path.join(PATH_2026, fn)
        df = pd.read_excel(f)
        df.columns = [c.strip() for c in df.columns]
        month = fn.replace('2026年', '').replace('.xls', '')
        df['MONTH'] = month  # '1月', '2月', '3月'

        def clean_time(v):
            try:
                s = str(int(v)).strip().zfill(4)
                return int(s[:2])
            except:
                return None

        df['HOUR'] = df['TIME'].apply(clean_time)
        df['TIME_STR'] = df['HOUR'].apply(lambda h: f'{h:02d}:00')
        all_dfs.append(df)

    merged = pd.concat(all_dfs, ignore_index=True)

    for c in NUM_COLS:
        if c in merged.columns:
            merged[c] = pd.to_numeric(merged[c], errors='coerce')

    return merged


def get_daily_ntu(df):
    """从小时级数据汇总为日均NTU"""
    daily = df.groupby('DAY').agg(
        ntu_mean=('NTU', 'mean'),
        ntu_std=('NTU', 'std'),
        ntu_min=('NTU', 'min'),
        ntu_max=('NTU', 'max'),
        n=('NTU', 'count')
    ).reset_index()
    daily['date'] = pd.to_datetime(daily['DAY'])
    daily = daily[daily['n'] >= 6].sort_values('date').reset_index(drop=True)
    return daily


# ── 农历相关映射（2025-2026年关键日期）─────────────────

def lunar_label_2025(date):
    """返回2025年日期的社会节律标签: 'workday', 'weekend', 'festival'"""
    from datetime import date as dt_date
    # 2025年春节: 1月29日 (正月初一)
    festival_start = dt_date(2025, 1, 22)  # 腊月廿三
    festival_end = dt_date(2025, 2, 3)     # 正月初六

    if hasattr(date, 'date'):
        d_obj = date.date()
    elif isinstance(date, dt_date):
        d_obj = date
    else:
        d_obj = dt_date(date.year, date.month, date.day)

    if festival_start <= d_obj <= festival_end:
        return 'festival'

    if d_obj.weekday() >= 5:
        return 'weekend'
    return 'workday'


def lunar_label_2026(date):
    """返回2026年日期的社会节律标签"""
    from datetime import date as dt_date
    # 2026年春节: 2月17日 (正月初一)
    festival_start = dt_date(2026, 2, 10)  # 腊月廿三
    festival_end = dt_date(2026, 2, 22)    # 正月初六

    if hasattr(date, 'date'):
        d_obj = date.date()
    elif isinstance(date, dt_date):
        d_obj = date
    else:
        d_obj = dt_date(date.year, date.month, date.day)

    if festival_start <= d_obj <= festival_end:
        return 'festival'

    if d_obj.weekday() >= 5:
        return 'weekend'
    return 'workday'


def get_target_dates():
    """返回2026年三个预测目标日期"""
    from datetime import date
    return [
        ('2026-02-01', date(2026, 2, 1), '周日/腊月十四', 'weekend'),
        ('2026-02-10', date(2026, 2, 10), '周二/腊月廿三小年', 'festival'),
        ('2026-02-20', date(2026, 2, 20), '周五/正月初四', 'festival'),
    ]
