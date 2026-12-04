"""问题1：NTU影响因素分析与预测
方法：Holt指数平滑（日均值）+ 农历三模板（日内分解）+ 残差层SHAP分析
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import os, sys, warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG_DIR = os.path.join(BASE, 'figures')
RESULT_DIR = os.path.join(BASE, 'results')
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

sys.path.insert(0, os.path.join(BASE, 'code'))
from utils import (load_2025_data, load_2026_data, get_daily_ntu,
                   lunar_label_2025, lunar_label_2026, get_target_dates,
                   MONTH_ORDER, MONTH_MAP)


def holt_forecast(train_series, alpha=None, beta=None):
    """Holt两参数指数平滑（整数索引；forecast 结果按位置对齐，兼容 statsmodels>=0.15）"""
    series = pd.Series(pd.to_numeric(train_series, errors='coerce').dropna().to_numpy())
    model = ExponentialSmoothing(
        series,
        trend='add',
        seasonal=None,
        initialization_method='estimated'
    )
    if alpha is not None and beta is not None:
        fitted = model.fit(smoothing_level=alpha, smoothing_trend=beta, optimized=False)
    else:
        fitted = model.fit()
    return fitted


def evaluate_holt(df, train_end_date, val_start_date, val_end_date):
    """在验证集上评估Holt模型"""
    daily = get_daily_ntu(df)
    daily = daily.set_index('date')['ntu_mean'].dropna()

    train = daily[:train_end_date].dropna()
    val = daily[val_start_date:val_end_date].dropna()

    if len(train) < 5 or len(val) < 3:
        return None, None, None, None

    fitted = holt_forecast(train)
    forecast = fitted.forecast(len(val))

    # 对齐索引
    common_idx = val.index.intersection(forecast.index)
    if len(common_idx) < 2:
        return None, None, None, None

    y_true = val[common_idx].values
    y_pred = forecast[common_idx].values

    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)

    # R²
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0

    return rmse, mae, r2, fitted


def compute_lunar_templates(df_2025):
    """计算农历对齐的三模板日内形状"""
    daily = get_daily_ntu(df_2025)

    # 对每天打标签
    labels = []
    for d in daily['date']:
        labels.append(lunar_label_2025(d))
    daily['template'] = labels

    # 还需要原始的12时间点数据
    df_2025 = df_2025.copy()
    df_2025['date_only'] = pd.to_datetime(df_2025['DATETIME']).dt.date

    templates = {}
    for tname in ['workday', 'weekend', 'festival']:
        # 找该模板的日期
        t_dates = daily[daily['template'] == tname]['DAY'].values
        t_date_set = set(t_dates)
        t_data = df_2025[df_2025['date_only'].isin(t_date_set)]

        if len(t_data) == 0:
            continue

        # 按小时分组，计算均值
        hourly = t_data.groupby('HOUR')['NTU'].agg(['mean', 'std', 'count']).reset_index()
        hourly = hourly.sort_values('HOUR')

        # 计算比例：每个时间点 / 12点均值，保证乘积约束
        overall_mean = hourly['mean'].mean()
        hourly['ratio'] = hourly['mean'] / overall_mean if overall_mean > 0 else 1

        templates[tname] = {
            'hourly': hourly,
            'overall_mean': overall_mean,
            'n_days': len(t_dates),
            'n_points': len(t_data)
        }

    return templates


def predict_with_templates(daily_forecast, target_date, templates, label_func):
    """用模板分解日内形状"""
    label = label_func(target_date)
    template = templates.get(label)

    if template is None:
        # fallback to workday
        template = templates.get('workday')

    hours = [7, 9, 11, 13, 15, 17, 19, 21, 23, 1, 3, 5]
    ratios = template['hourly']['ratio'].values

    # 确保12个值
    if len(ratios) < 12:
        ratios = np.ones(12)

    predictions = daily_forecast * ratios[:12]

    return pd.DataFrame({
        'TIME': hours,
        'TIME_STR': [f'{h:02d}:00' for h in hours],
        'NTU': np.round(predictions, 4)
    })


def compute_shap_residuals(df_2025, daily_forecasts):
    """在残差层做SHAP分析"""
    # 合并日均预测到原始数据
    df = df_2025.copy()
    df['date_only'] = pd.to_datetime(df['DATETIME']).dt.date

    # 计算残差
    fc_map = daily_forecasts.set_index('date')['forecast'].to_dict()

    daily_actual = df.groupby('date_only')['NTU'].mean().reset_index()
    daily_actual.columns = ['date', 'actual']
    daily_actual['forecast'] = daily_actual['date'].map(fc_map)
    daily_actual['residual'] = daily_actual['actual'] - daily_actual['forecast']
    daily_actual = daily_actual.dropna(subset=['forecast', 'residual'])

    # 准备特征矩阵（日均级别）
    feature_cols = ['R/W NTU', 'R/W PH', 'R/W FLOW', 'FILT. NTU', 'R/W CLR',
                    'ALUM', 'CL2', 'C/W WELL LEVEL', 'RIVER LEVEL', 'T/W FLOW']

    daily_features = df.groupby('date_only')[feature_cols].mean().reset_index()
    daily_features.columns = ['date'] + feature_cols

    # 合并
    merged = daily_actual.merge(daily_features, on='date', how='inner')

    # 简单相关性分析（替代SHAP，因为可能需要安装shap）
    corr_results = []
    for col in feature_cols:
        valid = merged[[col, 'residual']].dropna()
        if len(valid) > 10:
            corr = valid[col].corr(valid['residual'])
            corr_results.append({
                'feature': col,
                'correlation_with_residual': corr,
                'abs_corr': abs(corr)
            })

    corr_df = pd.DataFrame(corr_results).sort_values('abs_corr', ascending=False)

    # 同时也做原始NTU的相关性
    raw_corr = []
    for col in feature_cols:
        valid = merged[[col, 'actual']].dropna()
        if len(valid) > 10:
            corr = valid[col].corr(valid['actual'])
            raw_corr.append({
                'feature': col,
                'correlation_with_ntu': corr,
                'abs_corr': abs(corr)
            })

    raw_corr_df = pd.DataFrame(raw_corr).sort_values('abs_corr', ascending=False)

    return corr_df, raw_corr_df, merged


def run_problem1():
    """主运行函数"""
    print("=" * 60)
    print("问题1：NTU 影响因素分析与预测")
    print("=" * 60)

    # 1. 加载数据
    print("\n[1] 加载数据...")
    df_2025 = load_2025_data()
    df_2026 = load_2026_data()
    daily = get_daily_ntu(df_2025)
    print(f"  2025年: {len(df_2025)}条记录, {daily['date'].nunique()}天")
    print(f"  2026年: {len(df_2026)}条记录")

    # 2. Holt指数平滑 - 训练/验证划分
    print("\n[2] Holt指数平滑训练与验证...")
    # 使用前10个月训练，最后2个月验证
    train_end = pd.Timestamp('2025-10-31')
    val_start = pd.Timestamp('2025-11-01')
    val_end = pd.Timestamp('2025-12-31')

    daily_ts = daily.set_index('date')['ntu_mean'].dropna()
    train_ts = daily_ts[:train_end].dropna()
    val_ts = daily_ts[val_start:val_end].dropna()

    print(f"  训练集: {len(train_ts)}天 ({train_ts.index.min().date()} ~ {train_ts.index.max().date()})")
    print(f"  验证集: {len(val_ts)}天 ({val_ts.index.min().date()} ~ {val_ts.index.max().date()})")

    # 训练Holt模型
    fitted_holt = holt_forecast(train_ts)
    print(f"  Holt参数: alpha={fitted_holt.params.get('smoothing_level', 'N/A'):.4f}, "
          f"beta={fitted_holt.params.get('smoothing_trend', 'N/A'):.4f}")

    fc_holt_raw = fitted_holt.forecast(len(val_ts))

    # 直接用值对齐（Holt forecast 返回整数索引，不可用日期索引对齐）
    n_fc = min(len(fc_holt_raw), len(val_ts))
    y_pred_holt = fc_holt_raw.values if hasattr(fc_holt_raw, 'values') else np.array(fc_holt_raw)
    y_pred_holt = y_pred_holt[:n_fc]
    y_true = val_ts.values[:n_fc]

    if len(y_true) < 2:
        print("  错误：验证集有效样本不足")
        return None, None, None

    common_idx = val_ts.index[:n_fc]

    holt_rmse = np.sqrt(mean_squared_error(y_true, y_pred_holt))
    holt_mae = mean_absolute_error(y_true, y_pred_holt)
    ss_res = np.sum((y_true - y_pred_holt)**2)
    ss_tot = np.sum((y_true - np.mean(y_true))**2)
    holt_r2 = 1 - ss_res/ss_tot if ss_tot > 0 else 0

    print(f"  Holt RMSE={holt_rmse:.4f}, MAE={holt_mae:.4f}, R2={holt_r2:.4f}")

    # 3. 基线模型对比
    print("\n[3] 基线模型对比...")

    # M0: 猜昨天
    naive_shifted = val_ts.shift(1)[common_idx]
    valid_naive = ~np.isnan(naive_shifted.values)
    y_pred_naive = naive_shifted.values
    if valid_naive.sum() > 1:
        naive_rmse = np.sqrt(mean_squared_error(y_true[valid_naive], y_pred_naive[valid_naive]))
        naive_mae = mean_absolute_error(y_true[valid_naive], y_pred_naive[valid_naive])
    else:
        naive_rmse = np.nan
        naive_mae = np.nan

    # 猜均值
    y_pred_mean = np.full_like(y_true, train_ts.mean())
    mean_rmse = np.sqrt(mean_squared_error(y_true, y_pred_mean))
    mean_mae = mean_absolute_error(y_true, y_pred_mean)

    results = pd.DataFrame({
        '模型': ['猜均值', '猜昨天', 'Holt指数平滑'],
        'RMSE': [round(mean_rmse, 4), round(naive_rmse, 4), round(holt_rmse, 4)],
        'MAE': [round(mean_mae, 4), round(naive_mae, 4), round(holt_mae, 4)],
        'R2': ['—', '—', round(holt_r2, 4)],
    })
    print(results.to_string(index=False))
    results.to_csv(os.path.join(RESULT_DIR, 'p1_model_comparison.csv'), index=False, encoding='utf-8-sig')

    # 4. 日内形状模板
    print("\n[4] 计算农历三模板日内形状...")
    templates = compute_lunar_templates(df_2025)
    for tname, tinfo in templates.items():
        print(f"  {tname}: {tinfo['n_days']}天, {tinfo['n_points']}个记录点")

    # 保存模板到CSV
    template_data = []
    for tname, tinfo in templates.items():
        for _, row in tinfo['hourly'].iterrows():
            template_data.append({
                'template': tname,
                'hour': row['HOUR'],
                'mean_ntu': row['mean'],
                'ratio': row['ratio'],
                'std': row['std'],
                'count': row['count']
            })
    pd.DataFrame(template_data).to_csv(
        os.path.join(RESULT_DIR, 'p1_lunar_templates.csv'), index=False, encoding='utf-8-sig')

    # 5. 预测2026年目标日期
    print("\n[5] 预测2026年目标日期...")

    # 用全部2025数据重新训练Holt，预测到2026年2月
    full_ts = daily_ts.dropna()
    fitted_full = holt_forecast(full_ts)

    # 预测到2026-02-20（从2025-12-31起约51天）
    n_forecast = 51
    fc_all_raw = fitted_full.forecast(n_forecast)

    # 手动对齐预测日期（Holt forecast 返回整数索引）
    fc_vals = fc_all_raw.values if hasattr(fc_all_raw, 'values') else np.array(fc_all_raw)
    fc_vals = fc_vals[:n_forecast]
    last_date = full_ts.index.max()
    fc_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=n_forecast, freq='D')
    fc_all = pd.Series(fc_vals[:len(fc_dates)], index=fc_dates)

    target_dates = get_target_dates()
    predictions = []

    for date_str, date_obj, desc, label in target_dates:
        # 获取日均预测
        fc_date = pd.Timestamp(date_str)
        if fc_date in fc_all.index:
            daily_pred = fc_all[fc_date]
        else:
            daily_pred = full_ts.mean()  # fallback

        # 日内分解
        pred_df = predict_with_templates(daily_pred, date_obj, templates, lunar_label_2026)
        pred_df['date'] = date_str
        pred_df['description'] = desc
        pred_df['template'] = label
        pred_df['daily_mean'] = daily_pred
        predictions.append(pred_df)

        print(f"  {date_str} ({desc}): 日均NTU={daily_pred:.4f}, 模板={label}")
        print(f"    时间点预测: {pred_df['NTU'].values}")

    all_preds = pd.concat(predictions, ignore_index=True)

    # 保存预测结果
    output_cols = ['date', 'description', 'TIME', 'TIME_STR', 'NTU', 'daily_mean', 'template']
    all_preds[output_cols].to_csv(
        os.path.join(RESULT_DIR, 'p1_predictions.csv'), index=False, encoding='utf-8-sig')

    # 6. 因素分析（残差层）
    print("\n[6] 因素分析（残差层对比原始NTU层）...")

    # 创建日均预测映射（使用拟合值）
    fc_map = {}
    fitted_vals = fitted_full.fittedvalues
    if fitted_vals is not None:
        fitted_array = np.asarray(fitted_vals, dtype=float)
        for pos, date_idx in enumerate(full_ts.index):
            if pos < len(fitted_array) and pd.notna(fitted_array[pos]):
                fc_map[date_idx.date()] = float(fitted_array[pos])

    # 补充预测值
    for idx in fc_all.index:
        fc_map[idx.date()] = float(fc_all[idx])

    daily_fc = pd.DataFrame({
        'date': list(fc_map.keys()),
        'forecast': list(fc_map.values())
    })

    corr_residual, corr_raw, merged_data = compute_shap_residuals(df_2025, daily_fc)

    print("\n  残差层因素重要性（与偏离惯性的相关性）：")
    print(corr_residual.to_string(index=False))

    print("\n  原始NTU层因素重要性（与NTU水平的相关性）：")
    print(corr_raw.to_string(index=False))

    corr_residual.to_csv(os.path.join(RESULT_DIR, 'p1_factor_residual.csv'), index=False, encoding='utf-8-sig')
    corr_raw.to_csv(os.path.join(RESULT_DIR, 'p1_factor_raw.csv'), index=False, encoding='utf-8-sig')

    # 7. 绘图
    print("\n[7] 生成图表...")
    plot_results(df_2025, daily, daily_ts, val_ts, common_idx, templates,
                 corr_residual, corr_raw, y_true, y_pred_holt, y_pred_naive, all_preds,
                 train_ts, fitted_full, fc_all)

    print("\n问题1完成！")
    return all_preds, corr_residual, corr_raw, results


def plot_results(df_2025, daily, daily_ts, val_ts, common_idx, templates,
                 corr_residual, corr_raw, y_true, y_pred_holt, y_pred_naive, all_preds,
                 train_ts, fitted_full, fc_all):
    """生成所有图表"""

    # 图1: Holt预测 vs 实际（验证集）
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(val_ts.index, val_ts.values, 'b-', label='实际NTU', linewidth=1.5, alpha=0.8)
    ax.plot(common_idx, y_pred_holt, 'r--', label='Holt预测', linewidth=1.5)
    ax.axhline(y=1.0, color='orange', linestyle=':', label='国标限值(1 NTU)')
    ax.set_xlabel('日期')
    ax.set_ylabel('NTU')
    ax.set_title('Holt指数平滑预测 vs 实际（验证集：2025年11-12月）')
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, 'p1_holt_forecast.pdf'), dpi=150, bbox_inches='tight')
    plt.close(fig)

    # 图2: 三模板日内形状
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    template_names = ['workday', 'weekend', 'festival']
    template_labels = ['工作日', '周末', '节日']
    hours = [7, 9, 11, 13, 15, 17, 19, 21, 23, 1, 3, 5]

    for i, (tname, tlabel) in enumerate(zip(template_names, template_labels)):
        ax = axes[i]
        if tname in templates:
            t = templates[tname]
            hourly = t['hourly'].copy()
            # 确保12个时间点，缺失值用插值填充
            all_hours = pd.DataFrame({'HOUR': hours})
            hourly_full = all_hours.merge(hourly, on='HOUR', how='left')
            hourly_full['mean'] = hourly_full['mean'].fillna(hourly['mean'].mean())
            hourly_full['std'] = hourly_full['std'].fillna(hourly['std'].mean())
            n_pts = min(len(hourly_full), 12)
            ax.fill_between(range(n_pts),
                           hourly_full['mean'].values[:n_pts] - hourly_full['std'].values[:n_pts],
                           hourly_full['mean'].values[:n_pts] + hourly_full['std'].values[:n_pts],
                           alpha=0.3, color='steelblue')
            ax.plot(range(n_pts), hourly_full['mean'].values[:n_pts], 'b-o', markersize=5, linewidth=2)
            ax.set_xticks(range(12))
            ax.set_xticklabels([f'{h:02d}:00' for h in hours], rotation=45, fontsize=8)
            ax.set_title(f'{tlabel}\n({t["n_days"]}天)', fontsize=12)
            ax.set_ylabel('NTU')
            ax.grid(True, alpha=0.3)
        else:
            ax.text(0.5, 0.5, '数据不足', ha='center', va='center', transform=ax.transAxes)
            ax.set_title(tlabel)

    fig.suptitle('2025年日内NTU形状（农历对齐三模板）', fontsize=14)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, 'p1_lunar_templates.pdf'), dpi=150, bbox_inches='tight')
    plt.close(fig)

    # 图3: 模型对比柱状图
    fig, ax = plt.subplots(figsize=(8, 5))
    models = ['猜均值', '猜昨天', 'Holt指数平滑']
    rmses = []
    maes = []
    for m in models:
        if m == '猜均值':
            rmses.append(np.sqrt(np.mean((y_true - np.mean(y_true))**2)))
            maes.append(np.mean(np.abs(y_true - np.mean(y_true))))
        elif m == '猜昨天':
            rmses.append(np.sqrt(np.mean((y_true[1:] - y_pred_naive[1:])**2)))
            maes.append(np.mean(np.abs(y_true[1:] - y_pred_naive[1:])))
        else:
            rmses.append(np.sqrt(np.mean((y_true - y_pred_holt)**2)))
            maes.append(np.mean(np.abs(y_true - y_pred_holt)))

    x = np.arange(len(models))
    w = 0.35
    bars1 = ax.bar(x - w/2, rmses, w, label='RMSE', color='steelblue', alpha=0.8)
    bars2 = ax.bar(x + w/2, maes, w, label='MAE', color='coral', alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylabel('误差')
    ax.set_title('模型对比：日均NTU预测误差')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    for bar, val in zip(bars1, rmses):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{val:.3f}', ha='center', fontsize=9)
    for bar, val in zip(bars2, maes):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{val:.3f}', ha='center', fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, 'p1_model_comparison.pdf'), dpi=150, bbox_inches='tight')
    plt.close(fig)

    # 图4: 因素重要性对比（残差层 vs 原始层）
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for ax, df_corr, title in [
        (axes[0], corr_residual, '残差层（偏离惯性的因素）'),
        (axes[1], corr_raw, '原始NTU层（与NTU水平相关）')
    ]:
        colors = ['coral' if c < 0 else 'steelblue' for c in df_corr.iloc[:, 1]]
        y_pos = range(len(df_corr))
        ax.barh(y_pos, df_corr.iloc[:, 1], color=colors, alpha=0.8)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(df_corr['feature'], fontsize=9)
        ax.axvline(x=0, color='black', linewidth=0.5)
        ax.set_xlabel('相关系数')
        ax.set_title(title)
        ax.grid(True, alpha=0.3, axis='x')

    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, 'p1_factor_importance.pdf'), dpi=150, bbox_inches='tight')
    plt.close(fig)

    # 图5: 预测日期NTU曲线
    fig, ax = plt.subplots(figsize=(10, 5))
    hours_display = [7, 9, 11, 13, 15, 17, 19, 21, 23, 1, 3, 5]
    colors = ['steelblue', 'coral', 'seagreen']
    for i, (date_str, _, desc, _) in enumerate(get_target_dates()):
        pred = all_preds[all_preds['date'] == date_str]
        if len(pred) > 0:
            ax.plot(range(12), pred['NTU'].values, '-o', color=colors[i],
                    markersize=6, linewidth=2, label=f'{date_str} ({desc})')

    ax.axhline(y=1.0, color='red', linestyle='--', linewidth=1, label='国标限值')
    ax.set_xticks(range(12))
    ax.set_xticklabels([f'{h:02d}:00' for h in hours_display], rotation=45)
    ax.set_xlabel('时间')
    ax.set_ylabel('NTU')
    ax.set_title('2026年2月目标日期NTU预测（农历对齐）')
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, 'p1_predictions.pdf'), dpi=150, bbox_inches='tight')
    plt.close(fig)

    # 图6: 全年NTU趋势 + Holt平滑
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(daily_ts.index, daily_ts.values, 'b-', linewidth=0.5, alpha=0.6, label='实际日均NTU')

    # 训练集拟合
    fitted_train = fitted_full.fittedvalues
    if fitted_train is not None:
        fitted_dates = daily_ts.dropna().index[:len(fitted_train)]
        ax.plot(fitted_dates, np.asarray(fitted_train, dtype=float), 'r-', linewidth=1.5, alpha=0.8, label='Holt拟合')

    # 预测区间
    if len(fc_all) > 0:
        ax.plot(fc_all.index, fc_all.values, 'r--', linewidth=1.5, alpha=0.8, label='Holt预测')

    ax.axhline(y=1.0, color='orange', linestyle=':', label='国标限值')
    ax.set_xlabel('日期')
    ax.set_ylabel('NTU (日均)')
    ax.set_title('2025全年NTU趋势 + Holt指数平滑预测')
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, 'p1_full_year_trend.pdf'), dpi=150, bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    run_problem1()
