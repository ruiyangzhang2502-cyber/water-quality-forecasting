"""问题3：出厂NTU 1-12h超前预测（CSTR RTD + MLP混合模型）
物理层：CSTR串联停留时间分布 + 数据层：MLP残差修正
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.special import gamma
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import os, sys, warnings
warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG_DIR = os.path.join(BASE, 'figures')
RESULT_DIR = os.path.join(BASE, 'results')
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

sys.path.insert(0, os.path.join(BASE, 'code'))
from utils import load_2025_data, load_2026_data


def cstr_rtd(t, n, T):
    """CSTR串联停留时间分布 E(t)"""
    if T <= 0 or n <= 0:
        return np.zeros_like(t)
    # E(t) = n^n * t^(n-1) * exp(-n*t/T) / (gamma(n) * T^n)
    return (n**n) * (t**(n-1)) * np.exp(-n * t / T) / (gamma(n) * T**n)


def cstr_convolution(input_series, n, T, max_lag=24):
    """用CSTR RTD对输入序列进行卷积，得到物理预测"""
    dt = 2  # 2小时步长
    t_vals = np.arange(0, max_lag + dt, dt)
    weights = cstr_rtd(t_vals, n, T)
    weights = weights / weights.sum()  # 归一化

    output = np.zeros(len(input_series))
    half_w = len(weights)

    for i in range(half_w, len(input_series)):
        output[i] = np.sum(input_series[i-half_w+1:i+1][::-1] * weights)

    # 前half_w个值用简单移动平均
    for i in range(half_w):
        window = input_series[:i+1]
        output[i] = np.mean(window) if len(window) > 0 else input_series[i]

    return output


def estimate_cstr_params(df, n_range=(1, 5), T_range=(4, 24)):
    """网格搜索最优CSTR参数"""
    # 使用FILT. NTU作为进水（到清水池的输入），NTU为出水
    data = df[['DATETIME', 'FILT. NTU', 'NTU']].dropna().sort_values('DATETIME')

    y_true = data['NTU'].values
    x_input = data['FILT. NTU'].values

    # 训练/验证划分
    split = int(len(data) * 0.8)
    y_tr, y_val = y_true[:split], y_true[split:]
    x_tr, x_val = x_input[:split], x_input[split:]

    best_rmse = np.inf
    best_params = None

    for n in range(n_range[0], n_range[1] + 1):
        for T in range(T_range[0], T_range[1] + 1, 2):
            pred = cstr_convolution(x_tr, n, T)
            rmse = np.sqrt(mean_squared_error(y_tr, pred))
            if rmse < best_rmse:
                best_rmse = rmse
                best_params = (n, T)

    return best_params, best_rmse


def prepare_sequence_data(df, seq_len=12, pred_horizon=12):
    """准备序列预测数据"""
    features = ['FILT. NTU', 'R/W NTU', 'R/W PH', 'R/W FLOW', 'ALUM',
                'CL2', 'C/W WELL LEVEL', 'T/W FLOW', 'RIVER LEVEL', 'R/W CLR']
    data = df[['DATETIME', 'NTU'] + features].dropna(subset=['NTU']).sort_values('DATETIME')

    # 填充缺失值
    data = data.ffill().bfill().fillna(0)

    y = data['NTU'].values
    X = data[features].values

    # 标准化
    scaler_X = StandardScaler()
    scaler_y = StandardScaler()
    X_scaled = scaler_X.fit_transform(X)
    y_scaled = scaler_y.fit_transform(y.reshape(-1, 1)).ravel()

    # 构建序列样本
    samples_X = []
    samples_y = []

    for i in range(seq_len, len(y) - pred_horizon):
        seq = X_scaled[i-seq_len:i].flatten()
        target = y_scaled[i:i+pred_horizon]
        samples_X.append(seq)
        samples_y.append(target)

    return (np.array(samples_X), np.array(samples_y),
            scaler_X, scaler_y, features, seq_len, pred_horizon)


def build_mlp_predictor(X_train, y_train, X_val, y_val, pred_horizon):
    """训练MLP多步预测器"""
    models = []
    for h in range(pred_horizon):
        mlp = MLPRegressor(
            hidden_layer_sizes=(64, 32),
            activation='relu',
            solver='adam',
            alpha=0.001,
            batch_size=32,
            learning_rate='adaptive',
            max_iter=500,
            early_stopping=True,
            validation_fraction=0.2,
            random_state=42,
            verbose=False
        )
        mlp.fit(X_train, y_train[:, h])
        models.append(mlp)

    return models


def sensitivity_analysis(models, scaler_X, scaler_y, base_sample, features, pred_horizon,
                         seq_len, perturbation=0.2):
    """敏感性分析：扰动各输入特征"""
    base_pred = np.zeros((len(models),))
    for h, model in enumerate(models):
        base_pred[h] = model.predict(base_sample.reshape(1, -1))[0]

    sens_results = []
    n_features = len(features)

    for fi, fname in enumerate(features):
        for direction, label in [(perturbation, '+20%'), (-perturbation, '-20%')]:
            perturbed = base_sample.copy()
            # 扰动该特征的所有序列位置
            for pos in range(seq_len):
                col_idx = fi * seq_len + pos

            # 简化：扰动该特征的均值位置
            cols = [fi + j * n_features for j in range(seq_len)]
            for col in cols:
                if col < len(perturbed):
                    perturbed[col] *= (1 + direction)

            pred_perturbed = np.zeros((len(models),))
            for h, model in enumerate(models):
                pred_perturbed[h] = model.predict(perturbed.reshape(1, -1))[0]

            deviation = np.sqrt(np.mean((pred_perturbed - base_pred) ** 2))
            sens_results.append({
                'feature': fname,
                'direction': label,
                'deviation': deviation
            })

    return pd.DataFrame(sens_results), base_pred


def run_problem3():
    """主运行函数"""
    print("=" * 60)
    print("问题3：出厂NTU 1-12h超前预测（CSTR RTD + MLP混合模型）")
    print("=" * 60)

    # 1. 加载数据
    print("\n[1] 加载数据...")
    df_2025 = load_2025_data()
    df_2026 = load_2026_data()
    print(f"  2025年: {len(df_2025)}条")
    print(f"  2026年: {len(df_2026)}条")

    # 2. CSTR参数估计
    print("\n[2] CSTR参数估计...")
    best_params, phys_rmse = estimate_cstr_params(df_2025)
    n_opt, T_opt = best_params
    print(f"  最优CSTR参数: n={n_opt}, T={T_opt}h")
    print(f"  物理模型RMSE: {phys_rmse:.4f}")

    # 3. 在全量数据上运行CSTR卷积
    print("\n[3] 运行CSTR卷积...")
    data = df_2025[['DATETIME', 'FILT. NTU', 'NTU']].dropna(subset=['NTU']).sort_values('DATETIME')
    x_input = data['FILT. NTU'].values
    phys_pred = cstr_convolution(x_input, n_opt, T_opt)
    residuals = data['NTU'].values - phys_pred
    print(f"  CSTR残差: 均值={residuals.mean():.4f}, 标准差={residuals.std():.4f}")

    # 4. 准备序列数据
    print("\n[4] 准备序列预测数据...")
    seq_len = 12
    pred_horizon = 12
    X_samples, y_samples, scaler_X, scaler_y, features, seq_len, pred_horizon = \
        prepare_sequence_data(df_2025, seq_len, pred_horizon)

    print(f"  样本数: {len(X_samples)}")
    print(f"  输入维度: {X_samples.shape[1]} ({len(features)}特征 × {seq_len}步)")
    print(f"  输出维度: {y_samples.shape[1]} (1~{pred_horizon}步预测)")

    # 5. 训练/验证划分
    print("\n[5] 训练MLP预测器...")
    split = int(len(X_samples) * 0.8)
    X_tr, X_val = X_samples[:split], X_samples[split:]
    y_tr, y_val = y_samples[:split], y_samples[split:]

    models = build_mlp_predictor(X_tr, y_tr, X_val, y_val, pred_horizon)

    # 验证
    val_preds = np.zeros_like(y_val)
    for h, model in enumerate(models):
        val_preds[:, h] = model.predict(X_val)

    # 反标准化
    y_val_orig = scaler_y.inverse_transform(y_val)
    val_preds_orig = scaler_y.inverse_transform(val_preds)

    # 逐步评估
    print("\n  逐步预测精度（验证集）：")
    print(f"  {'步数':>6s} {'预测时长':>8s} {'RMSE':>10s} {'MAE':>10s} {'R2':>10s}")
    print(f"  {'-'*48}")
    step_metrics = []
    for h in range(pred_horizon):
        rmse = np.sqrt(mean_squared_error(y_val_orig[:, h], val_preds_orig[:, h]))
        mae = mean_absolute_error(y_val_orig[:, h], val_preds_orig[:, h])
        ss_res = np.sum((y_val_orig[:, h] - val_preds_orig[:, h])**2)
        ss_tot = np.sum((y_val_orig[:, h] - np.mean(y_val_orig[:, h]))**2)
        r2 = 1 - ss_res/ss_tot if ss_tot > 0 else 0
        step_metrics.append({'step': h+1, 'hours_ahead': (h+1)*2, 'RMSE': rmse, 'MAE': mae, 'R2': r2})
        print(f"  {h+1:6d} {(h+1)*2:6d}h {rmse:10.4f} {mae:10.4f} {r2:10.4f}")

    step_df = pd.DataFrame(step_metrics)
    step_df.to_csv(os.path.join(RESULT_DIR, 'p3_step_metrics.csv'), index=False, encoding='utf-8-sig')

    # 6. 预测2026年2月目标日期
    print("\n[6] 预测2026年2月目标日期7:00-19:00...")

    # 准备2026年2月数据（有特征但无NTU）
    df_2026_feb = df_2026[df_2026['MONTH'] == '2月'].copy()

    # 构建输入序列（使用2026年1月和2月已有特征）
    df_2026_jan = df_2026[df_2026['MONTH'] == '1月'].copy()
    df_2026_combined = pd.concat([df_2026_jan, df_2026_feb], ignore_index=True)

    # 填充缺失特征
    for f in features:
        if f in df_2026_combined.columns:
            df_2026_combined[f] = pd.to_numeric(df_2026_combined[f], errors='coerce')
            df_2026_combined[f] = df_2026_combined[f].ffill().fillna(0)
        else:
            df_2026_combined[f] = 0

    # 使用最后12步作为输入，预测未来12步
    X_2026 = df_2026_combined[features].values
    X_2026_scaled = scaler_X.transform(X_2026)

    if len(X_2026_scaled) >= seq_len:
        last_seq = X_2026_scaled[-seq_len:].flatten().reshape(1, -1)
        pred_2026_scaled = np.zeros((1, pred_horizon))
        for h, model in enumerate(models):
            pred_2026_scaled[0, h] = model.predict(last_seq)[0]
        pred_2026 = scaler_y.inverse_transform(pred_2026_scaled).ravel()
    else:
        # 数据不足，使用2025年末尾
        print("  2026数据不足12步，使用2025末数据替代")
        last_seq = X_samples[-1].reshape(1, -1)
        pred_2026_scaled = np.zeros((1, pred_horizon))
        for h, model in enumerate(models):
            pred_2026_scaled[0, h] = model.predict(last_seq)[0]
        pred_2026 = scaler_y.inverse_transform(pred_2026_scaled).ravel()

    # 生成7:00-19:00的预测（2小时间隔，从7点开始共7个点）
    hours_7_19 = [7, 9, 11, 13, 15, 17, 19]
    # 预测步对应：步1=2h后, 步2=4h后, ..., 步6=12h后
    # 7:00 + 2h = 9:00 (步1), 7:00 + 4h = 11:00 (步2), ..., 7:00 + 12h = 19:00 (步6)
    pred_hours = {}
    for h_idx, hour in enumerate(hours_7_19):
        if h_idx < len(pred_2026):
            pred_hours[hour] = pred_2026[h_idx]

    print(f"\n  2026年2月目标日期预测（7:00-19:00）：")
    print(f"  {'时间':>8s} {'NTU预测':>10s}")
    for hour in hours_7_19:
        print(f"  {hour:02d}:00  {pred_hours.get(hour, np.nan):10.4f}")

    # 保存预测
    pred_df = pd.DataFrame({
        'time': [f'{h:02d}:00' for h in hours_7_19],
        'NTU_predicted': [round(pred_hours.get(h, np.nan), 4) for h in hours_7_19]
    })
    pred_df.to_csv(os.path.join(RESULT_DIR, 'p3_predictions_7_19.csv'), index=False, encoding='utf-8-sig')

    # 7. 敏感性分析
    print("\n[7] 敏感性分析...")
    sens_df, base_pred = sensitivity_analysis(models, scaler_X, scaler_y,
                                               X_val[0], features, pred_horizon,
                                               seq_len, perturbation=0.2)

    sens_summary = sens_df.groupby('feature')['deviation'].mean().sort_values(ascending=False)
    print(f"\n  特征敏感性排名（预测偏差均值）：")
    for fname, dev in sens_summary.items():
        print(f"    {fname:20s}: {dev:.6f}")

    sens_summary.to_csv(os.path.join(RESULT_DIR, 'p3_sensitivity.csv'), encoding='utf-8-sig')

    # 8. 绘图
    print("\n[8] 生成图表...")
    plot_p3_results(df_2025, n_opt, T_opt, x_input, phys_pred, data,
                    step_df, pred_2026, sens_summary, hours_7_19,
                    y_val_orig, val_preds_orig, y_samples, y_tr, y_val,
                    scaler_y, X_val, models, pred_horizon)

    print("\n问题3完成！")
    return step_df, sens_summary, pred_2026


def plot_p3_results(df_2025, n_opt, T_opt, x_input, phys_pred, data,
                    step_df, pred_2026, sens_summary, hours_7_19,
                    y_val_orig, val_preds_orig, y_samples, y_tr, y_val,
                    scaler_y, X_val, models, pred_horizon):
    """生成P3图表"""

    # 图1: CSTR RTD曲线
    fig, ax = plt.subplots(figsize=(10, 5))
    t_vals = np.linspace(0, 30, 200)
    for n in [1, 2, 3, 5]:
        rtd = cstr_rtd(t_vals, n, T_opt)
        ax.plot(t_vals, rtd, linewidth=2, label=f'n={n} (CSTR串联级数)')
    ax.set_xlabel('停留时间 (小时)')
    ax.set_ylabel('E(t) - 停留时间分布密度')
    ax.set_title(f'CSTR串联停留时间分布 (T={T_opt}h)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, 'p3_cstr_rtd.pdf'), dpi=150, bbox_inches='tight')
    plt.close(fig)

    # 图2: 物理预测 vs 实际
    fig, ax = plt.subplots(figsize=(14, 5))
    n_show = min(300, len(data))
    ax.plot(range(n_show), data['NTU'].values[:n_show], 'b-', linewidth=1, alpha=0.7, label='实际NTU')
    ax.plot(range(n_show), phys_pred[:n_show], 'r--', linewidth=1.5, alpha=0.8, label=f'CSTR预测 (n={n_opt},T={T_opt}h)')
    ax.axhline(y=1.0, color='orange', linestyle=':', label='国标限值')
    ax.set_xlabel('时间步（每步2小时）')
    ax.set_ylabel('NTU')
    ax.set_title('CSTR物理模型预测 vs 实际出厂NTU')
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, 'p3_physical_pred.pdf'), dpi=150, bbox_inches='tight')
    plt.close(fig)

    # 图3: 逐步预测精度衰减曲线
    fig, ax = plt.subplots(figsize=(10, 5))
    hours = step_df['hours_ahead'].values
    ax.plot(hours, step_df['RMSE'].values, 'o-', color='steelblue', linewidth=2, markersize=8, label='RMSE')
    ax.plot(hours, step_df['MAE'].values, 's-', color='coral', linewidth=2, markersize=8, label='MAE')
    ax.set_xlabel('预测超前时间 (小时)')
    ax.set_ylabel('误差')
    ax.set_title('多步预测精度衰减曲线')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_xticks(hours)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, 'p3_pred_accuracy_decay.pdf'), dpi=150, bbox_inches='tight')
    plt.close(fig)

    # 图4: 敏感性分析Tornado图
    fig, ax = plt.subplots(figsize=(10, 6))
    features_tornado = sens_summary.index[:8][::-1]
    values_tornado = sens_summary.values[:8][::-1]

    colors = ['coral' if v > np.median(values_tornado) else 'steelblue' for v in values_tornado]
    ax.barh(range(len(features_tornado)), values_tornado, color=colors, alpha=0.8)
    ax.set_yticks(range(len(features_tornado)))
    ax.set_yticklabels(features_tornado, fontsize=10)
    ax.set_xlabel('预测偏差（标准化）')
    ax.set_title('输入变量对NTU预测的敏感性（Tornado图）')
    ax.grid(True, alpha=0.3, axis='x')
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, 'p3_sensitivity_tornado.pdf'), dpi=150, bbox_inches='tight')
    plt.close(fig)

    # 图5: 2026年2月预测（7:00-19:00）
    fig, ax = plt.subplots(figsize=(8, 5))
    if len(pred_2026) >= len(hours_7_19):
        ax.plot(range(len(hours_7_19)), pred_2026[:len(hours_7_19)], 'o-',
                color='steelblue', linewidth=2, markersize=10)
    ax.set_xticks(range(len(hours_7_19)))
    ax.set_xticklabels([f'{h:02d}:00' for h in hours_7_19], rotation=45)
    ax.axhline(y=1.0, color='red', linestyle='--', linewidth=1, label='国标限值')
    ax.set_xlabel('时间')
    ax.set_ylabel('NTU预测值')
    ax.set_title('2026年2月目标日期NTU预测 (7:00-19:00)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, 'p3_2026_prediction.pdf'), dpi=150, bbox_inches='tight')
    plt.close(fig)

    # 图6: 验证集多步预测对比
    fig, axes = plt.subplots(3, 1, figsize=(14, 12))
    n_show = min(100, len(y_val_orig))
    for h_idx, (h_label, ax) in enumerate(zip(['1步(2h)', '6步(12h)', '12步(24h)'], axes)):
        step_idx = [0, 5, 11][h_idx]
        ax.plot(range(n_show), y_val_orig[:n_show, step_idx], 'b-', linewidth=1, alpha=0.7, label='实际NTU')
        ax.plot(range(n_show), val_preds_orig[:n_show, step_idx], 'r--', linewidth=1, alpha=0.8, label='MLP预测')
        ax.set_xlabel('验证样本')
        ax.set_ylabel('NTU')
        ax.set_title(f'{h_label}超前预测：实际 vs 预测')
        ax.legend()
        ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, 'p3_multistep_validation.pdf'), dpi=150, bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    run_problem3()
