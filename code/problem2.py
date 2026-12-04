"""问题2：滤后水浊度动态模型（Koyck 分布式滞后模型）
输入：R/W NTU, R/W PH, ALUM, R/W FLOW → 输出：FILT. NTU + 时滞参数
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.optimize import minimize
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
from utils import load_2025_data, MONTH_ORDER


def prepare_p2_data(df, max_lag=12):
    """准备P2数据：提取有完整R/W PH和ALUM的月份，构建滞后特征"""
    # 筛选有完整关键变量的数据
    required = ['R/W NTU', 'R/W PH', 'ALUM', 'R/W FLOW', 'FILT. NTU']
    sub = df.dropna(subset=required).copy()

    if len(sub) < 100:
        print(f"  警告：完整数据仅{len(sub)}行，可能不足")

    # 按时序排列
    sub = sub.sort_values('DATETIME').reset_index(drop=True)

    # 目标变量
    y = sub['FILT. NTU'].values

    # 特征矩阵
    X_vars = ['R/W NTU', 'R/W PH', 'ALUM', 'R/W FLOW']
    X = sub[X_vars].values

    return sub, X, y, X_vars


def koyck_residuals(params, X, y, n_vars, max_lag):
    """计算Koyck模型的残差"""
    beta0 = params[:n_vars]  # 即时效应
    lambdas = params[n_vars:2*n_vars]  # 衰减参数
    alpha = params[-1]  # 截距

    T = len(y)
    residuals = np.zeros(T)

    for t in range(max_lag, T):
        pred = alpha
        for k in range(n_vars):
            # Koyck: 几何衰减的无限和，截断到max_lag
            for j in range(max_lag + 1):
                pred += beta0[k] * (lambdas[k] ** j) * X[t - j, k]
        residuals[t] = y[t] - pred

    return residuals


def koyck_objective(params, X, y, n_vars, max_lag):
    """Koyck模型目标函数：RMSE"""
    res = koyck_residuals(params, X, y, n_vars, max_lag)
    valid_res = res[max_lag:]  # 排除前max_lag个无法计算的样本
    return np.sqrt(np.mean(valid_res ** 2))


def estimate_koyck(X, y, n_vars, max_lag=12):
    """估计Koyck模型参数"""
    # 初始值
    init_beta0 = np.ones(n_vars) * 0.1
    init_lambdas = np.ones(n_vars) * 0.7
    init_alpha = np.mean(y) * 0.5
    init_params = np.concatenate([init_beta0, init_lambdas, [init_alpha]])

    # 约束：0 < lambda < 1
    bounds = []
    for i in range(n_vars):
        bounds.append((-5, 5))  # beta0
    for i in range(n_vars):
        bounds.append((0.01, 0.99))  # lambda
    bounds.append((-10, 10))  # alpha

    # 优化
    result = minimize(
        koyck_objective,
        init_params,
        args=(X, y, n_vars, max_lag),
        method='L-BFGS-B',
        bounds=bounds,
        options={'maxiter': 5000, 'ftol': 1e-10}
    )

    return result


def compute_time_lag(lambda_val, step_hours=2):
    """计算时滞参数"""
    if lambda_val <= 0 or lambda_val >= 1:
        return {'mean_lag_steps': np.nan, 'mean_lag_hours': np.nan,
                'median_lag_steps': np.nan, 'median_lag_hours': np.nan,
                'half_life_steps': np.nan, 'half_life_hours': np.nan}

    mean_lag_steps = lambda_val / (1 - lambda_val)
    median_lag_steps = -np.log(2) / np.log(lambda_val)
    half_life_steps = -np.log(0.5) / np.log(lambda_val)

    return {
        'mean_lag_steps': mean_lag_steps,
        'mean_lag_hours': mean_lag_steps * step_hours,
        'median_lag_steps': median_lag_steps,
        'median_lag_hours': median_lag_steps * step_hours,
        'half_life_steps': half_life_steps,
        'half_life_hours': half_life_steps * step_hours,
    }


def run_problem2():
    """主运行函数"""
    print("=" * 60)
    print("问题2：滤后水浊度动态模型（Koyck DLM）")
    print("=" * 60)

    # 1. 加载数据
    print("\n[1] 加载数据...")
    df = load_2025_data()

    # 检查数据可用性
    required = ['R/W NTU', 'R/W PH', 'ALUM', 'R/W FLOW', 'FILT. NTU']
    avail = df.dropna(subset=required)
    print(f"  完整记录数: {len(avail)}/{len(df)} ({100*len(avail)/len(df):.1f}%)")

    # 按月统计
    print("  可用月份：")
    for m in MONTH_ORDER:
        md = df[df['MONTH'] == m]
        n_avail = md.dropna(subset=required).shape[0]
        if n_avail > 0:
            print(f"    {m}: {n_avail}/{len(md)}")

    # 2. 准备数据
    print("\n[2] 准备建模数据...")
    sub, X, y, X_vars = prepare_p2_data(df, max_lag=12)
    n_vars = len(X_vars)

    # 训练/验证划分（按时间：80%/20%）
    split_idx = int(len(sub) * 0.8)
    X_train, y_train = X[:split_idx], y[:split_idx]
    X_val, y_val = X[split_idx:], y[split_idx:]
    print(f"  训练集: {len(X_train)}条, 验证集: {len(X_val)}条")

    # 3. 估计Koyck模型
    print("\n[3] 估计Koyck模型参数...")
    max_lag = 12  # 最大24小时滞后
    result = estimate_koyck(X_train, y_train, n_vars, max_lag)

    print(f"  优化状态: {'成功' if result.success else '未收敛'}")
    print(f"  最终RMSE: {result.fun:.4f}")

    beta0 = result.x[:n_vars]
    lambdas = result.x[n_vars:2*n_vars]
    alpha = result.x[-1]

    print(f"  截距 alpha = {alpha:.4f}")
    print(f"\n  参数估计结果：")
    print(f"  {'变量':<15s} {'beta0':>10s} {'lambda':>10s} {'方向':>8s}")
    print(f"  {'-'*45}")
    for i, var in enumerate(X_vars):
        direction = '↑FILT' if beta0[i] > 0 else '↓FILT'
        print(f"  {var:<15s} {beta0[i]:10.4f} {lambdas[i]:10.4f} {direction:>8s}")

    # 4. 计算时滞参数
    print(f"\n[4] 时滞参数（每步=2小时）：")
    print(f"  {'变量':<15s} {'平均滞后(h)':>12s} {'中位滞后(h)':>12s} {'半衰期(h)':>10s}")
    print(f"  {'-'*52}")
    lag_results = []
    for i, var in enumerate(X_vars):
        lag = compute_time_lag(lambdas[i], step_hours=2)
        lag['variable'] = var
        lag['lambda'] = lambdas[i]
        lag['beta0'] = beta0[i]
        lag_results.append(lag)
        print(f"  {var:<15s} {lag['mean_lag_hours']:12.2f} {lag['median_lag_hours']:12.2f} {lag['half_life_hours']:10.2f}")

    lag_df = pd.DataFrame(lag_results)
    lag_df.to_csv(os.path.join(RESULT_DIR, 'p2_time_lag_params.csv'), index=False, encoding='utf-8-sig')

    # 5. 模型验证
    print(f"\n[5] 模型验证...")

    # 在训练集上预测
    res_train = koyck_residuals(result.x, X_train, y_train, n_vars, max_lag)
    y_pred_train = y_train - res_train
    valid_train = slice(max_lag, len(y_train))

    train_rmse = np.sqrt(mean_squared_error(y_train[valid_train], y_pred_train[valid_train]))
    train_mae = mean_absolute_error(y_train[valid_train], y_pred_train[valid_train])
    ss_res_train = np.sum((y_train[valid_train] - y_pred_train[valid_train])**2)
    ss_tot_train = np.sum((y_train[valid_train] - np.mean(y_train[valid_train]))**2)
    train_r2 = 1 - ss_res_train/ss_tot_train if ss_tot_train > 0 else 0

    print(f"  训练集: RMSE={train_rmse:.4f}, MAE={train_mae:.4f}, R2={train_r2:.4f}")

    # 在验证集上预测
    res_val = koyck_residuals(result.x, X_val, y_val, n_vars, max_lag)
    y_pred_val = y_val - res_val
    valid_val = slice(max_lag, len(y_val))

    val_rmse = np.sqrt(mean_squared_error(y_val[valid_val], y_pred_val[valid_val]))
    val_mae = mean_absolute_error(y_val[valid_val], y_pred_val[valid_val])
    ss_res_val = np.sum((y_val[valid_val] - y_pred_val[valid_val])**2)
    ss_tot_val = np.sum((y_val[valid_val] - np.mean(y_val[valid_val]))**2)
    val_r2 = 1 - ss_res_val/ss_tot_val if ss_tot_val > 0 else 0

    print(f"  验证集: RMSE={val_rmse:.4f}, MAE={val_mae:.4f}, R2={val_r2:.4f}")

    # 6. 保存结果
    metrics_df = pd.DataFrame({
        '数据集': ['训练集', '验证集'],
        'RMSE': [round(train_rmse, 4), round(val_rmse, 4)],
        'MAE': [round(train_mae, 4), round(val_mae, 4)],
        'R2': [round(train_r2, 4), round(val_r2, 4)]
    })
    metrics_df.to_csv(os.path.join(RESULT_DIR, 'p2_model_metrics.csv'), index=False, encoding='utf-8-sig')

    # 保存参数
    param_df = pd.DataFrame({
        '变量': X_vars,
        'beta0': beta0,
        'lambda': lambdas,
        'mean_lag_hours': [lag['mean_lag_hours'] for lag in lag_results],
        'median_lag_hours': [lag['median_lag_hours'] for lag in lag_results],
        'half_life_hours': [lag['half_life_hours'] for lag in lag_results],
    })
    param_df.to_csv(os.path.join(RESULT_DIR, 'p2_model_params.csv'), index=False, encoding='utf-8-sig')

    # 7. 绘图
    print(f"\n[7] 生成图表...")
    plot_p2_results(sub, X_vars, beta0, lambdas, lag_results,
                    y_train, y_pred_train, valid_train,
                    y_val, y_pred_val, valid_val,
                    result, n_vars, max_lag, split_idx)

    print("\n问题2完成！")
    return param_df, metrics_df, lag_df


def plot_p2_results(sub, X_vars, beta0, lambdas, lag_results,
                    y_train, y_pred_train, valid_train,
                    y_val, y_pred_val, valid_val,
                    result, n_vars, max_lag, split_idx):
    """生成P2图表"""

    # 图1: 实际vs预测（训练+验证，前200点）
    fig, axes = plt.subplots(2, 1, figsize=(14, 8))

    n_show = min(200, len(y_train))
    ax = axes[0]
    idx_tr = range(max_lag, n_show)
    ax.plot(idx_tr, y_train[max_lag:n_show], 'b-', linewidth=1, alpha=0.7, label='实际FILT. NTU')
    ax.plot(idx_tr, y_pred_train[max_lag:n_show], 'r--', linewidth=1.2, alpha=0.8, label='Koyck预测')
    ax.set_xlabel('时间步（每步2小时）')
    ax.set_ylabel('FILT. NTU')
    ax.set_title('训练集拟合（前200点）')
    ax.legend()
    ax.grid(True, alpha=0.3)

    n_show_val = min(200, len(y_val))
    ax = axes[1]
    idx_val = range(max_lag, n_show_val)
    ax.plot(idx_val, y_val[max_lag:n_show_val], 'b-', linewidth=1, alpha=0.7, label='实际FILT. NTU')
    ax.plot(idx_val, y_pred_val[max_lag:n_show_val], 'r--', linewidth=1.2, alpha=0.8, label='Koyck预测')
    ax.set_xlabel('时间步（每步2小时）')
    ax.set_ylabel('FILT. NTU')
    ax.set_title('验证集预测（前200点）')
    ax.legend()
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, 'p2_fit_forecast.pdf'), dpi=150, bbox_inches='tight')
    plt.close(fig)

    # 图2: 时滞衰减曲线
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    colors = ['steelblue', 'coral', 'seagreen', 'darkorange']
    lags_range = np.arange(0, 25)

    for i, (var, lmbda, color) in enumerate(zip(X_vars, lambdas, colors)):
        ax = axes[i // 2, i % 2]
        weights = lmbda ** lags_range
        ax.fill_between(lags_range, 0, weights, alpha=0.3, color=color)
        ax.plot(lags_range, weights, '-o', color=color, markersize=4, linewidth=2)
        ax.axvline(x=lag_results[i]['median_lag_hours'] / 2, color='red', linestyle='--',
                   label=f"中位滞后={lag_results[i]['median_lag_hours']:.1f}h")
        ax.set_xlabel('滞后（步，每步2小时）')
        ax.set_ylabel('权重 (λ^k)')
        ax.set_title(f'{var} (λ={lmbda:.4f})')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    fig.suptitle('Koyck模型：各变量时滞衰减曲线', fontsize=14)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, 'p2_lag_decay.pdf'), dpi=150, bbox_inches='tight')
    plt.close(fig)

    # 图3: 时滞参数汇总柱状图
    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(X_vars))
    w = 0.25
    mean_vals = [lag['mean_lag_hours'] for lag in lag_results]
    median_vals = [lag['median_lag_hours'] for lag in lag_results]
    half_vals = [lag['half_life_hours'] for lag in lag_results]

    ax.bar(x - w, mean_vals, w, label='平均滞后', color='steelblue', alpha=0.8)
    ax.bar(x, median_vals, w, label='中位滞后', color='coral', alpha=0.8)
    ax.bar(x + w, half_vals, w, label='半衰期', color='seagreen', alpha=0.8)

    ax.set_xticks(x)
    ax.set_xticklabels(X_vars, fontsize=10)
    ax.set_ylabel('小时')
    ax.set_title('各输入变量的时滞参数汇总')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')

    for i, (m, med, h) in enumerate(zip(mean_vals, median_vals, half_vals)):
        ax.text(i - w, m + 0.3, f'{m:.1f}', ha='center', fontsize=8)
        ax.text(i, med + 0.3, f'{med:.1f}', ha='center', fontsize=8)
        ax.text(i + w, h + 0.3, f'{h:.1f}', ha='center', fontsize=8)

    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, 'p2_lag_summary.pdf'), dpi=150, bbox_inches='tight')
    plt.close(fig)

    # 图4: 残差分析
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    res_train_valid = y_train[valid_train] - y_pred_train[valid_train]
    axes[0].hist(res_train_valid, bins=40, color='steelblue', alpha=0.7, edgecolor='black')
    axes[0].axvline(x=0, color='red', linestyle='--')
    axes[0].set_xlabel('残差')
    axes[0].set_ylabel('频数')
    axes[0].set_title(f'训练集残差分布\n(均值={res_train_valid.mean():.4f}, 标准差={res_train_valid.std():.4f})')

    res_val_valid = y_val[valid_val] - y_pred_val[valid_val]
    axes[1].hist(res_val_valid, bins=40, color='coral', alpha=0.7, edgecolor='black')
    axes[1].axvline(x=0, color='red', linestyle='--')
    axes[1].set_xlabel('残差')
    axes[1].set_ylabel('频数')
    axes[1].set_title(f'验证集残差分布\n(均值={res_val_valid.mean():.4f}, 标准差={res_val_valid.std():.4f})')

    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, 'p2_residuals.pdf'), dpi=150, bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    run_problem2()
