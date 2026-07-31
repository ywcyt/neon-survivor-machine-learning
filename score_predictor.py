# 项目 B：分数预测器（Score Predictor）
# 只看每局前 60 秒的数据，预测最终分数（回归）。
import glob
import os

os.environ.setdefault('MPLCONFIGDIR', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'outputs', '.mplconfig'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.svm import SVR


def aggregate_early_game(game_df, window_sec=60):
    """把一局前 window_sec 秒压缩成统计特征，输出 (features, final_score)。"""
    early = game_df[game_df['timestamp'] <= window_sec]
    final_score = game_df['score'].max()

    features = {
        'avg_kill_rate': early['kills'].diff().mean(),
        'total_damage_events': (early['hp'].diff() < 0).sum(),
        'min_hp': early['hp'].min(),
        'weapons_by_60s': early['weaponCount'].max(),
        'max_combo_early': early['combo'].max(),
        'avg_near_enemies': early['nearEnemies'].mean(),
        'time_first_boss': early[early['bossAlive']]['timestamp'].min(),
    }
    # 处理 NaN（可能前 60 秒没遇到 Boss / 早期行太少）
    for k in features:
        if pd.isna(features[k]):
            features[k] = 0 if k != 'time_first_boss' else 999
    return features, final_score


# ---------- 读取并聚合每局 ----------
X_all, y_all, meta = [], [], []
for f in sorted(glob.glob('data/*.csv')):
    if os.path.getsize(f) == 0:
        continue
    g = pd.read_csv(f)
    if g.empty:
        continue
    for col in ['isDead', 'bossAlive']:
        if col in g.columns:
            g[col] = g[col].astype(str).str.lower().eq('true')
    feats, final_score = aggregate_early_game(g)
    X_all.append(feats)
    y_all.append(final_score)
    meta.append({'file': os.path.basename(f), 'time': g['timestamp'].max()})

X = pd.DataFrame(X_all)
y = np.array(y_all)
print(f'games={len(y)}  final score range: {y.min()} ~ {y.max()}')

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ---------- 多模型对比 ----------
models = {
    'Linear': LinearRegression(),
    'RandomForest': RandomForestRegressor(n_estimators=100, random_state=42),
    'GradientBoost': GradientBoostingRegressor(n_estimators=100, random_state=42),
    'SVR': SVR(kernel='rbf'),
}

results = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    r2 = model.score(X_test, y_test)
    rmse = root_mean_squared_error(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    results[name] = r2
    print(f'{name:<14} R2 = {r2:.3f}   RMSE = {rmse:.1f}   MAE = {mae:.1f}')

# 对比图
os.makedirs('outputs', exist_ok=True)
names = list(results)
plt.figure(figsize=(8, 5))
plt.bar(names, [results[n] for n in names], color=['#5eead4', '#7ef9ff', '#ff5ecf', '#ffd54d'])
plt.axhline(0, color='#888', lw=0.8)
plt.ylabel('R² (test)')
plt.title('Score Predictor: Model Comparison')
plt.tight_layout()
plt.savefig('outputs/score_model_compare.png', dpi=130)
print('图已保存: outputs/score_model_compare.png')
