# 项目 A：死亡预测器（Death Predictor）
# 给定当前帧的游戏状态，预测玩家是否会在未来 10 秒内死亡（二分类）。
# 数据来源：data/*.csv（由 collect_data.js 无头批量收集，DataLogger 导出）
import glob
import os

os.environ.setdefault('MPLCONFIGDIR', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'outputs', '.mplconfig'))
import matplotlib
matplotlib.use('Agg')  # 无头环境：不弹窗，图保存到文件
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


# ---------- Step 1&2：读取所有 CSV 并做基础清洗 ----------
dfs = []
for f in sorted(glob.glob('data/*.csv')):
    if os.path.getsize(f) == 0:
        continue
    g = pd.read_csv(f)
    if g.empty:
        continue
    g['game_id'] = len(dfs)  # 记录来自哪一局，打标签时按局分开，避免跨局"偷看"
    dfs.append(g)
df = pd.concat(dfs, ignore_index=True)
print(f'games={df["game_id"].nunique()} rows={len(df)}')

# DataLogger 把布尔值序列化成 'true'/'false' 字符串，转回 bool
for col in ['isDead', 'bossAlive']:
    if col in df.columns:
        df[col] = df[col].astype(str).str.lower().eq('true')

# ---------- 构造标签：未来 10 秒内是否死亡 ----------
# 死亡行（isDead=True）的 timestamp 就是死亡时刻；它之前 10 秒内的行标为 1，其余为 0
df['will_die'] = 0
for gid, grp in df.groupby('game_id'):
    idx = grp.index
    times = grp['timestamp'].values
    for t_death in grp.loc[grp['isDead'], 'timestamp'].values:
        df.loc[idx[(times >= t_death - 10) & (times < t_death)], 'will_die'] = 1

print('label balance:\n' + df['will_die'].value_counts().sort_index().to_string())

# ---------- 特征与标签 ----------
features = ['hp', 'maxHp', 'nearEnemies', 'midEnemies', 'farEnemies',
            'totalEnemies', 'nearestDist', 'wave', 'weaponCount',
            'combo', 'iTime']
X = df[features].fillna(0)
y = df['will_die'].values

# ---------- 训练/测试划分：按局划分，避免同一局的数据同时出现在两边 ----------
# README 的"按行顺序切"在数据按局拼接时近似等于按局切；
# 这里直接按局切，严格避免泄漏。
game_ids = np.array(sorted(df['game_id'].unique()))
split = int(len(game_ids) * 0.8)
train_games, test_games = game_ids[:split], game_ids[split:]
train_mask = df['game_id'].isin(train_games).values
test_mask = df['game_id'].isin(test_games).values
X_train, X_test = X[train_mask], X[test_mask]
y_train, y_test = y[train_mask], y[test_mask]
print(f'train: {X_train.shape[0]} rows / {len(train_games)} games, '
      f'test: {X_test.shape[0]} rows / {len(test_games)} games')

# ---------- 训练两个模型对比 ----------
models = {
    'RandomForest': RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42),
    'LogisticRegression': make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=42)),
}

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    print(f'\n===== {name} =====')
    print(classification_report(y_test, y_pred, target_names=['存活', '未来10秒内死亡'], zero_division=0))
    cm = confusion_matrix(y_test, y_pred)
    print('confusion matrix (rows=真实, cols=预测):\n', cm)

# ---------- 特征重要性（随机森林） ----------
rf = models['RandomForest']
if hasattr(rf, 'feature_importances_'):
    importances = rf.feature_importances_
    indices = np.argsort(importances)[::-1]
    os.makedirs('outputs', exist_ok=True)
    plt.figure(figsize=(10, 6))
    plt.bar(range(len(features)), importances[indices])
    plt.xticks(range(len(features)), [features[i] for i in indices], rotation=45)
    plt.title('Feature Importance: What Predicts Death?')
    plt.tight_layout()
    plt.savefig('outputs/death_feature_importance.png', dpi=130)
    print('\nfeature importance (top->bottom):')
    for i in indices:
        print(f'  {features[i]:<14} {importances[i]:.4f}')
    print('图已保存: outputs/death_feature_importance.png')
