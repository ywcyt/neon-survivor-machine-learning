# 🤖 霓虹幸存者 · 机器学习实战指南

> 以《霓虹幸存者》(Neon Survivor) 为实验平台，从零开始系统学习机器学习。  
> 每个阶段都包含**可落地的项目**，代码可直接嵌入游戏或与游戏交互。

---

## 目录

- [0. 为什么用这个游戏学 ML](#0-为什么用这个游戏学-ml)
- [1. 前置准备：把游戏改造成实验平台 ✅](#1-前置准备把游戏改造成实验平台-)
- [2. 第一阶段：监督学习](#2-第一阶段监督学习)
- [3. 第二阶段：强化学习入门](#3-第二阶段强化学习入门)
- [4. 第三阶段：深度学习](#4-第三阶段深度学习)
- [5. 第四阶段：进阶课题](#5-第四阶段进阶课题)
- [6. 推荐技术栈 & 学习资源](#6-推荐技术栈--学习资源)
- [7. 建议时间表](#7-建议时间表)
- [附录 A：关键游戏架构速览](#附录-a关键游戏架构速览)
- [附录 B：术语表](#附录-b术语表)

---

## 0. 为什么用这个游戏学 ML

《霓虹幸存者》天然具备 ML 实验所需的全部要素：

| ML 要素 | 游戏中的对应 |
|---------|-------------|
| **状态空间 (State)** | 玩家坐标/血量/武器、敌人坐标/类型/血量、子弹位置、波次、经验值 |
| **动作空间 (Action)** | 8 方向移动 + 相位冲刺 + 升级三选一 |
| **奖励信号 (Reward)** | 击杀数、拾取经验、存活时间、分数、连击倍率 |
| **决策点** | 每级升级（三选一）、走位路线、冲刺时机 |
| **回合制结构** | 每局 10-30 分钟，可批量运行、对结果做统计分析 |
| **无头运行** | 已有 `?autotest=1` 冒烟测试钩子，可直接复用为批量实验入口 |
| **多人模式** | 双人联机架构可扩展为 AI vs AI 自我对弈 |

**最大的优势**：你在自己的代码上学习，遇到任何问题都能溯源到源码，不需要在陌生的 OpenAI Gym 环境里摸黑调试。

---

## 1. 前置准备：把游戏改造成实验平台

在开始任何 ML 项目之前，需要给游戏增加三个能力。这些改造本身也是很好的软件工程练习。

> ✅ **已实现（2026-07-31）**：本节三个能力已全部落地到 `neon-survivor/` 的代码中，
> 下方代码片段就是当前仓库的实际实现。后续所有项目（A-G）都直接依赖它们，无需重复改造。

### 1.1 状态导出：`getState()` 方法

在 `js/game.js` 中新增一个方法，把当前游戏状态序列化为纯数据结构：

```javascript
// js/game.js — Game 对象中新增 getState()
getState() {
  const p = player;
  if (!p) return null;

  // 统计玩家周围不同半径内的敌人数量
  let nearEnemies = 0;    // r < 150
  let midEnemies = 0;     // r < 400
  let farEnemies = 0;     // r < 800
  let totalEnemies = 0;
  let nearestDist = Infinity;
  let nearestType = 'none';
  let nearestEnemyX = null;   // 最近敌人的世界坐标（RL 相对特征要用）
  let nearestEnemyY = null;

  for (const e of enemies) {
    if (e.dead) continue;
    totalEnemies++;
    const d = U.dist(p.x, p.y, e.x, e.y);
    if (d < nearestDist) {
      nearestDist = d; nearestType = e.type;
      nearestEnemyX = e.x; nearestEnemyY = e.y;
    }
    if (d < 150) nearEnemies++;
    if (d < 400) midEnemies++;
    if (d < 800) farEnemies++;
  }

  return {
    // 玩家状态
    hp:      p.hp,
    maxHp:   p.maxHp,
    x:       p.x,
    y:       p.y,
    level:   p.level,
    xp:      p.xp,
    xpNext:  p.xpNext,
    alive:   p.alive,
    iTime:   p.iTime,           // 无敌帧剩余时间
    dashCd:  p.dashCd,          // 冲刺冷却
    dmgMul:  p.dmgMul,
    speed:   p.speed,           // 玩家属性叫 speed，没有 spd（entities.js createPlayer）
    critC:   p.critC,
    critM:   p.critM,

    // 武器/被动信息
    weaponCount: p.weapons.length,
    weaponLevels: p.weapons.map(w => ({ key: w.key, lv: w.lv })),
    passives: { ...p.passives },

    // 环境信息
    wave:      this.wave,
    time:      this.time,
    bossAlive: !!(this.boss && !this.boss.dead),
    bossHp:    (this.boss && !this.boss.dead) ? this.boss.hp : 0,

    // 敌人密度
    totalEnemies,
    nearEnemies,      // 150px 内敌人
    midEnemies,       // 400px 内敌人
    farEnemies,       // 800px 内敌人
    nearestDist: nearestDist === Infinity ? -1 : nearestDist,  // 无敌人时为 -1
    nearestType,      // 最近敌人类型
    nearestEnemyX,    // 最近敌人世界坐标 X
    nearestEnemyY,    // 最近敌人世界坐标 Y

    // 全局指标
    score:    this.score,
    kills:    this.kills,
    combo:    this.combo,
    maxCombo: this.maxCombo,
  };
},
```

> 实现时做的几处调整：字段名用 `speed`（玩家实际属性名，没有 `spd`）；新增 `dashCd`、`passives`；
> `totalEnemies` 在循环里顺手统计；`nearestDist` 无敌人时输出 `-1`，避免 `Infinity` 进入 CSV/JSON。

> **学到什么**：特征工程的第一步 — 原始数据（像素/坐标）→ 有意义的结构化特征（距离/密度/比率）。

### 1.2 外部控制接口

游戏已经支持覆盖 `Input.getMove`（冒烟测试中就在用）。把它标准化：

```javascript
// js/input.js — Input 对象中新增/修改
// 1) 新增状态与方法
_extCtrl: null,   // 外部控制器，null = 未启用

setExternalController(fn) { this._extCtrl = fn; },
clearExternalController()  { this._extCtrl = null; },

// 2) getMove() 改为外部控制器优先
getMove() {
  // AI / 训练用：fn 每帧被调用，应返回 { x: -1~1, y: -1~1, dash: bool }
  if (this._extCtrl) {
    const ctrl = this._extCtrl();
    if (ctrl) {
      // 注意：游戏读取冲刺走的是 Input.consumeDash()（读取 dashQueued 标志），
      // 不是 getMove 的返回值——必须把 ctrl.dash 写进 dashQueued，否则冲刺永远不触发。
      if (ctrl.dash) this.dashQueued = true;
      return { x: ctrl.x || 0, y: ctrl.y || 0 };
    }
  }
  // ...原有键盘 + 摇杆逻辑...
}

// 3) usingMouse 改为：外部控制器激活时不生效，鼠标方向不会覆盖 AI 的移动
get usingMouse() {
  return !this._extCtrl && performance.now() - this.lastMouseMove < 3000;
}
```

> ⚠️ 注意：`index.html?autotest=1` 的冒烟测试会**直接覆盖** `Input.getMove`（main.js:133）。
> 如果你同时用 autotest 跑实验，外部控制器要在 autotest 设置完成之后再设置（或在训练代码里直接覆盖）。

### 1.3 数据记录器 (Data Logger)

在游戏中每秒（或每 N 帧）自动记录一行数据，游戏结束时导出：

```javascript
// js/logger.js — 新建文件
const DataLogger = {
  records: [],   // 每秒一行的状态记录（→ CSV）
  events: [],    // 离散事件：升级决策等（→ JSON，项目 E 用）
  _timer: 0,
  _interval: 1.0,  // 每秒记录一次
  _pendingLvlUp: null,  // 本次升级的决策前状态 + 候选卡（选完补 chosen 后入 events）

  init() {
    this.records = [];
    this.events = [];
    this._timer = 0;
    this._pendingLvlUp = null;
  },

  tick(dt) {
    this._timer += dt;
    if (this._timer < this._interval) return;
    this._timer -= this._interval;

    const state = Game.getState();
    if (!state) return;
    this.records.push({
      ...state,
      timestamp: Game.time,
      isDead: false,   // 常规行都是存活行；死亡行由 recordDeath() 补记
    });
  },

  // 玩家死亡瞬间补记一行（关键！否则 isDead 永远是 false，死亡预测器学不到正样本）
  recordDeath() {
    const state = Game.getState();
    if (!state) return;
    this.records.push({ ...state, timestamp: Game.time, isDead: true });
  },

  // 升级展示时：记录决策前状态 + 三张候选卡（chosen 稍后由 commitLevelUp 补齐）
  prepareLevelUp(state, options) {
    this._pendingLvlUp = {
      state,
      options: options.map(o => ({ kind: o.kind, key: o.key })),
    };
  },

  // 玩家选完卡：把实际选择索引（0/1/2）补进事件
  commitLevelUp(chosenIdx) {
    if (!this._pendingLvlUp) return;
    this.events.push({
      type: 'levelup',
      time: Game.time,
      ...this._pendingLvlUp,
      chosen: chosenIdx,
    });
    this._pendingLvlUp = null;
  },

  // 一次性记录接口（外部调用用；游戏流程内部用 prepareLevelUp + commitLevelUp）
  logLevelUp(state, options, chosenIdx) {
    this.events.push({
      type: 'levelup',
      time: Game.time,
      state,
      options: options.map(o => ({ kind: o.kind, key: o.key })),
      chosen: chosenIdx, // 玩家选了第几张（0/1/2）
    });
  },

  exportCSV() {
    if (this.records.length === 0) return '';
    const keys = Object.keys(this.records[0]);
    const header = keys.join(',');
    // 字段里可能含逗号/引号/换行（weaponLevels、passives 是 JSON 字符串），
    // 必须按 CSV 规范加引号转义，否则 pandas 会解析出错列。
    const esc = (v) => {
      if (v === undefined || v === null) return '';
      const s = (typeof v === 'object') ? JSON.stringify(v) : String(v);
      return /[",\n\r]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s;
    };
    const rows = this.records.map(r =>
      keys.map(k => esc(r[k])).join(',')
    );
    return [header, ...rows].join('\n');
  },

  exportEventsJSON() {
    return JSON.stringify(this.events);
  },

  download(filename, content, mime) {
    const blob = new Blob([content], { type: mime });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    a.click();
    // 立即 revoke 在某些浏览器会打断下载，延迟再释放
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  },

  downloadCSV(filename) {
    if (this.records.length === 0) return;
    this.download(filename || `neon-survivor-${Date.now()}.csv`, this.exportCSV(), 'text/csv');
  },

  downloadEvents(filename) {
    this.download(filename || `neon-survivor-${Date.now()}.events.json`, this.exportEventsJSON(), 'application/json');
  },
};
```

然后在 `js/game.js` 中接入（都在单人模式流程内）：

```javascript
// 1) Game.start() 开头：开始新一局时清空上局数据
DataLogger.init();

// 2) Game.update() 的 playing 分支内、this.time += dt 之后：每秒记一行
DataLogger.tick(dt);

// 3) Game.gameOver() 开头：补记死亡行 + 导出本局 CSV / events JSON
DataLogger.recordDeath();
DataLogger.downloadCSV(`neon-survivor-wave${Game.wave}-score${Game.score}.csv`);
DataLogger.downloadEvents(`neon-survivor-wave${Game.wave}-score${Game.score}.events.json`);

// 4) 升级流程（项目 E 的数据来源）：
//    Game.openLevelUp() 展示卡片时——记录决策前状态 + 三张卡
const opts = rollUpgrades();
DataLogger.prepareLevelUp(this.getState(), opts);
UI.showUpgrades(opts);

//    Game.chooseUpgrade() 选完卡时——补上实际选择索引（0/1/2）
const chosenIdx = UI._curOpts ? UI._curOpts.indexOf(opt) : -1;
DataLogger.commitLevelUp(chosenIdx);
```

在 `index.html` 中引入：
```html
<script src="js/logger.js"></script>
```

> 注：多人 host/guest 模式暂不采集数据（DataLogger 挂钩都在单人流程内），后续做多人 RL 时再扩展。
> 升级事件用「展示时准备、选择后提交」两段式，是因为连升多级时 `chooseUpgrade` 会绕过 `openLevelUp`，
> 一次性记录会漏掉后续卡片。

> **第一个里程碑**：玩 20-30 局，你就有了几千行带标签的训练数据。这是所有后续 ML 项目的基础。

---

## 2. 第一阶段：监督学习 (Supervised Learning)

> **目标**：学会用 scikit-learn 做分类和回归，理解特征工程、训练/评估、过拟合等核心概念。  
> **工具**：Python 3.10+、scikit-learn、pandas、matplotlib、Jupyter Notebook
>
> ✅ **已完成（2026-07-31）**：数据收集与项目 A/B 均已实现并跑通，代码见 `collect_data.js`、`death_predictor.py`、`score_predictor.py`，
> 数据在 `data/`（30 局 / 2574 行），结果图在 `outputs/`。下方保留原始教学代码，仓库内为可直接运行的精炼版。

### 2.1 环境搭建

```bash
# 安装依赖（本仓库已提供 requirements.txt）
pip install -r requirements.txt

# 可选：建独立虚拟环境
# python -m venv ml-env && ml-env\Scripts\activate && pip install -r requirements.txt
```

> 💡 本机注意：如果 `python` 被 ESP-IDF 等工具链的 venv 抢占（表现为装完包仍 import 不到），
> 直接调用系统 Python 的完整路径，例如
> `C:\Users\Lenovo\AppData\Local\Programs\Python\Python312\python.exe death_predictor.py`。

### 2.2 项目 A：死亡预测器 (Death Predictor)

**问题定义**：给定当前帧的游戏状态，预测玩家是否会在未来 10 秒内死亡。

| | |
|---|---|
| **任务类型** | 二分类 (Binary Classification) |
| **输入特征** | hp, 最近敌人距离, nearEnemies (150px内), midEnemies (400px内), totalEnemies, 当前波次, bossAlive, 武器数量, 武器平均等级, iTime, combo |
| **输出标签** | `1` = 未来10秒内死亡，`0` = 存活 |
| **评估指标** | Accuracy, Precision, Recall, F1-Score |

#### 步骤

**Step 1 — 收集数据**

玩 30+ 局游戏，每局结束时自动下载 CSV。把 CSV 收集到一个文件夹。

也可以跳过手动游玩，直接用无头收集器批量跑局（复用游戏的 getState + DataLogger，不需要打开浏览器）：
```bash
node collect_data.js 30 20260731    # 参数：局数 随机种子
```
数据输出到 `data/`，每局一个 CSV + 一个 events JSON。

**Step 2 — 数据预处理 (Python)**

```python
# death_predictor.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt

# 读取所有 CSV（每局一个文件；DataLogger 已在 gameOver 时补记了 isDead=True 的死亡行）
import glob
dfs = []
for i, f in enumerate(glob.glob('data/*.csv')):
    g = pd.read_csv(f)
    g['game_id'] = i          # 记录来自哪一局，打标签时按局分开，避免上一局结尾"偷看"下一局
    dfs.append(g)
df = pd.concat(dfs, ignore_index=True)

# 构造标签：未来 10 秒内是否死亡
# 死亡行（isDead=True）的 timestamp 就是死亡时刻；它之前 10 秒内的行标为 1，其余为 0
df['will_die'] = 0
for gid, grp in df.groupby('game_id'):
    idx = grp.index
    times = grp['timestamp'].values
    for t_death in grp.loc[grp['isDead'] == True, 'timestamp'].values:
        df.loc[idx[(times >= t_death - 10) & (times < t_death)], 'will_die'] = 1

# 选择特征
features = ['hp', 'maxHp', 'nearEnemies', 'midEnemies', 'farEnemies',
            'totalEnemies', 'nearestDist', 'wave', 'weaponCount',
            'combo', 'iTime']
X = df[features].fillna(0)
y = df['will_die']

# 训练/测试集划分（按时间顺序，不用随机！）
split = int(len(X) * 0.8)
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

# 训练
model = RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42)
model.fit(X_train, y_train)

# 评估
y_pred = model.predict(X_test)
print(classification_report(y_test, y_pred))
```

**Step 3 — 特征重要性分析**

```python
# 可视化：哪些特征对预测死亡最重要？
importances = model.feature_importances_
indices = np.argsort(importances)[::-1]

plt.figure(figsize=(10, 6))
plt.bar(range(len(features)), importances[indices])
plt.xticks(range(len(features)), [features[i] for i in indices], rotation=45)
plt.title('Feature Importance: What Predicts Death?')
plt.tight_layout()
plt.show()
```

> **预期发现**：`nearestDist`（最近敌人距离）和 `hp` 应该是最重要的特征。如果 `nearEnemies` 的权重意外很低，多半是它与距离类特征高度相关（多重共线性）。注意：随机森林是尺度不变的，归一化对它没有影响，不需要为此做特征缩放。
>
> **实测结果（2026-07-31，30 局 / 2574 行，按局划分 train/test）**：
> RandomForest 准确率 94%，死亡类 precision 0.84 / recall 0.60 / F1 0.70；
> LogisticRegression 准确率 92%，死亡类 F1 0.60。
> 特征重要性排序：`hp` > `wave` > `totalEnemies` > `farEnemies` > `nearestDist`。
> 图见 `outputs/death_feature_importance.png`，脚本为仓库内 `death_predictor.py`（含按局划分、bool 清洗等修正）。

#### 可以尝试的变体

| 变体 | 学到的概念 |
|------|-----------|
| 用 `LogisticRegression` 替代 `RandomForest` | 线性 vs 非线性模型 |
| 添加归一化 `StandardScaler` | 特征缩放的重要性 |
| 添加交叉验证 `cross_val_score` | 避免过拟合 |
| 减少特征（只用前 5 个） | 特征选择 |
| 改变预测窗口（5 秒 / 15 秒 / 30 秒） | 标签构造对模型的影响 |
| 用不同玩家的数据做 train/test | 泛化能力 (domain shift) |

### 2.3 项目 B：分数预测器 (Score Predictor)

**问题定义**：只看一局游戏前 60 秒的数据，预测最终分数。

| | |
|---|---|
| **任务类型** | 回归 (Regression) |
| **输入** | 前 60 秒的统计聚合（平均击杀率、平均拾取率、受伤次数…） |
| **输出** | 最终分数（连续值） |

```python
# score_predictor.py
# 对每局游戏的前 60 秒做特征聚合
def aggregate_early_game(game_df, window_sec=60):
    early = game_df[game_df['timestamp'] <= window_sec]
    final_score = game_df['score'].max()

    features = {
        'avg_kill_rate': early['kills'].diff().mean(),
        'total_damage_events': (early['hp'].diff() < 0).sum(),
        'min_hp': early['hp'].min(),
        'weapons_by_60s': early['weaponCount'].max(),
        'max_combo_early': early['combo'].max(),
        'avg_near_enemies': early['nearEnemies'].mean(),
        'time_first_boss': early[early['bossAlive'] == True]['timestamp'].min(),
    }
    # 处理 NaN（可能前 60 秒没遇到 Boss）
    for k in features:
        if pd.isna(features[k]):
            features[k] = 0 if k != 'time_first_boss' else 999

    return features, final_score

# 汇总所有局：每局抽一个特征向量（aggregate_early_game 在上面定义）
games = [pd.read_csv(f) for f in glob.glob('data/*.csv')]
X_all, y_all = [], []
for game_df in games:
    feats, final_score = aggregate_early_game(game_df)
    X_all.append(feats)
    y_all.append(final_score)
X = pd.DataFrame(X_all)
y = np.array(y_all)

# 划分训练/测试
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 训练多个模型对比
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR

models = {
    'Linear': LinearRegression(),
    'RandomForest': RandomForestRegressor(n_estimators=100, random_state=42),
    'GradientBoost': GradientBoostingRegressor(n_estimators=100, random_state=42),
    'SVR': SVR(kernel='rbf'),
}

for name, model in models.items():
    model.fit(X_train, y_train)
    score = model.score(X_test, y_test)
    print(f'{name}: R² = {score:.3f}')
```

> **学到什么**：回归 vs 分类、R² 指标、模型对比、时序数据聚合为统计特征。
>
> **实测结果（2026-07-31，30 局）**：R² = Linear 0.41 / RandomForest 0.63 / GradientBoost 0.57 / SVR -0.56
> （30 局样本量小，SVR 明显过拟合）。
> 图见 `outputs/score_model_compare.png`，脚本为仓库内 `score_predictor.py`。

---

## 3. 第二阶段：强化学习入门 (Reinforcement Learning)

> **目标**：让 AI 学会玩游戏。这是最能体现 "用游戏学 ML" 优势的阶段。  
> **工具**：Python + Gymnasium + Stable-Baselines3（或纯 JavaScript 实现）

### 3.1 核心概念速览

```
                  ┌──────────┐
          action  │          │  reward
        ┌────────▶│  Agent   │─────────┐
        │         │          │         │
        │         └──────────┘         │
        │                              ▼
  ┌─────┴──────────────────────────────────┐
  │              Environment               │
  │  (Neon Survivor 游戏)                  │
  │                                        │
  │  State: [hp, enemies, wave, ...]       │
  │  Action: move_8dir, dash, pick_card     │
  │  Reward: kills + gems - damage         │
  └────────────────────────────────────────┘
```

### 3.2 项目 C：Q-Learning 学会走位

> ✅ **已完成（2026-07-31）**：项目 C 已落地并跑通，见 `js/rl-agent.js`（Q-Learning 智能体）、
> `train_rl.js`（无头训练器）、`rl_analysis.py`（训练曲线 + 评估对比图）。
> 实测（1000 局训练 / 同种子 30 局评估）：训练 AI 平均分 **1531 vs 随机基线 825（+86%）**，
> 平均存活时间 **89.4s vs 82.6s（+8%）**；训练曲线稳定上升（前 50 局平均奖励 60.0 → 最后 50 局 94.7）。
> 训练只需约 1 分钟（Node VM 沙箱，约 1100 局/分钟）。图见 `outputs/rl_training_curve.png`、`outputs/rl_eval_compare.png`。
>
> 快速上手：
> ```bash
> node train_rl.js 1000 30 42          # 训练 + 评估（Q 表自动保存）
> python rl_analysis.py                # 出训练曲线和对比图
> ```
> 想亲眼看着 AI 玩：训练完直接双击打开 `neon-survivor/index.html?rl=1`（Q 表已内嵌为
> `js/rl-qtable-data.js`，无需 HTTP 服务器），AI 会以 ε=0 纯利用模式自动游玩。

**为什么从 Q-Learning 开始？** —— 它是 RL 的 Hello World。用一个表格（Q-Table）存储"在状态 S 做动作 A 的预期收益"，不需要神经网络，整个算法逻辑透明可见。

#### 离散化设计

```
状态空间（离散化后，全部采用"相对玩家的局部特征"）:
  - 最近敌人方向: 8 方向之一（N, NE, E, SE, S, SW, W, NW）
  - 最近敌人距离: 3 档（<150 / 150~400 / ≥400 像素）
  - 附近敌人数:   3 档（150px 内：0 / 1-2 / ≥3）
  - 血量区间:     [0-25%), [25-50%), [50-75%), [75-100%]
  - 是否有 Boss:  yes / no

  总状态数: 8 × 3 × 3 × 4 × 2 = 576 个离散状态

> **为什么不用绝对坐标**：游戏世界是对称的，同样的局部战况在任何位置都一样。
> 用"玩家在第几格"会让每种战况在 100 个格子里重复 100 次，Q 表既膨胀又学不到泛化。
> 如果你想引导 AI 主动去捡经验宝石，再补一个"最近宝石方向/距离"特征即可。

动作空间:
  0: 不动    1: N    2: NE   3: E
  4: SE      5: S    6: SW   7: W    8: NW
  9: 冲刺(N) 10: 冲刺(NE) ... (可选，先不加)

动作向量（映射到 Input.getMove 的返回值）:
const ACTION_VECTORS = [
  { x: 0, y: 0 },              // 0 不动
  { x: 0, y: -1 },             // 1 N
  { x: 0.7071, y: -0.7071 },   // 2 NE
  { x: 1, y: 0 },              // 3 E
  { x: 0.7071, y: 0.7071 },    // 4 SE
  { x: 0, y: 1 },              // 5 S
  { x: -0.7071, y: 0.7071 },   // 6 SW
  { x: -1, y: 0 },             // 7 W
  { x: -0.7071, y: -0.7071 },  // 8 NW
];
```

#### 奖励函数设计（关键！）

```python
REWARDS = {
    'per_second_alive':    +0.1,   # 存活每秒
    'kill_enemy':          +1.0,   # 击杀
    'collect_gem':         +0.5,   # 拾取经验
    'level_up':            +2.0,   # 升级
    'kill_boss':           +10.0,  # 击杀 Boss
    'take_damage':         -5.0,   # 受伤
    'die':                 -20.0,  # 死亡
    'too_close_to_enemy':  -0.2,   # 与敌人距离 < 50px（惩罚危险行为）
    'dash_used':           -0.05,  # 使用冲刺（防止滥用）
}
```

#### 实现方案选择

你有两个方案，推荐从 **方案 A** 开始做验证，然后用 **方案 B** 做规模化训练。

**方案 A：纯 JavaScript（在浏览器中训练）**

直接在游戏中用 JS 实现 Q-Learning，在 autotest 的模拟循环里逐帧调用训练函数。适合学习和 demo。

```javascript
// js/rl-agent.js — 新建文件
const RLAgent = {
  qTable: {},       // key: "dir_distB_denB_hpBkt_boss", value: [Q0, Q1, ..., Q8]
  alpha: 0.1,       // 学习率
  gamma: 0.95,      // 折扣因子
  epsilon: 0.3,     // 探索率
  decay: 0.9995,    // 每步衰减

  // 离散化状态（全部用相对玩家的局部特征，不用绝对坐标）
  discretize(s) {
    // 无敌人时最近敌人坐标是 null，退回玩家自身位置（方向取默认值）
    const nx = s.nearestEnemyX != null ? s.nearestEnemyX : s.x;
    const ny = s.nearestEnemyY != null ? s.nearestEnemyY : s.y;
    const dir = Math.floor((Math.atan2(ny - s.y, nx - s.x) + Math.PI) / (Math.PI / 4) + 0.5) % 8;
    const distB = s.nearestDist < 150 ? 0 : (s.nearestDist < 400 ? 1 : 2);
    const denB = s.nearEnemies === 0 ? 0 : (s.nearEnemies <= 2 ? 1 : 2);
    const hpBkt = Math.min(3, Math.floor(s.hp / s.maxHp * 4));
    const boss = s.bossAlive ? 1 : 0;
    return `${dir}_${distB}_${denB}_${hpBkt}_${boss}`;
  },

  // 选择动作 (ε-greedy)
  chooseAction(stateKey) {
    if (!this.qTable[stateKey]) {
      this.qTable[stateKey] = new Array(9).fill(0);
    }
    if (Math.random() < this.epsilon) {
      return Math.floor(Math.random() * 9);  // explore
    }
    // exploit: 选 Q 值最大的动作
    return this.qTable[stateKey].indexOf(Math.max(...this.qTable[stateKey]));
  },

  // Q-Learning 更新
  learn(prevStateKey, action, reward, stateKey) {
    if (!this.qTable[stateKey]) {
      this.qTable[stateKey] = new Array(9).fill(0);
    }
    const oldQ = this.qTable[prevStateKey][action];
    const nextMax = Math.max(...this.qTable[stateKey]);
    this.qTable[prevStateKey][action] =
      oldQ + this.alpha * (reward + this.gamma * nextMax - oldQ);
  },

  // 每步衰减 epsilon
  decayEpsilon() {
    this.epsilon = Math.max(0.02, this.epsilon * this.decay);
  },

  // 导出训练结果
  save() {
    localStorage.setItem('rl-qtable', JSON.stringify(this.qTable));
  },
  load() {
    const saved = localStorage.getItem('rl-qtable');
    if (saved) this.qTable = JSON.parse(saved);
  },
};
```

在 `index.html` 中引入，然后让它在 autotest 模式里运行：

```javascript
// 在 autotest 分支中插入 RL 训练循环。
// 把下面的块放在 main.js 的 autotest setTimeout 的 try 块开头（for 循环之前），
// 然后在 for 循环体最前面加一行：`if (trainStep) trainStep();`
let trainStep = null;

if (location.search.includes('train')) {
  RLAgent.load();
  let prevStateKey = null;
  let prevAction = null;
  let prevStats = null;    // 上一帧的累计值快照，用来推断"这一帧发生了什么"
  let episodeReward = 0;
  let episodeCount = 0;

  const snapshot = (s) => ({ kills: s.kills, level: s.level, hp: s.hp, bossAlive: s.bossAlive });
  const calculateReward = (s) => {
    if (!s.alive) return -20;                         // 死亡 -20
    let r = 0.1 / 60;                                 // 存活：0.1/秒 ÷ 60 帧
    if (prevStats) {
      r += (s.kills - prevStats.kills) * 1.0;         // 击杀 +1.0
      r += (s.level - prevStats.level) * 2.0;         // 升级 +2.0
      r += Math.min(0, s.hp - prevStats.hp) * 0.5;    // 受伤（扣血×0.5；回血是正的，不奖励）
      if (prevStats.bossAlive && !s.bossAlive) r += 10.0;  // 击杀 Boss +10
    }
    prevStats = snapshot(s);
    return r;
  };

  trainStep = () => {
    const state = Game.getState();
    if (!state) return;
    const stateKey = RLAgent.discretize(state);

    // 死亡 → 结算并重启。必须重置 prev*，否则会把"上一局的末帧"错当"下一局的初帧"来学习
    if (!state.alive) {
      episodeReward += calculateReward(state);
      console.log(`Episode ${++episodeCount}: reward=${episodeReward.toFixed(1)}, epsilon=${RLAgent.epsilon.toFixed(3)}`);
      RLAgent.save();
      Game.start();
      prevStateKey = null; prevAction = null; prevStats = null; episodeReward = 0;
      return;
    }

    const reward = prevStateKey ? calculateReward(state) : 0;
    if (prevStateKey) RLAgent.learn(prevStateKey, prevAction, reward, stateKey);
    episodeReward += reward;

    const action = RLAgent.chooseAction(stateKey);
    Input.getMove = () => ACTION_VECTORS[action];     // 覆盖键盘输入
    RLAgent.decayEpsilon();

    prevStateKey = stateKey;
    prevAction = action;
  };
}
```

> **运行方式**：打开 `index.html?autotest=1&train=1&mortal=1&ticks=600000`，打开控制台观察每局的总奖励是否在上升。
>
> 注意两点：
> 1. autotest 默认只跑 14000 帧（约 233 秒），只够 1-2 局，务必用 `&ticks=` 调大；
> 2. `trainStep()` 必须放在 autotest 的**同步 for 循环**里调用（不要另起 `requestAnimationFrame` 循环）——
>    训练循环会在 state 进入 `over` 之前就 `Game.start()` 重启，因此不会触发 autotest 自带的
>    "只重启一次"限制（main.js 的 `restarted` 标志）。升级三选一由 autotest 原有的
>    `UI.pickByIndex(...)` 自动处理，训练循环不需要管。

> **仓库实际实现（推荐）**：上面的浏览器内训练适合理解原理；仓库里的 `train_rl.js` 是它的
> 无头进化版——复用 `collect_data.js` 的 VM 沙箱，不打开浏览器就能以约 1100 局/分钟的速度训练，
> 并按局线性衰减 ε（1.0 → 0.05），每 50 局自动保存 Q 表。状态离散化（576 态）与奖励设计与本节一致；
> 动作空间为 9（八方向移动 + 冲刺）。评估时用同一批随机种子对比随机基线，保证公平。

**方案 B：Python Gym 封装（推荐用于规模化训练）**

把游戏包装成标准 Gym 环境，用 Stable-Baselines3 训练：

```python
# envs/neon_survivor_env.py
import gymnasium as gym
from gymnasium import spaces
import numpy as np
from selenium import webdriver
# 或通过 WebSocket 与游戏通信

class NeonSurvivorEnv(gym.Env):
    def __init__(self, headless=True):
        super().__init__()
        # 状态空间：21 维浮点数向量
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(21,), dtype=np.float32
        )
        # 动作空间：9 个离散动作
        self.action_space = spaces.Discrete(9)

        # 启动浏览器 / 连接游戏
        # ...实现细节...

    def step(self, action):
        # 发送动作到游戏，等待一帧，获取新状态和奖励
        # ...
        return observation, reward, terminated, truncated, info

    def reset(self):
        # 重启游戏
        # ...
        return observation, info
```

然后：

```python
from stable_baselines3 import DQN, PPO

env = NeonSurvivorEnv()
model = DQN('MlpPolicy', env, learning_rate=1e-3, buffer_size=50000,
            exploration_fraction=0.3, verbose=1)
model.learn(total_timesteps=500_000)
model.save('neon_survivor_dqn')
```

### 3.3 项目 D：DQN — 用神经网络替代 Q-Table

当你验证 Q-Table 可行后，升级到 DQN：

| Q-Table | DQN |
|---------|-----|
| 状态必须离散化 | 可直接输入连续值 |
| 表格存储 Q 值 | 神经网络近似 Q 函数 |
| 状态多了就爆炸（维度诅咒） | 可扩展到高维状态 |
| 透明可解释 | 需要 experience replay + target network 稳定训练 |

DQN 的核心改进：
1. **Experience Replay**：把经验 `(s, a, r, s')` 存到缓冲区，随机采样训练（打破时序相关性）
2. **Target Network**：用两个网络（在线网络 + 目标网络），定期同步，防止训练震荡
3. **连续状态输入**：hp 归一化到 [0,1]；敌人坐标转为相对于玩家的偏移；密度统计直接输入

### 3.4 项目 D'：遗传算法（种群进化，推荐）

> **实测教训（2026-07-31）**：原 DQN 训练 500 局（约 6 分钟）后评估分数 876 ≈ 随机基线 825，
> 最佳检查点停在第 50 局，训练曲线毫无上升——根因是奖励缩放(0.05) × 学习率(0.0008) 下
> Q 函数学成“平面”，贪心策略退化；而 Q-Table 因直接更新状态-动作对，同样参数下 1000 局
> 能 +86%。调大 `DQN_SCALE=2 DQN_LR=0.003` 后 40 局即有起色，说明 DQN 能学但**对超参极其敏感**。

遗传算法不做 TD/自举，直接用**当局得分**当适应度搜索权重空间，每一代都有
best/mean/median 曲线，天然可可视化、可解释：

| 环节 | 做法 |
|------|------|
| 个体 | 一个小 MLP（15→48→24→9），基因组 = 全部权重/偏置 |
| 适应度 | 每个体在自己的 3 个固定种子上打 3 局取平均得分（多局平均压噪声） |
| 选择 | 精英保留（top2）+ 锦标赛选择（k=3） |
| 交叉 | 均匀交叉（逐权重取父 A/父 B） |
| 变异 | 高斯变异，σ 从 0.25 逐代衰减到 0.05；少量个体大变异 + 每代 1 个“移民” |
| 冠军赛 | 每代前 4 名在 3 个**固定验证种子**上重测，赢家升级为冠军（曲线诚实单调） |
| 停滞重启 | 冠军分连续 8 代不提升 → σ 重启到 0.175 + 底部 30% 槽位重随机化（最多每 6 代一次） |

> **实测教训（2026-07-31）**：改版前（2 局/个体、σ 衰减到 0.03）30 代跑下来 best 在
> 853~1752 间纯噪声震荡、mean 只从 662→776、冠军分 30 代只提升 2 次——方差淹没了进化信号，
> σ 衰减到底后种群冻结且没有重启机制。**3 局/个体 + 停滞重启**让长跑不再"白跑"。

```bash
node train_ga.js 30 16 3        # 30 代 × 16 个体 × 3 局/个体（约 1.5 分钟）
python ga_analysis.py           # 出静态 PNG（outputs/ga_evolution.png）
```

输出：
- `outputs/ga_dashboard.html`：**自包含 GA 可视化仪表盘**（双击打开）：best/mean/median
  进化曲线、种群散点、末代分布直方图、名人堂 TOP10、冠军 vs 随机基线对比
- `outputs/ga_curve.csv` / `ga_generations.csv` / `ga_eval.csv`：明细数据
- `data/ga_best.json` + `neon-survivor/js/ga-weights-data.js`：冠军基因组

#### 实时可视化训练（推荐：边训练边看）

```bash
# 终端 1：启动仪表盘服务器
node live_dashboard.js           # → 浏览器开 http://localhost:8899

# 终端 2：开始训练（末位 snapshots 开启"AI 打游戏"画面录制）
node train_ga.js 60 16 3 20260731 snapshots
```

浏览器里**训练过程中**实时看到：best/mean/median/冠军验证进化曲线、当前代种群散点、
统计卡片（当前代/冠军分/σ/对局速率）、事件日志（新冠军/停滞重启提示），以及迷你视窗里
**当前这一局 AI 正在打的实时战况**（敌人按类型配色、玩家血条、波次/分数 HUD）。
冠军分连续 8 代不提升时，曲线图上会出现金色 R 标记 + "RESTART" 徽标。
训练结束后 `http://localhost:8899/?run=<运行id>` 可整场回放；下拉框可切换历史运行。

实测（2026-07-31，30 代/59s）：冠军在固定验证种子 1280 → 1300 → 1489（阶梯式上升）；
换 16 个新种子评估：冠军 1217 vs 随机 714（**+70%**），与 Q-Table 1000 局（+86%）同级。
观看冠军 AI 游玩：双击打开 `neon-survivor/index.html?ga=1`。

---

## 4. 第三阶段：深度学习 (Deep Learning)

> **目标**：掌握神经网络的设计、训练、调试。  
> **工具**：PyTorch（推荐）/ TensorFlow、TensorBoard

### 4.1 项目 E：升级推荐系统 (Upgrade Recommender)

**问题定义**：在升级三选一的时候，哪个选择最有利于最终得分/存活？

这是一个 **Learning to Rank** 问题。

#### 数据收集

升级点自动记录（注意：真实升级选项是 `{ kind: 'wup'|'wnew'|'p'|'heal', key }`，**没有** `lv`/`passive` 字段；
`UI._curOpts` 是当前三张卡的数组，`opt._idx` 是玩家选的第几张 0/1/2）：
```javascript
// 在 Game.chooseUpgrade(opt) 中记录（在 applyUpgrade(opt) 之前调用，快照才是"决策时"的状态）
DataLogger.logLevelUp(
  Game.getState(),
  UI._curOpts.map(o => ({ kind: o.kind, key: o.key })),
  opt._idx
);
```

#### 方案：Contextual Bandit / 监督学习

```python
import json

# 每局的数据分两个文件：状态 CSV + 升级事件 JSON（同名同目录）
def load_game(f):
    df = pd.read_csv(f)
    try:
        with open(f.replace('.csv', '.events.json')) as fp:
            events = json.load(fp)
    except FileNotFoundError:
        events = []
    return df, events

# 简化版：把"选了某个选项后未来 30 秒的分数增长"作为标签
def label_upgrade_choices(df, events, horizon_sec=30):
    """为每个升级决策打标签：所选选项 → 未来 horizon 秒的分数增长"""
    labeled = []
    for ev in events:
        t0 = ev['time']
        future = df[(df['timestamp'] > t0) & (df['timestamp'] <= t0 + horizon_sec)]
        if len(future) == 0:
            continue  # 决策太靠近死亡，没有未来数据，丢弃
        labeled.append({
            'state': ev['state'],              # 决策瞬间的状态快照（含 score）
            'options': ev['options'],          # [{kind, key} × 3]
            'chosen': ev['chosen'],            # 0/1/2
            'score_delta': future['score'].iloc[-1] - ev['state']['score'],
        })
    return labeled

# 汇总所有局
labeled = []
for f in glob.glob('data/*.csv'):
    df, events = load_game(f)
    labeled += label_upgrade_choices(df, events)

# 把每个决策展开成 3 个候选（每个选项一行）：
# 输入 = 状态特征 + 选项特征，输出 = 该选项的预期分数增量。部署时选预测值最高的卡。
rows = []
for d in labeled:
    st = d['state']
    base = {
        'hp': st['hp'], 'nearestDist': st['nearestDist'],
        'nearEnemies': st['nearEnemies'], 'weaponCount': st['weaponCount'],
        'wave': st['wave'], 'score': st['score'],
    }
    for i, opt in enumerate(d['options']):
        rows.append({
            **base,
            'opt_kind': opt['kind'],              # wup / wnew / p / heal
            'is_chosen': int(i == d['chosen']),   # 这个候选是不是实际被选中的
            'score_delta': d['score_delta'] if i == d['chosen'] else 0,
        })
data = pd.DataFrame(rows)
X = pd.get_dummies(data.drop(columns=['score_delta']), columns=['opt_kind'])
y = data['score_delta']

from sklearn.ensemble import RandomForestRegressor
model = RandomForestRegressor(n_estimators=200, random_state=42)
model.fit(X, y)
```

> **诚实的提示**：我们只知道"实际选中的那项"的分数增量，另外两项只能填 0，这是 off-policy
> 数据的固有限制——严格的做法是 Contextual Bandit（如 LinUCB / Thompson Sampling）。
> 这里的监督学习近似能让你跑通"特征 → 预测 → 决策"的完整链路，够你理解核心概念。

### 4.2 项目 F：用 TensorFlow.js 在浏览器中推理

如果你不想离开 JavaScript 生态，可以在浏览器中直接运行神经网络：

```html
<!-- 在 index.html 中引入 -->
<script src="https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@latest"></script>
```

```javascript
// js/ml-brain.js
const GameBrain = {
  model: null,

  async init() {
    // 一个简单的前馈网络
    this.model = tf.sequential();
    this.model.add(tf.layers.dense({ units: 64, activation: 'relu', inputShape: [21] }));
    this.model.add(tf.layers.dense({ units: 32, activation: 'relu' }));
    this.model.add(tf.layers.dense({ units: 9, activation: 'linear' }));  // 9 个动作的 Q 值
    this.model.compile({ optimizer: 'adam', loss: 'meanSquaredError' });
  },

  predict(stateArray) {
    // stateArray: 21 个浮点数的数组
    const input = tf.tensor2d([stateArray]);
    const qValues = this.model.predict(input);
    return qValues.argMax(1).dataSync()[0];  // 返回最佳动作索引
  },

  async train(batch) {
    // batch = { states: Float32Array[], targets: Float32Array[] }
    const xs = tf.tensor2d(batch.states);
    const ys = tf.tensor2d(batch.targets);
    await this.model.fit(xs, ys, { epochs: 1, batchSize: 32 });
  },
};
```

> **学到什么**：神经网络架构设计、激活函数选择、损失函数、batch training、浏览器端推理。

### 4.3 项目 G：模仿学习 — 让 AI 模仿你的操作

**问题定义**：录制你自己的操作，训练 AI 模仿你。

比 RL 训练更快收敛，因为 AI 有"参考动作"而不是从零探索。

```javascript
// 录制模式
const Recorder = {
  episodes: [],
  _recording: false,

  start() { this._recording = true; },
  stop() { this._recording = false; },

  step(state, action) {
    if (!this._recording) return;
    this.episodes.push({ state: Game.getState(), action });
  },

  export() {
    return JSON.stringify(this.episodes);
  },
};
```

在 `index.html?record=1` 模式下，你正常玩游戏，所有操作被记录。然后用这些数据做 Behavioral Cloning：

```python
# 行为克隆
import torch.nn as nn

class ImitationNet(nn.Module):
    def __init__(self, input_dim=21, output_dim=9):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, output_dim),
        )

    def forward(self, x):
        return self.net(x)

# 训练：交叉熵损失，你选的动作为 ground truth
```

---

## 5. 第四阶段：进阶课题

> 当你完成前三个阶段后，这些方向可以持续探索。

### 5.1 自我对弈 (Self-Play)

利用游戏已有的双人联机架构：
- 主机运行 AI 1，客机运行 AI 2
- 互相对战（如果加入 PvP 元素）或合作对抗敌人
- 用 ELO 评分追踪 AI 的进步
- 类似 AlphaGo 的训练范式

### 5.2 程序化内容生成 (Procedural Content Generation via ML)

- 用 **GAN / VAE** 生成新的弹幕模式
- 用 **强化学习** 设计自动平衡的敌人波次（难度自适应）
- 训练一个模型来评估"这关好不好玩"

### 5.3 多智能体强化学习 (Multi-Agent RL)

- P1 和 P2 由两个独立的 RL agent 控制
- 研究合作策略的涌现（谁吸引火力？谁输出？）
- 通信协议：agent 之间是否要共享信息？

### 5.4 世界模型 (World Model)

- 训练一个神经网络来**预测游戏的下一帧状态**
- 如果模型能准确预测"我往左走 → 敌人也会往左追"，那它已经学会了游戏的内在动态
- 在这个"世界模型"里做规划（类似 Dreamer 算法）

### 5.5 可解释性分析

- 用 **SHAP / LIME** 解释 AI 的每个决策
- 可视化 AI "看到了什么"（注意力热力图）
- 对比 AI 的走位策略和人类高手的走位策略

---

## 6. 推荐技术栈 & 学习资源

### 技术栈

| 用途 | 推荐工具 | 替代方案 |
|------|---------|---------|
| 传统 ML | scikit-learn | - |
| 深度学习框架 | PyTorch | TensorFlow / Keras |
| 浏览器端 DL | TensorFlow.js | ONNX Runtime Web |
| RL 框架 | Stable-Baselines3 | RLlib, CleanRL |
| 环境封装 | Gymnasium (gym) | 自建 WebSocket 通信 |
| 数据处理 | pandas + numpy | polars |
| 可视化 | matplotlib + seaborn | plotly, TensorBoard |
| 实验管理 | Jupyter Notebook | VS Code + .py 脚本 |
| 浏览器自动化 | Selenium / Playwright | 游戏自带 autotest |

### 学习资源

**入门课程：**
- [fast.ai Practical Deep Learning](https://course.fast.ai/) — 从代码入手，最实用的 DL 入门
- [吴恩达 Machine Learning Specialization](https://www.coursera.org/specializations/machine-learning-introduction) — 理论基础
- [HuggingFace Deep RL Course](https://huggingface.co/learn/deep-rl-course/) — 最好的 RL 入门课，免费

**实战参考：**
- [Stable-Baselines3 文档](https://stable-baselines3.readthedocs.io/) — RL 算法的一站式实现
- [Gymnasium 文档](https://gymnasium.farama.org/) — 标准环境接口
- [PyTorch 官方教程](https://pytorch.org/tutorials/)

**书籍：**
- 《动手学深度学习》(d2l.ai) — 中文、免费、有 PyTorch 版本
- 《Reinforcement Learning: An Introduction》(Sutton & Barto) — RL 圣经
- 《Python机器学习基础教程》(Introduction to ML with Python) — scikit-learn 最佳入门

---

## 7. 建议时间表

> ✅ 进度（2026-07-31）：W1-2（实验平台 + 无头数据收集）、W3-4（项目 A）、W5（项目 B）已完成。

```
┌─────────────────────────────────────────────────────────────────┐
│ 周次    │ 内容                        │ 产出                     │
├─────────┼─────────────────────────────┼──────────────────────────┤
│ W1-2    │ 环境搭建 + 数据记录器       │ getState() + DataLogger  │
│         │ 玩 30 局，收集数据          │ ~5000 行 CSV 数据        │
├─────────┼─────────────────────────────┼──────────────────────────┤
│ W3-4    │ 项目 A：死亡预测器          │ Jupyter Notebook         │
│         │ 学会分类、特征重要性        │ 一份分析报告             │
├─────────┼─────────────────────────────┼──────────────────────────┤
│ W5      │ 项目 B：分数预测器          │ 多模型对比结果           │
│         │ 回归、模型对比              │                          │
├─────────┼─────────────────────────────┼──────────────────────────┤
│ W6-7    │ 项目 C：Q-Learning 走位     │ ✅ 已完成：平均分+86%     │
│         │ 离散化、奖励设计、表格法    │ 训练曲线上升，Q 表可导出   │
├─────────┼─────────────────────────────┼──────────────────────────┤
│ W8-10   │ 项目 D：DQN                │ AI 存活时间 > 人类平均    │
│         │ 神经网络替代 Q-Table        │                          │
├─────────┼─────────────────────────────┼──────────────────────────┤
│ W11-12  │ 项目 E：升级推荐            │ 推荐准确率 > 70%          │
│         │ Contextual Bandit / Ranking │                          │
├─────────┼─────────────────────────────┼──────────────────────────┤
│ W13+    │ 项目 G：模仿学习            │ AI 模仿你的操作风格       │
│         │ 录制 → 训练 → 部署           │                          │
├─────────┼─────────────────────────────┼──────────────────────────┤
│ 持续    │ 第四阶段进阶课题            │ 自选方向深入             │
└─────────┴─────────────────────────────┴──────────────────────────┘
```

---

## 附录 A：关键游戏架构速览

了解你要改造的代码结构：

```
neon-survivor/
├── index.html          # 入口，所有 UI 元素
├── server.js           # WebSocket 联机服务器
├── js/
│   ├── main.js         # 启动 + 主循环 + 冒烟测试钩子
│   ├── game.js         # 核心游戏逻辑 (Game 对象)
│   ├── entities.js     # 玩家/敌人/子弹/宝石/道具
│   ├── weapons.js      # 5 种武器定义 + WeaponSys
│   ├── input.js        # 键盘/触屏输入
│   ├── ui.js           # UI 渲染（HUD/升级卡片/结束画面）
│   ├── particles.js    # 粒子特效系统 (FX 对象)
│   ├── world.js        # 背景/星空/网格/镜头
│   ├── audio.js        # WebAudio 程序化音效
│   ├── utils.js        # 工具函数 (U 对象)
│   └── net.js          # WebSocket 联机通信 (Net 对象)
├── css/
│   └── style.css
└── assets/
    └── fonts/
```

### ML 改造会涉及的主要文件

| 文件 | 改造方式 | 状态 |
|------|---------|------|
| `js/game.js` | 新增 `getState()`，`start()`/`update()`/`gameOver()`/升级流程接入 DataLogger | ✅ 已实现 |
| `js/input.js` | 新增 `setExternalController()` / `clearExternalController()`，getMove 外部控制器优先 | ✅ 已实现 |
| `js/logger.js` | **新建**，数据记录器（每秒一行 CSV + 升级事件 JSON） | ✅ 已实现 |
| `collect_data.js` | **新建**，无头批量跑局收集数据（Node + VM 沙箱） | ✅ 已实现 |
| `death_predictor.py` | **新建**，项目 A：死亡预测器 | ✅ 已实现 |
| `score_predictor.py` | **新建**，项目 B：分数预测器 | ✅ 已实现 |
| `requirements.txt` | **新建**，Python 依赖清单 | ✅ 已实现 |
| `js/rl-agent.js` | **新建**，Q-Learning 智能体（576 态离散化 + 9 动作 + 奖励设计） | ✅ 已实现 |
| `train_rl.js` | **新建**，无头训练器（VM 沙箱，ε 衰减，自动保存 Q 表） | ✅ 已实现 |
| `rl_analysis.py` | **新建**，训练曲线 + 随机基线对比分析图 | ✅ 已实现 |
| `js/rl-qtable-data.js` | **生成物**，训练好的 Q 表（浏览器 `?rl=1` 加载，勿手改） | ✅ 由 train_rl.js 生成 |
| `js/ml-brain.js` | **新建**，TensorFlow.js 神经网络 | ⏳ 项目 F |
| `index.html` | 引入新 JS 文件，新增训练模式按钮 | ◐ 已引入 `logger.js` / `rl-agent.js` / `rl-qtable-data.js` |
| `js/main.js` | 新增 `?rl=1`（观看 AI 游玩）模式分支 | ✅ `?rl=1` 已实现；`?train=1` / `?record=1` ⏳ 项目 D/G |

### 关键全局变量

| 变量 | 说明 |
|------|------|
| `player` | 当前玩家对象 (P1) |
| `enemies` | 敌人数组 |
| `bullets` | 玩家子弹数组 |
| `ebullets` | 敌方子弹数组 |
| `gems` | 经验宝石数组 |
| `Game` | 核心游戏对象 |
| `WeaponSys` | 武器系统 |
| `FX` | 粒子特效 |
| `U` | 工具函数集 (dist, angleTo, clamp, rand, weightedPick 等) |
| `World` | 世界/镜头 |
| `Input` | 输入系统 |
| `Net` | 联机通信 |
| `UI` | 界面渲染 |

### 已有的无头运行能力

`index.html?autotest=1` 会：
1. 自动开始游戏
2. 用预编程的随机转向运动模拟输入（每 50 帧随机改一次方向，见 main.js:136）
3. 自动选择升级（随机三选一）
4. 模拟 14000 帧后输出统计
5. `&mortal=1` 关闭无敌（默认无敌），`&ticks=N` 自定义帧数

**这个钩子是 ML 批量实验的基石**——你不需要 Selenium，直接在浏览器里就能跑几千局。

做 RL 训练时注意：
- 默认 14000 帧只够 1-2 局，训练请用 `&ticks=600000` 之类拉大；
- autotest 自带的重启逻辑只允许"死一次重启一次"（`restarted` 标志，见 main.js），
  训练循环如果放在 autotest 的 for 循环里、并在 state 进入 `over` 前自行 `Game.start()` 重启，
  就不会触发这个限制。

---

## 附录 B：术语表

| 术语 | 英文 | 一句话解释 |
|------|------|-----------|
| 特征 | Feature | 模型的输入，如"hp=80, nearestDist=120" |
| 标签 | Label | 模型要预测的目标，如"will_die=0" |
| 分类 | Classification | 预测类别（是/否、类型A/B/C） |
| 回归 | Regression | 预测连续值（分数、存活时间） |
| 过拟合 | Overfitting | 模型记住了训练数据但泛化差 |
| 交叉验证 | Cross-Validation | 把数据分成 K 份轮流做测试集 |
| 状态 | State | RL 中环境的一帧快照 |
| 动作 | Action | Agent 能做的一件事 |
| 奖励 | Reward | 执行动作后的即时反馈 |
| 策略 | Policy | 从状态到动作的映射规则 |
| Q 值 | Q-Value | 在状态 s 做动作 a 的预期累积奖励 |
| 折扣因子 | Gamma (γ) | 未来的奖励打多少折扣（0-1） |
| 探索率 | Epsilon (ε) | 随机选择动作的概率（探索 vs 利用） |
| 经验回放 | Experience Replay | 把过去经验存起来随机抽取训练 |
| 目标网络 | Target Network | DQN 中用来稳定训练的慢更新网络 |
| 回合 | Episode | 一局完整的游戏（从开始到死亡） |
| 步 | Step/Timestep | 游戏中的一帧 |
| 行为克隆 | Behavioral Cloning | 让 AI 模仿人类的操作记录 |
| 自我对弈 | Self-Play | AI 和 AI 自己对战来进化 |

---

> **记住：ML 的学习曲线是先陡后缓。** 前两周你可能大部分时间在配环境和处理数据格式，这是正常的。一旦完成项目 A（死亡预测器），你就走通了完整的 ML 流程，后面的项目会越来越顺。
>
> 遇到任何问题，先在游戏代码里 `console.log` 看看数据长什么样——你自己的代码是你最好的老师。

---

> **v1.2 更新（2026-07-31）**：第 1 节「实验平台改造」的三个能力（`getState()` / 外部控制 / `DataLogger`）已全部实现，
> 文档中的代码片段已与仓库实际代码核对一致。
>
> **v1.3 更新（2026-07-31）**：第一阶段完成——新增无头数据收集器 `collect_data.js` 与 `data/` 数据集（30 局 / 2574 行）；
> 项目 A/B 脚本（`death_predictor.py` / `score_predictor.py`）与结果图（`outputs/`）；
> 修复 DataLogger 导出 CSV 时对含逗号字段（weaponLevels/passives）的引号转义。
>
> **v1.4 更新（2026-07-31）**：项目 C（Q-Learning 走位）完成——新增 `js/rl-agent.js`、`train_rl.js`、`rl_analysis.py`；
> 无头训练 1000 局（约 1 分钟），同种子评估：训练 AI 平均分 1531 vs 随机基线 825（+86%）、
> 平均存活 89.4s vs 82.6s（+8%）；新增浏览器 `?rl=1` 观看模式（Q 表内嵌 `js/rl-qtable-data.js`）。

*文档版本: v1.4 · 最后更新: 2026-07-31*
