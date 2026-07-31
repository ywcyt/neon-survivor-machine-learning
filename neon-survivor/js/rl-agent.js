'use strict';
/* ============ RL Agent：Q-Learning 走位（项目 C） ============
 *
 * 纯表格 Q-Learning，目标是让 AI 学会躲避敌人、活得更久。
 *
 * 状态离散化（全部用"相对玩家的局部特征"，不用绝对坐标——世界是对称的）：
 *   最近敌人方向(8) × 最近敌人距离(3) × 附近敌人数(3) × 血量(4) × 有无Boss(2) = 576 种状态
 *
 * 动作空间(9)：
 *   0-7：八方向移动；8：沿上次移动方向相位冲刺
 *
 * 奖励设计：
 *   存活少量正奖励 / 击杀、升级正奖励 / 受伤负奖励 / 死亡重罚
 *
 * 同时服务于两种环境：
 *   - 无头训练（train_rl.js 在 Node VM 沙箱中驱动）
 *   - 浏览器观看（index.html?rl=1 加载训练好的 Q 表，ε=0 纯利用）
 */

/* 9 个动作：0-7 八方向移动，8 冲刺（沿上次移动方向） */
const RL_ACTIONS = [];
for (let i = 0; i < 8; i++) {
  const a = (i / 8) * TAU;
  RL_ACTIONS.push({ x: Math.cos(a), y: Math.sin(a), dash: false });
}
RL_ACTIONS.push({ x: 0, y: 0, dash: true });

const RLAgent = {
  /* ---- 超参数 ---- */
  alpha: 0.12,       // 学习率
  gamma: 0.92,       // 折扣因子（每步约 1/15 秒）
  eps: 1.0,          // 当前探索率（训练时逐局衰减）
  epsEnd: 0.05,      // 探索率下限
  N_STATE: 8 * 3 * 3 * 4 * 2,   // 576
  N_ACTION: RL_ACTIONS.length,   // 9

  /* ---- 内部状态 ---- */
  q: null,           // 扁平 Q 表 Float64Array(N_STATE * N_ACTION)
  _lastS: -1,        // 上一步的离散状态
  _lastA: 0,         // 上一步执行的动作
  _lastDir: { x: 0, y: -1 },  // 上次移动方向（冲刺用）

  /* 重置 Q 表（开始新训练时调用） */
  init() {
    this.q = new Float64Array(this.N_STATE * this.N_ACTION);
    this._lastS = -1;
    this._lastDir = { x: 0, y: -1 };
  },

  /* 每局开始时清空"上一帧"记忆 */
  resetEpisode() {
    this._lastS = -1;
    this._lastDir = { x: 0, y: -1 };
  },

  /* ---- 状态离散化：getState() 原始快照 → 0..575 ---- */
  discretize(st) {
    if (!st) return 575;

    // 最近敌人方向（8 档）。无敌人时取 0。
    let dir = 0;
    if (st.nearestEnemyX != null && st.nearestDist >= 0) {
      const a = Math.atan2(st.nearestEnemyY - st.y, st.nearestEnemyX - st.x);
      dir = ((Math.floor(((a + Math.PI) / TAU) * 8) % 8) + 8) % 8;
    }

    // 最近敌人距离（3 档）：<180 近 / <420 中 / 其余远。无敌人视为"远"。
    let dist = 2;
    if (st.nearestDist >= 0) {
      if (st.nearestDist < 180) dist = 0;
      else if (st.nearestDist < 420) dist = 1;
    }

    // 附近敌人数（150px 内，3 档：0 / 1 / 2+）
    const near = Math.min(2, st.nearEnemies | 0);

    // 血量（4 档）：≥75% / 50-75% / 25-50% / <25%
    const hpRatio = st.hp / Math.max(1, st.maxHp);
    const hp = Math.max(0, Math.min(3, Math.floor(hpRatio * 4)));

    // 有无 Boss（2 档）
    const boss = st.bossAlive ? 1 : 0;

    return ((((dir * 3 + dist) * 3 + near) * 4 + hp) * 2 + boss);
  },

  /* ---- ε-贪心选动作；同时记住 (s, a) 供 update 使用 ---- */
  chooseAction(state) {
    const s = this.discretize(state);
    this._lastS = s;
    if (Math.random() < this.eps) {
      this._lastA = (Math.random() * this.N_ACTION) | 0;
    } else {
      this._lastA = this.bestAction(s);
    }
    return this._lastA;
  },

  bestAction(s) {
    const off = s * this.N_ACTION;
    let best = 0, bestQ = this.q[off];
    for (let a = 1; a < this.N_ACTION; a++) {
      const qv = this.q[off + a];
      if (qv > bestQ) { bestQ = qv; best = a; }
    }
    return best;
  },

  /* 把动作变成外部控制器的返回值 */
  applyAction(a, state) {
    const mv = RL_ACTIONS[a];
    if (mv.dash) {
      // 冲刺冷却时退化为朝上次方向移动（不消耗冲刺）
      return {
        x: this._lastDir.x, y: this._lastDir.y,
        dash: !(state && state.dashCd > 0),
      };
    }
    this._lastDir = { x: mv.x, y: mv.y };
    return { x: mv.x, y: mv.y, dash: false };
  },

  /* ---- Q-Learning 更新：Q(s,a) += α(r + γ·maxQ(s') - Q(s,a)) ---- */
  update(nextState, reward, done) {
    const s = this._lastS, a = this._lastA;
    if (s < 0 || !this.q) return;
    let target;
    if (done) {
      target = reward;          // 终止状态：无未来收益
    } else {
      const ns = this.discretize(nextState);
      target = reward + this.gamma * this.q[ns * this.N_ACTION + this.bestAction(ns)];
    }
    const i = s * this.N_ACTION + a;
    this.q[i] += this.alpha * (target - this.q[i]);
  },

  /* ---- 奖励（v2 · dodge 导向）：对比上一帧原始快照与当前帧，推算出这一帧发生了什么 ----
   * 目标：学会走位/躲避。存活权重更重、贴脸惩罚、受伤惩罚更重、死亡重罚。
   * 项目 C 与项目 D 共用同一奖励，保证公平对比。 */
  reward(cur, prev, done) {
    if (done) return -80;                          // 死亡重罚
    let r = 0.03;                                  // 存活正奖励（每帧）
    if (prev) {
      const kills = cur.kills - prev.kills;
      const lvl = cur.level - prev.level;
      const hpLoss = prev.hp - cur.hp;
      if (kills > 0) r += kills * 1.0;             // 击杀正奖励
      if (lvl > 0) r += lvl * 2.0;                 // 升级正奖励
      if (hpLoss > 0) r -= hpLoss * 1.5;           // 受伤负奖励（更重）
    }
    // 贴脸惩罚：离最近敌人 < 80px 每帧扣分，给 AI 即时的"躲开"信号
    if (cur.nearestDist >= 0 && cur.nearestDist < 80) {
      r -= 0.15;
    }
    return r;
  },

  /* ---- 序列化：保存 / 加载 Q 表 ---- */
  toJSON() {
    return {
      version: 1,
      alpha: this.alpha,
      gamma: this.gamma,
      eps: this.eps,
      nState: this.N_STATE,
      nAction: this.N_ACTION,
      q: Array.from(this.q || []),
    };
  },

  fromJSON(obj) {
    if (!obj || !obj.q) return false;
    if (obj.nState !== this.N_STATE || obj.nAction !== this.N_ACTION) return false;
    this.q = Float64Array.from(obj.q);
    if (typeof obj.alpha === 'number') this.alpha = obj.alpha;
    if (typeof obj.gamma === 'number') this.gamma = obj.gamma;
    if (typeof obj.eps === 'number') this.eps = obj.eps;
    return true;
  },
};

/* 浏览器观看模式用的控制器工厂：每隔 decideEvery 帧决策一次，其余帧保持动作 */
function makeRLController(agent, decideEvery = 4) {
  let count = 0, action = 0;
  return function () {
    if (count % decideEvery === 0) {
      const st = Game.getState();
      if (st) {
        action = agent.chooseAction(st);
        return agent.applyAction(action, st);
      }
    }
    count++;
    return agent.applyAction(action, Game.getState());
  };
}
