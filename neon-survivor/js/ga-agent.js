'use strict';
/* ============ GAAgent：遗传算法智能体 ============
 *
 * 思路（替换“单智能体 DQN 黑盒训练”，改成种群进化，天然可可视化）：
 *   - 每个个体 = 一个小 MLP（23 → 48 → 24 → 9），基因组就是全部权重/偏置；
 *   - 观察空间 23 维（v3，2026-07-31）：
 *       前 12 维 = 玩家/敌人/武器全局状态（同 DQN）；
 *       13-17 = 敌方子弹威胁（预判弹道：最近接近距离/飞行方向/剩余时间/威胁数）；
 *       18-21 = 经验宝石（最近距离/方向/附近数量）；
 *       22-23 = 世界边缘距离（0=贴边 1=中心）。
 *     v1/v2 的 15 维模型与 23 维特征不兼容，fromJSON 会拒绝加载（需重新训练）。
 *   - 适应度 = 该个体在固定种子的游戏里拿到的分数（train_ga.js 计算）；
 *   - 每一代：精英保留 + 锦标赛选择 + 均匀交叉 + 高斯变异；
 *   - 服务两个环境：Node VM 无头训练（train_ga.js）与浏览器 ?ga=1 观看。
 */

/* 9 个动作：0-7 八方向移动，8 沿上次移动方向冲刺（与 RL_ACTIONS 一致） */
const GA_ACTIONS = [
  { x: 1, y: 0 }, { x: Math.SQRT1_2, y: Math.SQRT1_2 }, { x: 0, y: 1 },
  { x: -Math.SQRT1_2, y: Math.SQRT1_2 }, { x: -1, y: 0 },
  { x: -Math.SQRT1_2, y: -Math.SQRT1_2 }, { x: 0, y: -1 },
  { x: Math.SQRT1_2, y: -Math.SQRT1_2 },
  { x: 0, y: 0, dash: true },
];

/* ---- 小型 MLP（ReLU 隐藏层，线性输出 9 个动作分）---- */
const GA_LAYERS = [23, 48, 24, 9];   // v3 观察空间 23 维（train_ga.js 也读这个常量）
function GANet(layers) {
  this.layers = layers || GA_LAYERS;
  this.W = [];
  this.b = [];
  this._init();
}

GANet.prototype._init = function (rnd) {
  const r = rnd || Math.random;
  this.W = [];
  this.b = [];
  for (let i = 0; i < this.layers.length - 1; i++) {
    const nIn = this.layers[i], nOut = this.layers[i + 1];
    const scale = Math.sqrt(2 / nIn);          // He 初始化
    const W = new Float64Array(nIn * nOut);
    for (let j = 0; j < W.length; j++) W[j] = (r() * 2 - 1) * scale;
    this.W.push(W);
    this.b.push(new Float64Array(nOut));
  }
};

GANet.prototype.forward = function (x) {
  let cur = x;
  const last = this.W.length - 1;
  for (let i = 0; i < this.W.length; i++) {
    const W = this.W[i], b = this.b[i];
    const nIn = this.layers[i], nOut = this.layers[i + 1];
    const z = new Float64Array(nOut);
    for (let o = 0; o < nOut; o++) {
      let s = b[o];
      const off = o * nIn;
      for (let k = 0; k < nIn; k++) s += W[off + k] * cur[k];
      z[o] = (i === last) ? s : (s > 0 ? s : 0);   // 最后一层线性，其余 ReLU
    }
    cur = z;
  }
  return cur;
};

GANet.prototype.copyFrom = function (src) {
  for (let i = 0; i < this.W.length; i++) {
    this.W[i].set(src.W[i]);
    this.b[i].set(src.b[i]);
  }
};

/* 均匀交叉：逐权重从父 A / 父 B 中取 */
GANet.prototype.crossover = function (a, b, rnd) {
  const r = rnd || Math.random;
  for (let i = 0; i < this.W.length; i++) {
    const A = a.W[i], B = b.W[i], W = this.W[i], bb = this.b[i];
    for (let j = 0; j < W.length; j++) W[j] = r() < 0.5 ? A[j] : B[j];
    for (let j = 0; j < bb.length; j++) bb[j] = r() < 0.5 ? a.b[i][j] : b.b[i][j];
  }
};

/* 高斯变异：每个权重加 N(0, sigma)，Box-Muller 生成。
 * v3.1 相对变异：扰动幅度 ∝ 权重自身量级（σ·(|w|+0.03)）。
 * 原来用绝对 σ：He 初始化权重量级 ≈ 0.37，σ0=0.25 意味着每代给全部 ~2200 个
 * 权重整体加上 ~2/3 个量级的噪声——孩子被“打回随机网”，后代质量无法从父母
 * 继承，这就是平均线不涨、冠军线卡死的结构性原因。 */
GANet.prototype.mutate = function (sigma, rnd) {
  const r = rnd || Math.random;
  for (let i = 0; i < this.W.length; i++) {
    const W = this.W[i], b = this.b[i];
    for (let j = 0; j < W.length; j++) W[j] += _gauss(r) * sigma * (Math.abs(W[j]) + 0.03);
    for (let j = 0; j < b.length; j++) b[j] += _gauss(r) * sigma * (Math.abs(b[j]) + 0.03);
  }
};

function _gauss(r) {
  let u = 0, v = 0;
  while (u === 0) u = r();
  while (v === 0) v = r();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(TAU2 * v);
}
const TAU2 = Math.PI * 2;

/* ---- 升级决策网络 ----
 * 输入 13 维：3 张卡 × [类型/4, key 索引/13, 等级/5] + 4 维全局状态
 * （武器数/5、血量比、波次/8、等级/20）→ 输出 3 分，argmax 即选中卡。
 * 与移动网络一起被 GA 进化（个体 = { net, upNet }）。
 * 老模型文件无 up 字段 → upNet 保持随机 ≈ 随机选卡，兼容不破坏。 */
const UP_KEYS = ['blaster', 'orbs', 'nova', 'missile', 'laser',
  'pdmg', 'prate', 'pspd', 'php', 'pregen', 'pmag', 'pxp', 'pcrit'];
const UP_LAYERS = [13, 16, 16, 3];

/* ---- 策略包装：状态特征 → 动作 ---- */
const GAAgent = {
  net: null,
  upNet: null,          // 升级策略网络（个体的一部分，随进化一起优化）
  nAction: GA_ACTIONS.length,
  _lastDir: { x: 0, y: -1 },

  init() {
    this.net = new GANet();
    this.upNet = new GANet(UP_LAYERS);
    this._lastDir = { x: 0, y: -1 };
  },

  setNet(net) {
    if (net && net.forward) { this.net = net; return; }   // 已是 GANet 实例
    this.init();
    if (net && net.W) this.fromJSON(net);                 // 普通 JSON 基因组
  },

  setUpNet(net) {
    if (net && net.forward) { this.upNet = net; return; }
    this.upNet = new GANet(UP_LAYERS);
    if (net && net.W) {
      for (let i = 0; i < this.upNet.W.length; i++) {
        this.upNet.W[i] = Float64Array.from(net.W[i]);
        this.upNet.b[i] = Float64Array.from(net.b[i]);
      }
    }
  },

  resetEpisode() {
    this._lastDir = { x: 0, y: -1 };
  },

  /* 23 维归一化连续特征（v3）：12 全局 + 5 子弹威胁 + 4 宝石 + 2 世界边缘 */
  encodeState(st) {
    if (!st) return null;
    const has = st.nearestDist >= 0 && st.nearestEnemyX != null;
    const a = has ? Math.atan2(st.nearestEnemyY - st.y, st.nearestEnemyX - st.x) : 0;

    /* 敌方子弹威胁（关键：含速度，预判弹道，而不是只看当前位置）。
     * 对每颗子弹算最近接近时间 tca 与最近距离 dca；只关心 1.5s 内会靠过来的。
     * 选出“轨迹最贴身”的一颗（dca 最小）：输出接近距离 / 飞行方向 / 剩余时间，
     * 外加 1.5s 内轨迹经过玩家 140px 内的子弹总数（弹幕墙密度）。
     * 没有会靠近的子弹时退化为最近的子弹位置（bt=1 表示无紧迫威胁）。 */
    let bd = 1, bc = 0, bs = 0, bt = 1, bn = 0, bestDca = Infinity;
    const eb = (typeof ebullets !== 'undefined') ? ebullets : [];
    for (let i = 0; i < eb.length; i++) {
      const b = eb[i];
      const dx = b.x - st.x, dy = b.y - st.y;
      const vx = b.vx, vy = b.vy;
      const sp2 = vx * vx + vy * vy;
      let tca, dca;
      if (sp2 > 1) {
        const t = -(dx * vx + dy * vy) / sp2;       // 最近接近时间（s）
        tca = t;
        const ix = dx + vx * t, iy = dy + vy * t;   // 最近接近时的相对位置
        dca = Math.sqrt(ix * ix + iy * iy);
      } else {
        tca = 1e9;
        dca = Math.sqrt(dx * dx + dy * dy);
      }
      if (tca >= 0 && tca < 1.5) {
        if (dca < 140) bn++;
        if (dca < bestDca) {
          bestDca = dca;
          bd = Math.min(1, dca / 300);
          bt = Math.min(1, tca / 1.2);
          const sp = Math.sqrt(sp2) || 1;
          bc = vx / sp; bs = vy / sp;   // 飞行方向（学会朝垂直方向躲）
        }
      }
    }
    if (bestDca === Infinity) {
      let bestD2 = Infinity;
      for (let i = 0; i < eb.length; i++) {
        const b = eb[i];
        const dx = b.x - st.x, dy = b.y - st.y;
        const d2 = dx * dx + dy * dy;
        if (d2 < bestD2) {
          bestD2 = d2;
          const d = Math.sqrt(d2) || 1;
          bd = Math.min(1, d / 600);
          bc = dx / d; bs = dy / d;
        }
      }
    }

    /* 经验宝石：最近宝石的距离/方向 + 320px 内宝石数。
     * 磁铁半径只有 95px，不主动走近就永远吸不到——这是“会去捡经验”的输入前提。 */
    let gd = 1, gcx = 0, gcy = 0, gn = 0, bestG2 = Infinity;
    const gs = (typeof gems !== 'undefined') ? gems : [];
    for (let i = 0; i < gs.length; i++) {
      const g = gs[i];
      const dx = g.x - st.x, dy = g.y - st.y;
      const d2 = dx * dx + dy * dy;
      if (d2 < 320 * 320) gn++;
      if (d2 < bestG2) {
        bestG2 = d2;
        const d = Math.sqrt(d2) || 1;
        gd = Math.min(1, d / 600);
        gcx = dx / d; gcy = dy / d;
      }
    }

    /* 世界边缘距离（0=贴边 1=中心）：贴边时敌人/子弹只能从半个平面来，
     * 且“附近敌人数”被世界边界截断——不给这个信息，网络只会觉得边缘“安全”。 */
    const ex = Math.max(0, Math.min(1,
      Math.min(st.x - 18, World.W - 18 - st.x) / (World.W / 2)));
    const ey = Math.max(0, Math.min(1,
      Math.min(st.y - 18, World.H - 18 - st.y) / (World.H / 2)));

    return [
      st.hp / Math.max(1, st.maxHp),
      has ? Math.min(1, st.nearestDist / 800) : 1,
      Math.cos(a),
      Math.sin(a),
      Math.min(1, st.nearEnemies / 5),
      Math.min(1, st.midEnemies / 12),
      Math.min(1, st.totalEnemies / 30),
      Math.min(1, st.wave / 8),
      st.bossAlive ? 1 : 0,
      Math.min(1, st.dashCd / 2.2),
      st.iTime > 0 ? 1 : 0,
      Math.min(1, st.weaponCount / 6),
      bd, bc, bs, bt, Math.min(1, bn / 6),
      gd, gcx, gcy, Math.min(1, gn / 8),
      ex, ey,
    ];
  },

  chooseAction(state) {
    const x = this.encodeState(state);
    const out = this.net.forward(x);
    let best = 0;
    for (let a = 1; a < this.nAction; a++) if (out[a] > out[best]) best = a;
    return best;
  },

  applyAction(a, state) {
    const mv = GA_ACTIONS[a];
    if (mv.dash) {
      return {
        x: this._lastDir.x, y: this._lastDir.y,
        dash: !(state && state.dashCd > 0),
      };
    }
    this._lastDir = { x: mv.x, y: mv.y };
    return { x: mv.x, y: mv.y, dash: false };
  },

  /* 升级三选一的特征编码：3 卡 × 3 维 + 4 维全局状态 */
  encodeUpgrades(opts, st) {
    const vec = [];
    for (const o of opts.slice(0, 3)) {
      let kind = 4;                       // heal
      if (o.kind === 'wnew') kind = 1;
      else if (o.kind === 'wup') kind = 2;
      else if (o.kind === 'p') kind = 3;
      let keyIdx = 0, lv = 0;
      const ki = UP_KEYS.indexOf(o.key);
      if (ki >= 0) keyIdx = ki + 1;
      if (o.kind === 'wup') { const w = WeaponSys.get(o.key); lv = w ? w.lv : 0; }
      else if (o.kind === 'p') lv = player.passives[o.key] || 0;
      else if (o.kind === 'wnew') lv = 1;
      vec.push(kind / 4, keyIdx / UP_KEYS.length, Math.min(1, lv / 5));
    }
    vec.push(
      st ? Math.min(1, st.weaponCount / 5) : 0,
      st ? Math.min(1, st.hp / Math.max(1, st.maxHp)) : 0,
      st ? Math.min(1, st.wave / 8) : 0,
      st ? Math.min(1, (st.level || 0) / 20) : 0,
    );
    return vec;
  },

  /* 升级决策：返回选中卡索引 0/1/2；无升级网络或卡片缺失 → -1（调用方回退随机） */
  pickLevelUp(state) {
    const opts = UI._curOpts;
    if (!this.upNet || !opts || opts.length !== 3) return -1;
    const out = this.upNet.forward(this.encodeUpgrades(opts, state));
    let best = 0;
    for (let i = 1; i < out.length; i++) if (out[i] > out[best]) best = i;
    return best;
  },

  toJSON() {
    const base = {
      version: 1,
      layers: this.net.layers,
      W: this.net.W.map(w => Array.from(w)),
      b: this.net.b.map(w => Array.from(w)),
    };
    if (this.upNet) {
      base.up = {
        layers: this.upNet.layers,
        W: this.upNet.W.map(w => Array.from(w)),
        b: this.upNet.b.map(w => Array.from(w)),
      };
    }
    return base;
  },

  fromJSON(obj) {
    if (!obj || !obj.W) return false;
    if (obj.layers.join() !== this.net.layers.join()) {
      console.warn('[GAAgent] 模型维度不兼容：文件 ' + obj.layers.join('×') +
        ' ≠ 当前 ' + this.net.layers.join('×') + '，需重新训练（观察空间 v3 为 23 维）');
      return false;
    }
    for (let i = 0; i < this.net.W.length; i++) {
      this.net.W[i] = Float64Array.from(obj.W[i]);
      this.net.b[i] = Float64Array.from(obj.b[i]);
    }
    // 升级策略网络（老模型无 up 字段 → 保持默认随机网络，行为 ≈ 随机选卡）
    if (obj.up && obj.up.W && obj.up.layers.join() === UP_LAYERS.join()) {
      this.upNet = new GANet(UP_LAYERS);
      for (let i = 0; i < this.upNet.W.length; i++) {
        this.upNet.W[i] = Float64Array.from(obj.up.W[i]);
        this.upNet.b[i] = Float64Array.from(obj.up.b[i]);
      }
    }
    return true;
  },
};

/* 浏览器观看模式用的控制器工厂（与 makeRLController 同构） */
function makeGAController(agent, decideEvery = 4) {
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
