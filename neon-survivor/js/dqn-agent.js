'use strict';
/* ============ DQN Agent：神经网络版 Q-Learning（项目 D） ============
 *
 * 相比项目 C 的 Q 表，三个核心升级（README 3.3 所述）：
 *   1. 连续状态输入：不用离散化，直接喂归一化的特征向量
 *   2. 经验回放 (Experience Replay)：随机采样打破时序相关性
 *   3. 目标网络 (Target Network)：定期同步，防止训练震荡
 *
 * 网络是一个纯 JS 实现的小型 MLP（12 → 48 → 24 → 9），手写前向/反向传播 + Adam，
 * 不依赖 TensorFlow，可在无头沙箱和浏览器中运行。
 */

/* ---- 两层隐藏层的 MLP（Dueling）：前向 + 反向传播 + Adam ----
 * 输出层 = 1 个状态价值 V + nAction 个优势 A，Q(a) = V + A(a) - mean(A)。
 * Dueling 架构能显著降低动作值估计的噪声，抑制"策略坍缩"（永远朝一个方向走）。 */
function DQNNet(layers, nAction) {
  this.layers = layers;
  this.nAction = nAction || 9;
  this.nLayers = layers.length - 1;
  this.W = []; this.b = [];
  for (let i = 0; i < this.nLayers; i++) {
    const inDim = layers[i], outDim = layers[i + 1];
    const scale = Math.sqrt(2 / inDim);          // He 初始化
    const W = new Float64Array(inDim * outDim);
    for (let j = 0; j < W.length; j++) W[j] = (Math.random() * 2 - 1) * scale;
    this.W.push(W);
    this.b.push(new Float64Array(outDim));
  }
  this._resetAdam();
}

DQNNet.prototype._resetAdam = function () {
  this.mW = []; this.vW = []; this.mb = []; this.vb = [];
  for (let i = 0; i < this.W.length; i++) {
    this.mW.push(new Float64Array(this.W[i].length));
    this.vW.push(new Float64Array(this.W[i].length));
    this.mb.push(new Float64Array(this.b[i].length));
    this.vb.push(new Float64Array(this.b[i].length));
  }
  this.t = 0;
};

/* 前向：单样本，保存激活供反向传播用 */
DQNNet.prototype.forward = function (x) {
  this.a = [x];        // 每层激活（a[0]=输入）
  this.z = [];         // 每层加权和（z[i] 对应第 i 个隐藏/输出层）
  let cur = x;
  for (let i = 0; i < this.nLayers; i++) {
    const W = this.W[i], b = this.b[i];
    const nIn = this.layers[i], nOut = this.layers[i + 1];
    const z = new Float64Array(nOut);
    for (let o = 0; o < nOut; o++) {
      let s = b[o];
      const off = o * nIn;
      for (let k = 0; k < nIn; k++) s += W[off + k] * cur[k];
      z[o] = s;
    }
    this.z.push(z);
    const last = i === this.nLayers - 1;
    let act;
    if (last) {
      // Dueling：Q(a) = V + A(a) - mean(A)
      act = new Float64Array(this.nAction);
      let meanA = 0;
      for (let a = 0; a < this.nAction; a++) meanA += z[1 + a];
      meanA /= this.nAction;
      for (let a = 0; a < this.nAction; a++) act[a] = z[0] + z[1 + a] - meanA;
    } else {
      act = new Float64Array(nOut);
      for (let o = 0; o < nOut; o++) act[o] = z[o] > 0 ? z[o] : 0;   // ReLU
    }
    this.a.push(act);
    cur = act;
  }
  return cur;
};

/* 反向传播 + 累积梯度（小批量后统一 Adam 更新）。
 * samples: [{x, action, target}]，loss = (Q(s,a) - target)²，只回传选中动作的梯度。 */
DQNNet.prototype.trainBatch = function (samples, lr) {
  const gW = [], gb = [];
  for (let i = 0; i < this.nLayers; i++) {
    gW.push(new Float64Array(this.W[i].length));
    gb.push(new Float64Array(this.b[i].length));
  }

  for (let s = 0; s < samples.length; s++) {
    const smp = samples[s];
    const out = this.forward(smp.x);
    // 输出层误差：dL/dQ = 2*(Q-target)（除以批量大小在最后统一做）
    const gOut = new Float64Array(this.layers[this.nLayers]);
    gOut[smp.action] = 2 * (out[smp.action] - smp.target);

    // Dueling 输出层：把 dL/dQ(a) 变换成 dL/d[V, A0..A8]
    let g;
    {
      const nA = this.nAction;
      g = new Float64Array(nA + 1);
      let sumG = 0;
      for (let a = 0; a < nA; a++) sumG += gOut[a];
      g[0] = sumG;                                   // dV
      const meanG = sumG / nA;
      for (let a = 0; a < nA; a++) g[1 + a] = gOut[a] - meanG;   // dA(a)
    }

    // 逐层回传
    for (let i = this.nLayers - 1; i >= 0; i--) {
      const W = this.W[i], nIn = this.layers[i], nOut = this.layers[i + 1];
      const aPrev = this.a[i];
      for (let o = 0; o < nOut; o++) {
        const go = g[o];
        if (go === 0) continue;
        gb[i][o] += go;
        const off = o * nIn;
        for (let k = 0; k < nIn; k++) gW[i][off + k] += go * aPrev[k];
      }
      if (i > 0) {
        const zPrev = this.z[i - 1];
        const gNext = new Float64Array(nIn);
        for (let k = 0; k < nIn; k++) {
          if (zPrev[k] <= 0) continue;   // ReLU 导数
          let sum = 0;
          for (let o = 0; o < nOut; o++) sum += g[o] * W[o * nIn + k];
          gNext[k] = sum;
        }
        g = gNext;
      }
    }
  }

  // Adam 更新
  this.t++;
  const b1 = 0.9, b2 = 0.999, eps = 1e-8;
  const m1 = 1 - Math.pow(b1, this.t), m2 = 1 - Math.pow(b2, this.t);
  for (let i = 0; i < this.nLayers; i++) {
    const W = this.W[i], b = this.b[i];
    const mW = this.mW[i], vW = this.vW[i], mb = this.mb[i], vb = this.vb[i];
    const invN = 1 / samples.length;
    for (let j = 0; j < W.length; j++) {
      const gg = gW[i][j] * invN;
      mW[j] = b1 * mW[j] + (1 - b1) * gg;
      vW[j] = b2 * vW[j] + (1 - b2) * gg * gg;
      W[j] -= lr * (mW[j] / m1) / (Math.sqrt(vW[j] / m2) + eps);
    }
    for (let j = 0; j < b.length; j++) {
      const gg = gb[i][j] * invN;
      mb[j] = b1 * mb[j] + (1 - b1) * gg;
      vb[j] = b2 * vb[j] + (1 - b2) * gg * gg;
      b[j] -= lr * (mb[j] / m1) / (Math.sqrt(vb[j] / m2) + eps);
    }
  }
};

DQNNet.prototype.copyFrom = function (src) {
  for (let i = 0; i < this.W.length; i++) {
    this.W[i].set(src.W[i]);
    this.b[i].set(src.b[i]);
  }
  this._resetAdam();
};

/* ---- DQN Agent ---- */
const DQNAgent = {
  /* 超参数 */
  lr: 0.001,
  gamma: 0.92,          // 与项目 C 保持一致（每步约 1/20 秒）
  eps: 1.0,
  epsEnd: 0.05,
  N_ACTION: 9,
  bufferSize: 20000,
  warmup: 1000,         // 回放缓冲预热步数（此前只探索不训练）
  batchSize: 32,
  targetSync: 250,      // 每训练 N 步同步一次目标网络
  rewardScale: 0.01,    // 奖励缩放，避免梯度/目标值过大
  nStep: 8,             // n 步回报：每 8 次决策结算一次，改善信用分配
  LAYERS: [15, 64, 32, 10],   // Dueling 输出：1(V) + 9(A)

  net: null,            // 在线网络
  targetNet: null,      // 目标网络
  replay: null,
  replayIdx: 0,
  replaySize: 0,
  steps: 0,
  _buf: [],             // n 步过渡缓冲（决策粒度）
  _lastX: null,
  _lastA: 0,
  _lastDir: { x: 0, y: -1 },

  init() {
    this.net = new DQNNet(this.LAYERS, this.N_ACTION);
    this.targetNet = new DQNNet(this.LAYERS, this.N_ACTION);
    this.targetNet.copyFrom(this.net);
    this.replay = new Array(this.bufferSize);
    this.replayIdx = 0; this.replaySize = 0; this.steps = 0;
    this._buf = [];
    this._lastDir = { x: 0, y: -1 };
  },

  resetEpisode() {
    this._lastX = null;
    this._lastDir = { x: 0, y: -1 };
    this._buf = [];
  },

  /* 归一化连续特征：15 维（含敌方子弹威胁） */
  encodeState(st) {
    if (!st) return null;
    const has = st.nearestDist >= 0 && st.nearestEnemyX != null;
    const a = has ? Math.atan2(st.nearestEnemyY - st.y, st.nearestEnemyX - st.x) : 0;

    // 最近敌方子弹：距离 + 方向（DNN 独有的高维特征优势）
    const eb = (typeof ebullets !== 'undefined') ? ebullets : [];
    let bd = 1, bc = 0, bs = 0, bestD2 = Infinity;
    for (let i = 0; i < eb.length; i++) {
      const b = eb[i];
      const dx = b.x - st.x, dy = b.y - st.y;
      const d2 = dx * dx + dy * dy;
      if (d2 < bestD2) {
        bestD2 = d2;
        const d = Math.sqrt(d2) || 1;
        bd = Math.min(1, d / 600);
        bc = dx / d;
        bs = dy / d;
      }
    }

    return [
      st.hp / Math.max(1, st.maxHp),                // 血量比例
      has ? Math.min(1, st.nearestDist / 800) : 1,  // 最近敌人距离（归一化，无敌人=1）
      Math.cos(a),                                  // 最近敌人方向 cos
      Math.sin(a),                                  // 最近敌人方向 sin
      Math.min(1, st.nearEnemies / 5),              // 150px 内敌人数
      Math.min(1, st.midEnemies / 12),              // 400px 内敌人数
      Math.min(1, st.totalEnemies / 30),            // 总敌人数
      Math.min(1, st.wave / 8),                     // 波次
      st.bossAlive ? 1 : 0,                         // 有无 Boss
      Math.min(1, st.dashCd / 2.2),                 // 冲刺冷却
      st.iTime > 0 ? 1 : 0,                         // 无敌帧
      Math.min(1, st.weaponCount / 6),              // 武器数量
      bd,                                           // 最近敌方子弹距离
      bc,                                           // 最近敌方子弹方向 cos
      bs,                                           // 最近敌方子弹方向 sin
    ];
  },

  /* ε-贪心选动作 */
  chooseAction(state) {
    const x = this.encodeState(state);
    this._lastX = x;
    if (Math.random() < this.eps) {
      this._lastA = (Math.random() * this.N_ACTION) | 0;
    } else {
      const out = this.net.forward(x);
      let best = 0;
      for (let a = 1; a < this.N_ACTION; a++) if (out[a] > out[best]) best = a;
      this._lastA = best;
    }
    return this._lastA;
  },

  applyAction(a, state) {
    const mv = RL_ACTIONS[a];   // 动作定义复用项目 C（八方向 + 冲刺）
    if (mv.dash) {
      return {
        x: this._lastDir.x, y: this._lastDir.y,
        dash: !(state && state.dashCd > 0),
      };
    }
    this._lastDir = { x: mv.x, y: mv.y };
    return { x: mv.x, y: mv.y, dash: false };
  },

  /* 存经验 + 训练一步（与 RLAgent.update 用法对齐）。
   * 不做单步 TD，而是攒 n 步转移后用 n 步回报结算，并用 Double DQN 算引导值。 */
  update(nextState, reward, done) {
    if (this._lastX == null) return;
    this._buf.push({
      s: this._lastX, a: this._lastA,
      r: reward * this.rewardScale,
      done,
    });
    while (this._buf.length > this.nStep) this._finalizeOldest();
    if (done) {
      while (this._buf.length > 0) this._finalizeOldest();
    }
  },

  /* 结算最老的转移：n 步回报 + Double DQN 引导 */
  _finalizeOldest() {
    const buf = this._buf;
    const t = buf[0];
    if (t.done) {
      this._remember(t.s, t.a, t.r);   // 终止转移：目标=自身奖励
      buf.shift();
      return;
    }
    const n = Math.min(this.nStep, buf.length - 1);
    let g = 0, gp = 1;
    for (let j = 0; j < n; j++) {
      g += gp * buf[j].r;
      if (buf[j + 1].done) {           // 路径中途终止 → 截断，不再引导
        this._remember(t.s, t.a, g);
        buf.shift();
        return;
      }
      gp *= this.gamma;
    }
    // 正常：G = Σγ^i r_i + γ^n · Q_target(s_n, argmax_a Q_online(s_n, a))
    const sN = buf[n].s;
    const qOnline = this.net.forward(sN);
    let best = 0;
    for (let a = 1; a < this.N_ACTION; a++) if (qOnline[a] > qOnline[best]) best = a;
    const mx = this.targetNet.forward(sN)[best];
    this._remember(t.s, t.a, g + gp * mx);
    buf.shift();
  },

  /* 存入回放缓冲并采样训练 */
  _remember(s, a, target) {
    this.replay[this.replayIdx] = { s, a, target };
    this.replayIdx = (this.replayIdx + 1) % this.bufferSize;
    this.replaySize = Math.min(this.replaySize + 1, this.bufferSize);
    if (this.replaySize < this.warmup) return;
    const batch = [];
    for (let i = 0; i < this.batchSize; i++) {
      batch.push(this.replay[(Math.random() * this.replaySize) | 0]);
    }
    const samples = batch.map(e => ({ x: e.s, action: e.a, target: e.target }));
    this.net.trainBatch(samples, this.lr);
    this.steps++;
    if (this.steps % this.targetSync === 0) this.targetNet.copyFrom(this.net);
  },

  toJSON() {
    return {
      version: 1,
      layers: this.LAYERS,
      gamma: this.gamma,
      steps: this.steps,
      W: this.net.W.map(w => Array.from(w)),
      b: this.net.b.map(w => Array.from(w)),
    };
  },

  fromJSON(obj) {
    if (!obj || !obj.W) return false;
    if (obj.layers.join() !== this.LAYERS.join()) return false;
    this.net = new DQNNet(this.LAYERS, this.N_ACTION);
    for (let i = 0; i < this.net.W.length; i++) {
      this.net.W[i] = Float64Array.from(obj.W[i]);
      this.net.b[i] = Float64Array.from(obj.b[i]);
    }
    this.targetNet = new DQNNet(this.LAYERS, this.N_ACTION);
    this.targetNet.copyFrom(this.net);
    if (typeof obj.steps === 'number') this.steps = obj.steps;
    return true;
  },
};

/* 浏览器观看模式用的控制器工厂（与 makeRLController 同构） */
function makeDQNController(agent, decideEvery = 4) {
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
