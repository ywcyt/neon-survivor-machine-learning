'use strict';
/*
 * 无头 DQN 训练器（项目 D）
 *
 * 完全复用项目 C 的沙箱与奖励设计（RLAgent.reward），把 Q 表换成神经网络：
 *   - 12 维归一化连续特征（血量/最近敌人距离与方向/密度/波次/Boss/冲刺/武器）
 *   - 经验回放 + 目标网络 + Adam（纯 JS 实现，见 js/dqn-agent.js）
 *   - 训练完成后用同一批随机种子做三方评估：随机基线 / Q 表(项目C) / DQN
 *
 * 用法：
 *   node train_dqn.js [训练局数] [评估局数] [随机种子] [snapshots]
 *   例：node train_dqn.js 600 30 42
 *   末位参数写 snapshots（或环境变量 LIVE=snapshots）时，同时录制游戏快照，
 *   供实时仪表盘播放"AI 打游戏"的迷你视窗（默认只记事件，体积小）。
 *
 * 输出：
 *   outputs/dqn_training_curve.csv  训练曲线
 *   outputs/dqn_eval.csv            三方评估对比
 *   outputs/live/dqn-*.jsonl        实时事件/快照流（配合 node live_dashboard.js 浏览器直播）
 *   data/dqn_weights.json           训练好的网络权重
 *   neon-survivor/js/dqn-weights-data.js  权重副本（浏览器 ?dqn=1 加载）
 */
const fs = require('fs');
const path = require('path');
const vm = require('vm');
const Live = require('./live');

const ROOT = __dirname;
const JS_DIR = path.join(ROOT, 'neon-survivor', 'js');
const DATA_DIR = path.join(ROOT, 'data');
const OUT_DIR = path.join(ROOT, 'outputs');

const TRAIN_EPISODES = parseInt(process.argv[2] || '600', 10);
const EVAL_EPISODES = parseInt(process.argv[3] || '30', 10);
const SEED = parseInt(process.argv[4] || '20260731', 10);
const SNAPSHOTS = process.argv[5] === 'snapshots' || process.env.LIVE === 'snapshots';

const MAX_FRAMES = 54000;
const SAVE_EVERY = 50;

/* ---- 实时可视化：当前局上下文（phase: train | check | eval） ---- */
let livePhase = 'train', liveEp = 0;

/* 超参数（可用环境变量覆盖，便于调参） */
const HYP = {
  decideEvery: parseInt(process.env.DQN_DECIDE || '4', 10),      // 每 4 帧决策一次（与项目 C 一致）
  gamma: parseFloat(process.env.DQN_GAMMA || '0.95'),
  batch: parseInt(process.env.DQN_BATCH || '32', 10),
  targetSync: parseInt(process.env.DQN_SYNC || '150', 10),
  warmup: parseInt(process.env.DQN_WARMUP || '512', 10),
  lr: parseFloat(process.env.DQN_LR || '0.0008'),
  rewardScale: parseFloat(process.env.DQN_SCALE || '0.05'),
  nStep: parseInt(process.env.DQN_NSTEP || '8', 10),
  buffer: parseInt(process.env.DQN_BUFFER || '10000', 10),
  edecay: parseInt(process.env.DQN_EDECAY || '200', 10),        // ε 用多少局衰减到 0.05
  checkEvery: parseInt(process.env.DQN_CHECK || '50', 10),      // 训练中评估间隔（局）
  checkGames: parseInt(process.env.DQN_CHECKGAMES || '10', 10), // 每次评估几局
};

/* ---- 可复现随机数（mulberry32）---- */
function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0;
    a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/* ---- DOM / 浏览器 API 打桩 ---- */
function makeEl() {
  return {
    style: { setProperty() {} },
    classList: { add() {}, remove() {}, toggle() {} },
    textContent: '',
    innerHTML: '',
    offsetWidth: 0,
    addEventListener() {},
    appendChild() {},
    setAttribute() {},
    click() {},
    getContext() { return new Proxy({}, { get: () => () => {} }); },
  };
}

const sandbox = {
  console,
  Math: Object.create(Math),
  JSON, Object, Array, String, Number, Boolean, Set, Map, Date, Error, Promise, RegExp,
  parseInt, parseFloat, isNaN, isFinite, Infinity, NaN,
  performance: { now: () => 0 },
  requestAnimationFrame() {},
  setTimeout() {},
  clearTimeout() {},
  localStorage: { getItem: () => null, setItem() {} },
  addEventListener() {},
  document: {
    addEventListener() {},
    createElement: makeEl,
    getElementById: makeEl,
    body: { classList: { add() {}, remove() {} } },
    hidden: false,
  },
  location: { search: '' },
  navigator: {},
  Blob: class {},
  URL: { createObjectURL: () => '', revokeObjectURL() {} },
  innerWidth: 1280, innerHeight: 720, devicePixelRatio: 1,
  AudioContext: function () {},
};
sandbox.window = sandbox;
sandbox.globalThis = sandbox;

sandbox.Math.random = mulberry32(SEED);
Live.attachSandbox(sandbox);          // __live 桥（关闭时 no-op，行为不变）
vm.createContext(sandbox);

for (const f of ['utils.js', 'audio.js', 'input.js', 'particles.js', 'world.js', 'entities.js',
  'weapons.js', 'logger.js', 'ui.js', 'rl-agent.js', 'rl-qtable-data.js', 'dqn-agent.js', 'game.js']) {
  vm.runInContext(fs.readFileSync(path.join(JS_DIR, f), 'utf8'), sandbox, { filename: f });
}

vm.runInContext(`
  for (const k of Object.keys(AudioSys)) if (typeof AudioSys[k] === 'function') AudioSys[k] = function () {};
  UI.init();
  World.resize(1280, 720);
  Game.mode = 'solo';
  DQNAgent.init();
  DQNAgent.gamma = ${HYP.gamma};
  DQNAgent.batchSize = ${HYP.batch};
  DQNAgent.targetSync = ${HYP.targetSync};
  DQNAgent.warmup = ${HYP.warmup};
  DQNAgent.lr = ${HYP.lr};
  DQNAgent.rewardScale = ${HYP.rewardScale};
  DQNAgent.nStep = ${HYP.nStep};
  DQNAgent.bufferSize = ${HYP.buffer};
`, sandbox);

fs.mkdirSync(DATA_DIR, { recursive: true });
fs.mkdirSync(OUT_DIR, { recursive: true });
const liveRun = Live.init({ algo: 'dqn', args: process.argv.slice(2), snapshots: SNAPSHOTS });
console.log(`live: ${liveRun.eventsPath}${liveRun.snapPath ? ' + ' + liveRun.snapPath : ''}`);
console.log(`  → 实时仪表盘：另开终端 node live_dashboard.js，浏览器开 http://localhost:8899`);

/* ---- 一局游戏模板：mode = dqn | qtable | random；learn=true 时才更新模型 ---- */
// 快照采集：每 SNAP_EVERY 游戏秒一张，供实时仪表盘播放"AI 打游戏"
const SNAP_BLOCK = SNAPSHOTS ? `
    if (Game.time - _snapT >= ${Live.SNAP_EVERY} && _snapN < ${Live.SNAP_MAX_PER_EP}) {
      _snapT = Game.time; _snapN++;
      const _TI = { chaser: 0, darter: 1, splitter: 2, mini: 3, tank: 4, shooter: 5, boss: 6 };
      const _e = [];
      for (let i = 0; i < enemies.length && _e.length < 80; i++) {
        const en = enemies[i];
        if (en.dead) continue;
        _e.push([en.x | 0, en.y | 0, en.r, _TI[en.type] || 0, en.elite ? 1 : 0, en.boss ? 1 : 0]);
      }
      const _b = [];
      for (let i = 0; i < bullets.length && _b.length < 20; i++) {
        _b.push([bullets[i].x | 0, bullets[i].y | 0, bullets[i].vx | 0, bullets[i].vy | 0]);
      }
      const _eb = [];
      for (let i = 0; i < ebullets.length && _eb.length < 60; i++) {
        _eb.push([ebullets[i].x | 0, ebullets[i].y | 0, ebullets[i].vx | 0, ebullets[i].vy | 0, ebullets[i].r]);
      }
      __live.snap({
        f: frame, gt: +Game.time.toFixed(1), s: Game.score | 0, k: Game.kills, w: Game.wave, l: player.level,
        p: [player.x | 0, player.y | 0, Math.ceil(player.hp), player.maxHp, player.alive ? 1 : 0],
        e: _e, b: _b, eb: _eb,
        bh: Game.boss && !Game.boss.dead ? Game.boss.hp | 0 : 0,
        bm: Game.boss && !Game.boss.dead ? Game.boss.maxHp | 0 : 0,
      });
    }` : '';

function episodeScript(mode, learn) {
  let control;
  if (mode === 'dqn') {
    control = `
    Input.setExternalController(() => {
      if ((frame - 1) % ${HYP.decideEvery} === 0) {
        const st = Game.getState();
        if (st) action = DQNAgent.chooseAction(st);
      }
      return DQNAgent.applyAction(action, Game.getState());
    });`;
  } else if (mode === 'qtable') {
    control = `
    Input.setExternalController(() => {
      if ((frame - 1) % ${HYP.decideEvery} === 0) {
        const st = Game.getState();
        if (st) action = RLAgent.chooseAction(st);
      }
      return RLAgent.applyAction(action, Game.getState());
    });`;
  } else {
    control = `
    let ang = Math.random() * TAU;
    Input.setExternalController(() => {
      if (frame % 50 === 0) ang += (Math.random() - 0.5) * 3.2;
      return { x: Math.cos(ang), y: Math.sin(ang), dash: Math.random() < 0.02 };
    });`;
  }

  return `
(() => {
  let frame = 0, action = 0, totalReward = 0, stepReward = 0;
  let _snapT = -99, _snapN = 0;
  ${control}
  Game.start();
  let prev = Game.getState();
  while (frame < ${MAX_FRAMES}) {
    frame++;
    const wasPlaying = Game.state === 'playing';
    Game.update(1 / 60);
    if (Game.state === 'levelup') {
      UI.pickByIndex((Math.random() * 3) | 0);
      continue;
    }
    if (!wasPlaying) continue;
    const cur = Game.getState();
    const died = !cur.alive || cur.hp <= 0;
    const r = RLAgent.reward(cur, prev, died);
    totalReward += r;
    stepReward += r;
    if (died) {
      ${learn && mode === 'dqn' ? 'DQNAgent.update(null, stepReward, true);' : ''}
      ${learn && mode === 'qtable' ? 'RLAgent.update(null, stepReward, true);' : ''}
      break;
    }
    if ((frame - 1) % ${HYP.decideEvery} === ${HYP.decideEvery - 1}) {
      ${learn && mode === 'dqn' ? 'DQNAgent.update(cur, stepReward, false);' : ''}
      ${learn && mode === 'qtable' ? 'RLAgent.update(cur, stepReward, false);' : ''}
      stepReward = 0;
    }
    ${mode === 'dqn' ? SNAP_BLOCK : ''}
    prev = cur;
  }
  Input.clearExternalController();
  return {
    time: Game.time, wave: Game.wave, score: Game.score,
    state: Game.state, kills: Game.kills, level: player ? player.level : 0,
    reward: totalReward, frames: frame, alive: player ? player.alive : false,
  };
})()
`;
}

/* ---- 保存权重：suffix='' 常规，'.best' 最佳检查点 ---- */
function saveWeights(summary, suffix = '') {
  const payload = vm.runInContext('JSON.stringify(Object.assign(DQNAgent.toJSON(), ' + JSON.stringify(summary) + '))', sandbox);
  const name = suffix === '.best' ? 'dqn_best_weights.json' : 'dqn_weights.json';
  fs.writeFileSync(path.join(DATA_DIR, name), payload);
  fs.writeFileSync(path.join(JS_DIR, '..', name), payload);
}

/* ---- 生成浏览器权重文件（固定使用最佳检查点） ---- */
function emitBrowserWeights() {
  const payload = fs.readFileSync(path.join(DATA_DIR, 'dqn_best_weights.json'), 'utf8');
  fs.writeFileSync(path.join(JS_DIR, 'dqn-weights-data.js'),
    '// 由 train_dqn.js 自动生成：最佳检查点权重（浏览器 ?dqn=1 模式加载，勿手改）\n' +
    'const DQN_WEIGHTS_DATA = ' + payload + ';\n');
}

/* ---- 训练中快速评估（固定种子、ε=0），用于挑选最佳检查点 ---- */
function quickEval() {
  const savedEps = vm.runInContext('DQNAgent.eps', sandbox);
  vm.runInContext('DQNAgent.eps = 0;', sandbox);
  let totalScore = 0, totalTime = 0;
  for (let i = 1; i <= HYP.checkGames; i++) {
    // 种子随轮次变化，避免检查点选择过拟合固定种子
    const seed = SEED + 300000 + (vm.runInContext('DQNAgent.steps', sandbox) % 997) * 7919 + i * 104729;
    const res = runEpisode(seed, 'dqn', false);
    totalScore += res.score;
    totalTime += res.time;
  }
  vm.runInContext(`DQNAgent.eps = ${savedEps};`, sandbox);
  return { score: totalScore / HYP.checkGames, time: totalTime / HYP.checkGames };
}

function runEpisode(seed, mode, learn) {
  sandbox.Math.random = mulberry32(seed);
  if (mode === 'dqn') vm.runInContext('DQNAgent.resetEpisode();', sandbox);
  if (mode === 'qtable') vm.runInContext('RLAgent.resetEpisode();', sandbox);
  Live.mark({ mode: mode === 'dqn' ? 'dqn' : (mode === 'qtable' ? 'qtable' : 'random'),
    phase: livePhase, ep: liveEp, seed, W: 1280, H: 720 });
  return vm.runInContext(episodeScript(mode, !!learn), sandbox);
}

/* ================= 训练 ================= */
console.log(`train_dqn: train=${TRAIN_EPISODES} eval=${EVAL_EPISODES} seed=${SEED} ` +
  `decideEvery=${HYP.decideEvery} gamma=${HYP.gamma} batch=${HYP.batch} ` +
  `warmup=${HYP.warmup} targetSync=${HYP.targetSync} lr=${HYP.lr} scale=${HYP.rewardScale} ` +
  `nStep=${HYP.nStep} buffer=${HYP.buffer} edecay=${HYP.edecay} checkEvery=${HYP.checkEvery}`);

const curve = [];
const t0 = Date.now();
let best = { score: -1, time: 0 };
let bestCheck = { score: -Infinity, time: 0, ep: 0 };

for (let ep = 1; ep <= TRAIN_EPISODES; ep++) {
  const eps = Math.max(0.05, 1.0 - (ep / HYP.edecay) * 0.95);   // 快速衰减后长期利用精修
  livePhase = 'train'; liveEp = ep;
  vm.runInContext(`DQNAgent.eps = ${eps};`, sandbox);
  const res = runEpisode(SEED + ep * 7919, 'dqn', true);
  curve.push({
    ep, eps: eps.toFixed(3),
    time: +res.time.toFixed(2), wave: res.wave, score: res.score,
    kills: res.kills, level: res.level,
    reward: +res.reward.toFixed(1), frames: res.frames,
  });
  Live.emit({
    t: 'episode', ep, eps: +eps.toFixed(3), mode: 'train',
    score: +res.score.toFixed(1), time: +res.time.toFixed(2),
    wave: res.wave, kills: res.kills, level: res.level,
    reward: +res.reward.toFixed(1), frames: res.frames,
  });
  if (res.score > best.score) best = { score: res.score, time: res.time, ep };

  if (ep % 20 === 0 || ep === TRAIN_EPISODES) {
    const win = curve.slice(-20);
    const avg = (k) => (win.reduce((s, x) => s + x[k], 0) / win.length).toFixed(1);
    console.log(`  ep ${String(ep).padStart(4)}/${TRAIN_EPISODES} | ` +
      `eps=${eps.toFixed(2)} avgTime=${avg('time')}s avgScore=${avg('score')} ` +
      `avgReward=${avg('reward')} best=${best.score}@${best.time.toFixed(0)}s ` +
      `steps=${vm.runInContext('DQNAgent.steps', sandbox)} ` +
      `(${((Date.now() - t0) / 1000).toFixed(0)}s)`);
  }
  if (ep % SAVE_EVERY === 0) {
    saveWeights({ training: { episodes: ep, bestScore: best.score, bestTime: best.time } });
  }
  if (ep % HYP.checkEvery === 0) {
    livePhase = 'check';
    const q = quickEval();
    const tag = `check@${ep}: avgScore=${q.score.toFixed(0)} avgTime=${q.time.toFixed(1)}s`;
    if (q.score > bestCheck.score) {
      bestCheck = { score: q.score, time: q.time, ep };
      saveWeights({ checkpoint: { ep, avgScore: +q.score.toFixed(1), avgTime: +q.time.toFixed(1) } }, '.best');
      console.log(`  ${tag} ★ 新最佳检查点`);
      Live.emit({ t: 'checkpoint', ep, avgScore: +q.score.toFixed(1), avgTime: +q.time.toFixed(1), newBest: true });
    } else {
      console.log(`  ${tag} (best=${bestCheck.score.toFixed(0)}@ep${bestCheck.ep})`);
      Live.emit({ t: 'checkpoint', ep, avgScore: +q.score.toFixed(1), avgTime: +q.time.toFixed(1), newBest: false });
    }
  }
}

const trainSec = ((Date.now() - t0) / 1000).toFixed(0);
const header = 'ep,eps,time,wave,score,kills,level,reward,frames';
fs.writeFileSync(path.join(OUT_DIR, 'dqn_training_curve.csv'),
  [header, ...curve.map(r => [r.ep, r.eps, r.time, r.wave, r.score, r.kills, r.level, r.reward, r.frames].join(','))].join('\n'));

console.log(`training done in ${trainSec}s | best checkpoint: ep${bestCheck.ep} avgScore=${bestCheck.score.toFixed(0)}`);
if (bestCheck.ep > 0) emitBrowserWeights();

/* ================= 评估：random / qtable(项目C) / dqn(最佳检查点) ================= */
console.log('evaluating (random / qtable / dqn-best)...');
const hasQtable = vm.runInContext('typeof RL_QTABLE_DATA !== "undefined" && !!RL_QTABLE_DATA', sandbox);
if (hasQtable) vm.runInContext('RLAgent.fromJSON(RL_QTABLE_DATA); RLAgent.eps = 0;', sandbox);
if (bestCheck.ep > 0) {
  const bestPayload = JSON.parse(fs.readFileSync(path.join(DATA_DIR, 'dqn_best_weights.json'), 'utf8'));
  vm.runInContext('DQNAgent.fromJSON(' + JSON.stringify(bestPayload) + '); DQNAgent.eps = 0;', sandbox);
}

livePhase = 'eval';
const evalRows = [];
for (let i = 1; i <= EVAL_EPISODES; i++) {
  const seed = SEED + 100000 + i * 104729;
  const rb = runEpisode(seed, 'random', false);
  evalRows.push(['random', seed, rb.time.toFixed(2), rb.wave, rb.score, rb.kills, rb.level, 0, rb.frames]);
  Live.emit({ t: 'eval', mode: 'random', game: i, score: +rb.score.toFixed(1), time: +rb.time.toFixed(2), wave: rb.wave, kills: rb.kills, level: rb.level });
  if (hasQtable) {
    const rq = runEpisode(seed, 'qtable', false);
    evalRows.push(['qtable', seed, rq.time.toFixed(2), rq.wave, rq.score, rq.kills, rq.level, rq.reward.toFixed(1), rq.frames]);
    Live.emit({ t: 'eval', mode: 'qtable', game: i, score: +rq.score.toFixed(1), time: +rq.time.toFixed(2), wave: rq.wave, kills: rq.kills, level: rq.level });
  }
  const rd = runEpisode(seed, 'dqn', false);
  evalRows.push(['dqn', seed, rd.time.toFixed(2), rd.wave, rd.score, rd.kills, rd.level, rd.reward.toFixed(1), rd.frames]);
  Live.emit({ t: 'eval', mode: 'dqn', game: i, score: +rd.score.toFixed(1), time: +rd.time.toFixed(2), wave: rd.wave, kills: rd.kills, level: rd.level });
  if (i % 5 === 0 || i === EVAL_EPISODES) console.log(`  eval ${i}/${EVAL_EPISODES}`);
}

const evalHeader = 'mode,seed,time,wave,score,kills,level,reward,frames';
fs.writeFileSync(path.join(OUT_DIR, 'dqn_eval.csv'),
  [evalHeader, ...evalRows.map(r => r.join(','))].join('\n'));

const sum = (rows) => {
  const t = rows.map(r => +r[2]), s = rows.map(r => +r[4]);
  return { time: (t.reduce((a, b) => a + b, 0) / t.length).toFixed(1), score: (s.reduce((a, b) => a + b, 0) / s.length).toFixed(0) };
};
for (const mode of ['random', 'qtable', 'dqn']) {
  const rows = evalRows.filter(r => r[0] === mode);
  if (rows.length) {
    const st = sum(rows);
    console.log(`  ${mode.padEnd(7)}: avgTime=${st.time}s avgScore=${st.score}`);
  }
}

const pick = (mode) => sum(evalRows.filter(r => r[0] === mode));
saveWeights({
  training: {
    episodes: TRAIN_EPISODES,
    bestScore: best.score,
    bestTime: +best.time.toFixed(1),
    bestEp: best.ep,
    trainSeconds: +trainSec,
  },
  eval: {
    games: EVAL_EPISODES,
    random: pick('random'),
    qtable: hasQtable ? pick('qtable') : null,
    dqn: pick('dqn'),
  },
});

console.log(`outputs: ${path.join(OUT_DIR, 'dqn_training_curve.csv')} / ${path.join(OUT_DIR, 'dqn_eval.csv')}`);
console.log(`weights: ${path.join(DATA_DIR, 'dqn_weights.json')} + dqn_best_weights.json ` +
  `(browser uses js/dqn-weights-data.js = best checkpoint)`);
console.log(`live replay: http://localhost:8899/?run=${liveRun.stem}  (node live_dashboard.js)`);
Live.emit({
  t: 'done', trainSeconds: +trainSec, algo: 'dqn',
  champion: { ep: bestCheck.ep, val: +bestCheck.score.toFixed(1), time: +bestCheck.time.toFixed(1) },
});
Live.end();
