'use strict';
/*
 * 无头 Q-Learning 训练器（项目 C）
 *
 * 不打开浏览器，直接在 Node VM 沙箱中跑游戏，训练 Q 表学会走位：
 *   - 复用 collect_data.js 的沙箱打桩方案
 *   - 每局（episode）从死亡到复活，ε-贪心探索 + Q-Learning 更新
 *   - 训练结束后用同一批随机种子做两轮评估：随机基线 vs 训练好的 AI（ε=0）
 *
 * 用法：
 *   node train_rl.js [训练局数] [评估局数] [随机种子]
 *   例：node train_rl.js 300 20 42
 *
 * 输出：
 *   outputs/rl_training_curve.csv  训练曲线（每局时间/分数/总奖励/ε）
 *   outputs/rl_eval.csv            评估对比（random vs trained）
 *   data/rl_qtable.json            训练好的 Q 表
 *   neon-survivor/rl_qtable.json   同副本，供浏览器 ?rl=1 模式加载
 */
const fs = require('fs');
const path = require('path');
const vm = require('vm');

const ROOT = __dirname;
const JS_DIR = path.join(ROOT, 'neon-survivor', 'js');
const DATA_DIR = path.join(ROOT, 'data');
const OUT_DIR = path.join(ROOT, 'outputs');

const TRAIN_EPISODES = parseInt(process.argv[2] || '300', 10);
const EVAL_EPISODES = parseInt(process.argv[3] || '20', 10);
const SEED = parseInt(process.argv[4] || '20260731', 10);

const MAX_FRAMES = 54000;    // 单局上限 15 分钟游戏时间
const DECIDE_EVERY = 4;      // 每 4 帧决策一次（约 15 次/秒）
const SAVE_EVERY = 50;       // 每训练 N 局自动保存一次 Q 表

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
  Math: Object.create(Math), // 继承 Math，每局覆盖 random（可复现）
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
vm.createContext(sandbox);

for (const f of ['utils.js', 'audio.js', 'input.js', 'particles.js', 'world.js', 'entities.js',
  'weapons.js', 'logger.js', 'ui.js', 'rl-agent.js', 'game.js']) {
  vm.runInContext(fs.readFileSync(path.join(JS_DIR, f), 'utf8'), sandbox, { filename: f });
}

// 无头环境：音频静音、初始化 UI 元素表和世界尺寸
vm.runInContext(`
  for (const k of Object.keys(AudioSys)) if (typeof AudioSys[k] === 'function') AudioSys[k] = function () {};
  UI.init();
  World.resize(1280, 720);
  Game.mode = 'solo';
  RLAgent.init();
`, sandbox);

fs.mkdirSync(DATA_DIR, { recursive: true });
fs.mkdirSync(OUT_DIR, { recursive: true });

/* ---- 一局游戏的模板：trained=true 用 Q 表控制，false 用随机游走基线 ---- */
function episodeScript(trained) {
  const control = trained ? `
    Input.setExternalController(() => {
      if ((frame - 1) % ${DECIDE_EVERY} === 0) {
        const st = Game.getState();
        if (st) action = RLAgent.chooseAction(st);
      }
      return RLAgent.applyAction(action, Game.getState());
    });` : `
    let ang = Math.random() * TAU;
    Input.setExternalController(() => {
      if (frame % 50 === 0) ang += (Math.random() - 0.5) * 3.2; // 每 50 帧换一次方向
      return { x: Math.cos(ang), y: Math.sin(ang), dash: Math.random() < 0.02 };
    });`;

  return `
(() => {
  let frame = 0, action = 0, totalReward = 0, stepReward = 0;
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
    if (!wasPlaying) continue;            // 过渡帧（menu/paused/over/dying）不计
    const cur = Game.getState();
    const died = !cur.alive || cur.hp <= 0;
    const r = RLAgent.reward(cur, prev, died);
    totalReward += r;
    stepReward += r;
    if (died) {
      RLAgent.update(null, stepReward, true);
      break;
    }
    if ((frame - 1) % ${DECIDE_EVERY} === ${DECIDE_EVERY - 1}) {
      RLAgent.update(cur, stepReward, false);
      stepReward = 0;
    }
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

/* ---- 保存 Q 表 + 训练摘要 ---- */
function saveQ(summary) {
  const payload = vm.runInContext('JSON.stringify(Object.assign(RLAgent.toJSON(), ' + JSON.stringify(summary) + '))', sandbox);
  fs.writeFileSync(path.join(DATA_DIR, 'rl_qtable.json'), payload);
  fs.writeFileSync(path.join(JS_DIR, '..', 'rl_qtable.json'), payload);
  // 浏览器 ?rl=1 模式直接加载的副本（支持 file:// 双击打开，无需 HTTP 服务器）
  fs.writeFileSync(path.join(JS_DIR, 'rl-qtable-data.js'),
    '// 由 train_rl.js 自动生成：训练好的 Q 表（浏览器 ?rl=1 模式加载，勿手改）\n' +
    'const RL_QTABLE_DATA = ' + payload + ';\n');
}

/* ---- 跑一局（Node 侧重设种子，保证可复现）---- */
function runEpisode(seed, trained) {
  sandbox.Math.random = mulberry32(seed);
  if (trained) vm.runInContext('RLAgent.resetEpisode();', sandbox);
  return vm.runInContext(episodeScript(trained), sandbox);
}

/* ================= 训练 ================= */
console.log(`train_rl: train=${TRAIN_EPISODES} eval=${EVAL_EPISODES} seed=${SEED} ` +
  `decideEvery=${DECIDE_EVERY} maxFrames=${MAX_FRAMES}`);

const curve = [];
const t0 = Date.now();
let best = { score: -1, time: 0 };

for (let ep = 1; ep <= TRAIN_EPISODES; ep++) {
  const eps = Math.max(0.05, 1.0 - (ep / TRAIN_EPISODES) * 0.95);   // ε 线性衰减
  vm.runInContext(`RLAgent.eps = ${eps};`, sandbox);
  const res = runEpisode(SEED + ep * 7919, true);
  curve.push({
    ep, eps: eps.toFixed(3),
    time: +res.time.toFixed(2), wave: res.wave, score: res.score,
    kills: res.kills, level: res.level,
    reward: +res.reward.toFixed(1), frames: res.frames,
  });
  if (res.score > best.score) best = { score: res.score, time: res.time, ep };

  if (ep % 20 === 0 || ep === TRAIN_EPISODES) {
    const win = curve.slice(-20);
    const avg = (k) => (win.reduce((s, x) => s + x[k], 0) / win.length).toFixed(1);
    console.log(`  ep ${String(ep).padStart(4)}/${TRAIN_EPISODES} | ` +
      `eps=${eps.toFixed(2)} avgTime=${avg('time')}s avgScore=${avg('score')} ` +
      `avgReward=${avg('reward')} best=${best.score}@${best.time.toFixed(0)}s ` +
      `(${((Date.now() - t0) / 1000).toFixed(0)}s)`);
  }
  if (ep % SAVE_EVERY === 0) {
    saveQ({ training: { episodes: ep, bestScore: best.score, bestTime: best.time } });
  }
}

const trainSec = ((Date.now() - t0) / 1000).toFixed(0);
const header = 'ep,eps,time,wave,score,kills,level,reward,frames';
fs.writeFileSync(path.join(OUT_DIR, 'rl_training_curve.csv'),
  [header, ...curve.map(r => [r.ep, r.eps, r.time, r.wave, r.score, r.kills, r.level, r.reward, r.frames].join(','))].join('\n'));

console.log(`training done in ${trainSec}s (${(TRAIN_EPISODES / Math.max(1, trainSec) * 60).toFixed(0)} ep/min)`);

/* ================= 评估：同一批种子，随机基线 vs 训练好的 AI ================= */
console.log('evaluating...');
const evalRows = [];
for (let i = 1; i <= EVAL_EPISODES; i++) {
  const seed = SEED + 100000 + i * 104729;
  const rb = runEpisode(seed, false);
  evalRows.push(['random', seed, rb.time.toFixed(2), rb.wave, rb.score, rb.kills, rb.level, 0, rb.frames]);
  const rt = runEpisode(seed, true);
  evalRows.push(['trained', seed, rt.time.toFixed(2), rt.wave, rt.score, rt.kills, rt.level, rt.reward.toFixed(1), rt.frames]);
  if (i % 5 === 0 || i === EVAL_EPISODES) console.log(`  eval ${i}/${EVAL_EPISODES}`);
}

const evalHeader = 'mode,seed,time,wave,score,kills,level,reward,frames';
fs.writeFileSync(path.join(OUT_DIR, 'rl_eval.csv'),
  [evalHeader, ...evalRows.map(r => r.join(','))].join('\n'));

// 汇总
const sum = (rows) => {
  const t = rows.map(r => +r[2]), s = rows.map(r => +r[4]);
  return { time: (t.reduce((a, b) => a + b, 0) / t.length).toFixed(1), score: (s.reduce((a, b) => a + b, 0) / s.length).toFixed(0) };
};
const rd = sum(evalRows.filter(r => r[0] === 'random'));
const td = sum(evalRows.filter(r => r[0] === 'trained'));
console.log(`eval summary (${EVAL_EPISODES} games each):`);
console.log(`  random : avgTime=${rd.time}s avgScore=${rd.score}`);
console.log(`  trained: avgTime=${td.time}s avgScore=${td.score}`);

saveQ({
  training: {
    episodes: TRAIN_EPISODES,
    bestScore: best.score,
    bestTime: +best.time.toFixed(1),
    bestEp: best.ep,
    trainSeconds: +trainSec,
  },
  eval: {
    games: EVAL_EPISODES,
    random: { avgTime: +rd.time, avgScore: +rd.score },
    trained: { avgTime: +td.time, avgScore: +td.score },
  },
});

console.log(`outputs: ${path.join(OUT_DIR, 'rl_training_curve.csv')} / ${path.join(OUT_DIR, 'rl_eval.csv')}`);
console.log(`qtable: ${path.join(DATA_DIR, 'rl_qtable.json')} (also copied to neon-survivor/rl_qtable.json)`);
