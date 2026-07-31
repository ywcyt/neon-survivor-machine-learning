'use strict';
/*
 * 无头遗传算法训练器（项目D 改版：种群进化 + 可视化）
 *
 * 为什么改用遗传算法（结论来自对原 DQN 训练的分析）：
 *   - 原 DQN 用很小的奖励缩放(0.05) × 学习率(0.0008)，500 局后 Q 函数仍是
 *     “平面”，贪心策略 ≈ 随机，评估分数 876 ≈ 随机基线 825，最佳检查点停在 ep50；
 *   - 遗传算法不做 TD/自举，直接以“当局得分”为适应度搜索权重空间，
 *     每一代都有 best/mean/median 曲线，天然像教科书里的 GA 可视化。
 *
 * v3.1 继承逻辑修正（平均线不涨的根因修复）：
 *   - 相对变异：扰动幅度 ∝ 权重自身量级（ga-agent.js GANet.mutate），
 *     后代留在父母附近，质量可累积；
 *   - 精英 25%：好基因占主流，均值才带得动；
 *   - 冠军局部搜索：(1+λ) 爬山，冠军线只涨不跌。
 *
 * v3.2 参数修正（重启风暴 + crossover 破坏性）：
 *   - crossProb 0.7→0.3：均匀交叉对神经网络是破坏性的，孩子≈随机混合父母；
 *   - sigmaDecay 0.92→0.97：到达 sigmaMin 需 ~50 代而非 ~14 代；
 *   - stagnationGens 8→20 / 重启冷却 6→15 / restartSigma 0.7→0.5：
 *     减少重启频率、降低重启力度，让种群有时间收敛。
 *
 * 用法：
 *   node train_ga.js [代数] [种群大小] [每个体局数] [随机种子] [snapshots]
 *   例：node train_ga.js 30 16 3 20260731
 *   末位参数写 snapshots（或环境变量 LIVE=snapshots）时，同时录制游戏快照，
 *   供实时仪表盘播放"AI 打游戏"的迷你视窗（默认只记事件，体积小）。
 *
 * 输出：
 *   outputs/ga_curve.csv           每个个体每代的适应度明细
 *   outputs/ga_generations.csv     每代聚合（best/mean/median...）
 *   outputs/ga_eval.csv            冠军 vs 随机基线评估
 *   outputs/ga_dashboard.html      自包含 GA 可视化仪表盘（双击打开）
 *   outputs/live/ga-*.jsonl        实时事件/快照流（配合 node live_dashboard.js 浏览器直播）
 *   data/ga_best.json + neon-survivor/js/ga-weights-data.js   冠军基因组
 */
const fs = require('fs');
const path = require('path');
const vm = require('vm');
const Live = require('./live');

const ROOT = __dirname;
const JS_DIR = path.join(ROOT, 'neon-survivor', 'js');
const DATA_DIR = path.join(ROOT, 'data');
const OUT_DIR = path.join(ROOT, 'outputs');

const GENERATIONS = parseInt(process.argv[2] || '30', 10);
const POP_SIZE = parseInt(process.argv[3] || '16', 10);
const GAMES_PER = parseInt(process.argv[4] || '3', 10);   // 3 局/个体：降方差，进化信号才压得过噪声
const SEED = parseInt(process.argv[5] || '20260731', 10);
const SNAPSHOTS = process.argv[6] === 'snapshots' || process.env.LIVE === 'snapshots';

const MAX_FRAMES = 54000;   // 单局上限 15 分钟游戏时间
const DECIDE_EVERY = 4;     // 每 4 帧决策一次（约 15 次/秒）
const COV_COLS = 6, COV_ROWS = 4;   // 地图覆盖网格（6×4=24 格，位图 1 个 number 装下）

/* ---- 遗传算法超参（支持环境变量覆盖，供仪表盘训练控制面板传入）---- */
function envF(key, dflt) { const v = parseFloat(process.env[key]); return isNaN(v) ? dflt : v; }
function envI(key, dflt) { const v = parseInt(process.env[key], 10); return isNaN(v) ? dflt : v; }
const GA = {
  elitism: Math.max(2, Math.round(POP_SIZE / 4)),   // 精英保留个数（25%：好基因要占主流，均值才带得动）
  tournament: 3,                                     // 锦标赛候选数
  crossProb: envF('GA_CROSS', 0.3),                  // 交叉概率（v3.2：0.7→0.3，均匀交叉破坏神经网络——70%孩子≈随机混合父母，mean线永远拉不动）
  sigma0: envF('GA_SIGMA0', 0.15),                   // 初始变异强度（v3.2 相对变异：σ×(|w|+0.03)）
  sigmaDecay: 0.97,                                  // 每代衰减（v3.2：0.92→0.97，到达sigmaMin需~50代而非14代，给种群充分时间收敛）
  sigmaMin: 0.03,                                    // 变异强度下限（v3.2：0.04→0.03，允许更精细的局部搜索）
  bigMutProb: 0.12,                                  // 少量个体做”大变异”保多样性
  bigMutScale: 3,
  champCandidates: 4,                                // 每代进入”冠军赛”的候选数
  stagnationGens: envI('GA_STAGNATION', 20),         // 冠军分连续 N 代不提升 → 停滞重启（v3.2：8→20，减少重启频率）
  restartSigma: 0.5,                                 // 重启时变异强度 = sigma0 的该比例（v3.2：0.7→0.5，软重启）

  /* ---- 适应度整形（fitness = 分数 + 覆盖奖励 + 宝石奖励）----
   * 裸分数 = 击杀×连击，靠墙苟命是它的真实局部最优（半平面受敌+子弹过界消失），
   * 且“附近敌人数”在边界处被截断，模型感知边缘安全。两个形状项打破它：
   *   coverageBonus：本局访问过的地图 6×4 网格占比 × 250（角落只能覆盖 1-3/24 格）；
   *   gemBonus：每拾取一颗经验宝石 +1.0（给“捡经验”即时信用分配——XP→等级→
   *     武器→击杀的链路太长，纯分数下 GA 学不动）。 */
  coverageBonus: envF('GA_COVERAGE', 250),
  gemBonus: envF('GA_GEMBONUS', 1.0),
};

/* ---- 实时可视化：当前局上下文（livePhase: train | champ | eval | random） ---- */
let livePhase = 'train', liveGen = 0, liveId = 0;
let lastRestartGen = 0;   // 最近一次停滞重启的代数（sigma 从它重新衰减）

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

/* ---- DOM / 浏览器 API 打桩（沿用既有方案）---- */
function makeEl() {
  return {
    style: { setProperty() {} },
    classList: { add() {}, remove() {}, toggle() {} },
    textContent: '', innerHTML: '',
    offsetWidth: 0, addEventListener() {}, appendChild() {},
    setAttribute() {}, click() {},
    getContext() { return new Proxy({}, { get: () => () => {} }); },
  };
}

const sandbox = {
  console, Math: Object.create(Math),
  JSON, Object, Array, String, Number, Boolean, Set, Map, Date, Error, Promise, RegExp,
  parseInt, parseFloat, isNaN, isFinite, Infinity, NaN,
  performance: { now: () => 0 },
  requestAnimationFrame() {}, setTimeout() {}, clearTimeout() {},
  localStorage: { getItem: () => null, setItem() {} },
  addEventListener() {},
  document: {
    addEventListener() {}, createElement: makeEl, getElementById: makeEl,
    body: { classList: { add() {}, remove() {} } }, hidden: false,
  },
  location: { search: '' }, navigator: {},
  Blob: class {}, URL: { createObjectURL: () => '', revokeObjectURL() {} },
  innerWidth: 1280, innerHeight: 720, devicePixelRatio: 1,
  AudioContext: function () {},
};
sandbox.window = sandbox;
sandbox.globalThis = sandbox;
sandbox.Math.random = mulberry32(SEED);
Live.attachSandbox(sandbox);          // __live 桥（关闭时 no-op，行为不变）
vm.createContext(sandbox);

for (const f of ['utils.js', 'audio.js', 'input.js', 'particles.js', 'world.js', 'entities.js',
  'weapons.js', 'logger.js', 'ui.js', 'rl-agent.js', 'ga-agent.js', 'game.js']) {
  vm.runInContext(fs.readFileSync(path.join(JS_DIR, f), 'utf8'), sandbox, { filename: f });
}

vm.runInContext(`
  for (const k of Object.keys(AudioSys)) if (typeof AudioSys[k] === 'function') AudioSys[k] = function () {};
  UI.init();
  World.resize(1280, 720);
  Game.mode = 'solo';
  GAAgent.init();
`, sandbox);

// 升级决策网络结构：与 ga-agent.js 的 UP_LAYERS 同一来源（沙箱内定义）
const UP_LAYERS = vm.runInContext('UP_LAYERS', sandbox);
// 移动网络结构：与 ga-agent.js 的 GA_LAYERS 同一来源（v3 观察空间 23 维）
const GA_LAYERS = vm.runInContext('GA_LAYERS', sandbox);
console.log('  obs v3: GA_LAYERS=' + GA_LAYERS.join('×') + ' 适应度=分数+覆盖×' +
  GA.coverageBonus + '+宝石×' + GA.gemBonus);

fs.mkdirSync(DATA_DIR, { recursive: true });
fs.mkdirSync(OUT_DIR, { recursive: true });
const liveRun = Live.init({ algo: 'ga', args: process.argv.slice(2), snapshots: SNAPSHOTS });
console.log(`live: ${liveRun.eventsPath}${liveRun.snapPath ? ' + ' + liveRun.snapPath : ''}`);
console.log(`  → 实时仪表盘：另开终端 node live_dashboard.js，浏览器开 http://localhost:8899`);

/* ---- 一局游戏模板：纯评估（GA 不做在线学习）---- */
// 快照采集：每 SNAP_EVERY 游戏秒一张，供实时仪表盘播放"AI 打游戏"。
// 与游戏自带 serializeState()（game.js:798）同样的紧凑数组风格；
// TYPE_IDX 映射必须内联（那是 serializeState 的局部变量，沙箱脚本拿不到）。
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

function episodeScript() {
  return `
(() => {
  let frame = 0, action = 0;
  let _snapT = -99, _snapN = 0;
  // 地图覆盖（适应度整形项）：玩家每帧落入的 6×4 网格位图
  let _covBits = 0, _cov = 0;
  // 拾取宝石计数（适应度整形项）：包一层 collectGem，每局 IIFE 内闭包计数
  let _gems = 0;
  const _origCG = Game.collectGem;
  Game.collectGem = function (g) { _gems++; return _origCG.call(this, g); };
  Input.setExternalController(() => {
    if ((frame - 1) % ${DECIDE_EVERY} === 0) {
      const st = Game.getState();
      if (st) action = GAAgent.chooseAction(st);
    }
    return GAAgent.applyAction(action, Game.getState());
  });
  Game.start();
  while (frame < ${MAX_FRAMES}) {
    frame++;
    const wasPlaying = Game.state === 'playing';
    Game.update(1 / 60);
    if (Game.state === 'levelup') {
      // 升级三选一：个体携带的升级网络决策；无网络（老模型）时回退随机
      const upIdx = GAAgent.pickLevelUp(Game.getState());
      UI.pickByIndex(upIdx < 0 ? (Math.random() * 3) | 0 : upIdx);
      continue;
    }
    if (!wasPlaying) continue;
    const cur = Game.getState();
    if (!cur.alive || cur.hp <= 0) break;
    const _ccx = Math.min(${COV_COLS - 1}, ((player.x - 18) / (World.W - 36) * ${COV_COLS}) | 0);
    const _ccy = Math.min(${COV_ROWS - 1}, ((player.y - 18) / (World.H - 36) * ${COV_ROWS}) | 0);
    const _cbi = 1 << (_ccy * ${COV_COLS} + _ccx);
    if ((_covBits & _cbi) === 0) { _covBits |= _cbi; _cov++; }
    ${SNAP_BLOCK}
  }
  Input.clearExternalController();
  return {
    time: Game.time, wave: Game.wave, score: Game.score,
    kills: Game.kills, level: player ? player.level : 0,
    frames: frame, alive: player ? player.alive : false,
    cov: _cov / (${COV_COLS * COV_ROWS}), gems: _gems,
  };
})()
`;
}

function runEpisode(seed) {
  sandbox.Math.random = mulberry32(seed);
  vm.runInContext('GAAgent.resetEpisode();', sandbox);
  Live.mark({ mode: 'ga', phase: livePhase, gen: liveGen, id: liveId, seed, W: 1280, H: 720 });
  return vm.runInContext(episodeScript(), sandbox);
}

/* ---- 随机游走基线（用于对照）---- */
function randomEpisodeScript() {
  return `
(() => {
  let frame = 0, ang = Math.random() * TAU;
  Input.setExternalController(() => {
    if (frame % 50 === 0) ang += (Math.random() - 0.5) * 3.2;
    return { x: Math.cos(ang), y: Math.sin(ang), dash: Math.random() < 0.02 };
  });
  Game.start();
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
    if (!cur.alive || cur.hp <= 0) break;
  }
  Input.clearExternalController();
  return {
    time: Game.time, wave: Game.wave, score: Game.score,
    kills: Game.kills, level: player ? player.level : 0, frames: frame,
  };
})()
`;
}

function runRandomEpisode(seed) {
  sandbox.Math.random = mulberry32(seed);
  Live.mark({ mode: 'random', phase: 'eval', seed, W: 1280, H: 720 });
  return vm.runInContext(randomEpisodeScript(), sandbox);
}

/* ---- 种群工具 ----
 * 个体 = { net: 移动/冲刺网络, upNet: 升级决策网络 }，两者一起被进化。
 * GAAgent.setNet(serializeInd(...)) 一次载入两个网络（fromJSON 处理 up 字段）。 */
function makeIndividual() {
  return {
    net: vm.runInContext('new GANet(GA_LAYERS)', sandbox),
    upNet: vm.runInContext('new GANet(UP_LAYERS)', sandbox),
  };
}

function copyIndividual(src) {
  const n = vm.runInContext('new GANet(GA_LAYERS)', sandbox);
  n.copyFrom(src.net);
  const u = vm.runInContext('new GANet(UP_LAYERS)', sandbox);
  u.copyFrom(src.upNet);
  return { net: n, upNet: u };
}

/* 适应度 = 当局分数 + 覆盖奖励 + 宝石奖励（打破“龟缩边缘”的局部最优，
 * 给“捡经验”即时信用分配）。rawScore 供输出/对比。 */
function shapeFitness(avgScore, avgCov, avgGems) {
  return avgScore + GA.coverageBonus * avgCov + GA.gemBonus * avgGems;
}

function fitnessOf(ind, seed, gen, id) {
  livePhase = 'train'; liveGen = gen; liveId = id;
  vm.runInContext('GAAgent.setNet(' + JSON.stringify(serializeInd(ind)) + ');', sandbox);
  let score = 0, cov = 0, gems = 0, last = null;
  for (let j = 0; j < GAMES_PER; j++) {
    const res = runEpisode(seed + j * 104729);
    score += res.score;
    cov += res.cov;
    gems += res.gems;
    last = res;
    Live.emit({
      t: 'episode', gen, id, game: j + 1,
      score: +res.score.toFixed(1), time: +res.time.toFixed(2),
      wave: res.wave, kills: res.kills, level: res.level,
      cov: +res.cov.toFixed(2), gems: res.gems,
    });
  }
  const avgScore = score / GAMES_PER;
  const avgCov = cov / GAMES_PER;
  const avgGems = gems / GAMES_PER;
  return { fitness: shapeFitness(avgScore, avgCov, avgGems), rawScore: avgScore, cov: avgCov, gems: avgGems, res: last };
}

/* 在固定验证种子上评估（跨代可比，用于冠军赛）。
 * 冠军用整形后分数（否则冠军会退回“苟墙角”的纯分数最优解），rawScore 另存供对照。 */
function evalOnSeeds(ind, seeds, gen, id) {
  livePhase = 'champ'; liveGen = gen; liveId = id;
  vm.runInContext('GAAgent.setNet(' + JSON.stringify(serializeInd(ind)) + ');', sandbox);
  let score = 0, cov = 0, gems = 0, bestRes = null;
  for (const s of seeds) {
    const res = runEpisode(s);
    score += res.score;
    cov += res.cov;
    gems += res.gems;
    if (!bestRes || res.time > bestRes.time) bestRes = res;
  }
  const n = seeds.length;
  const raw = score / n;
  return {
    score: raw,
    shaped: shapeFitness(raw, cov / n, gems / n),
    cov: cov / n, gems: gems / n,
    res: bestRes,
  };
}

function serializeInd(ind) {
  return {
    version: 1,
    layers: ind.net.layers,
    W: ind.net.W.map(w => Array.from(w)),
    b: ind.net.b.map(w => Array.from(w)),
    up: {
      layers: ind.upNet.layers,
      W: ind.upNet.W.map(w => Array.from(w)),
      b: ind.upNet.b.map(w => Array.from(w)),
    },
  };
}

function tournament(sorted, rnd) {
  let best = null;
  for (let k = 0; k < GA.tournament; k++) {
    const c = sorted[(rnd() * sorted.length) | 0];
    if (!best || c.fitness > best.fitness) best = c;
  }
  return best;
}

function makeChild(pop, rnd, sigma) {
  const child = makeIndividual();
  const p1 = tournament(pop, rnd);
  if (rnd() < GA.crossProb) {
    const p2 = tournament(pop, rnd);
    child.net.crossover(p1.ind.net, p2.ind.net, rnd);
    child.upNet.crossover(p1.ind.upNet, p2.ind.upNet, rnd);
  } else {
    child.net.copyFrom(p1.ind.net);
    child.upNet.copyFrom(p1.ind.upNet);
  }
  child.net.mutate(sigma, rnd);
  child.upNet.mutate(sigma, rnd);
  if (rnd() < GA.bigMutProb) {
    child.net.mutate(sigma * GA.bigMutScale, rnd);
    child.upNet.mutate(sigma * GA.bigMutScale, rnd);
  }
  return child;
}

function median(arr) {
  const s = arr.slice().sort((a, b) => a - b);
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}

/* ---- 保存冠军 ---- */
function saveChampion(ind, meta) {
  // 附加运行 id（LIVE_STEM 或 ga-时间戳），模型库据此溯源
  meta = Object.assign({ runId: liveRun.stem }, meta);
  const payload = JSON.stringify(Object.assign(serializeInd(ind), { meta }));
  fs.writeFileSync(path.join(DATA_DIR, 'ga_best.json'), payload);
  fs.writeFileSync(path.join(JS_DIR, '..', 'ga_best.json'), payload);
  fs.writeFileSync(path.join(JS_DIR, 'ga-weights-data.js'),
    '// 由 train_ga.js 自动生成：当前最佳个体（浏览器 ?ga=1 模式加载，勿手改）\n' +
    'const GA_WEIGHTS_DATA = ' + payload + ';\n');
  // 本运行专属冠军快照：仪表盘「保存模型」随时复制它入模型库，
  // 之后即使 data/ga_best.json 被下一次训练覆盖，本运行冠军仍可回溯
  fs.writeFileSync(path.join(path.dirname(liveRun.eventsPath), liveRun.stem + '.champion.json'), payload);
}

/* ---- 生成自包含可视化仪表盘 ---- */
function buildDashboard(data) {
  const tpl = fs.readFileSync(path.join(ROOT, 'ga_dashboard_template.html'), 'utf8');
  const html = tpl.replace('/*__GA_DATA__*/', JSON.stringify(data));
  fs.writeFileSync(path.join(OUT_DIR, 'ga_dashboard.html'), html);
}

/* ================= 训练主循环 ================= */
console.log(`train_ga: gens=${GENERATIONS} pop=${POP_SIZE} games/ind=${GAMES_PER} seed=${SEED} ` +
  `elitism=${GA.elitism} cross=${GA.crossProb} sigma0=${GA.sigma0}`);

const t0 = Date.now();
let pop = [];
for (let i = 0; i < POP_SIZE; i++) pop.push(makeIndividual());

const curveRows = [];       // 每个个体每代明细
const genRows = [];         // 每代聚合
let champion = null;
const hall = [];
const VAL_SEEDS = [SEED + 77777, SEED + 88888, SEED + 99999];

for (let gen = 1; gen <= GENERATIONS; gen++) {
  const rnd = mulberry32(SEED + gen * 99991);
  // 变异强度：无重启时与原来一致（sigma0·decay^(gen-1)）；
  // 重启后从上次重启代重新衰减（否则固定衰减会把刚重启的 sigma 立即压回去）
  const sigmaBase = lastRestartGen ? GA.sigma0 * GA.restartSigma : GA.sigma0;
  const sigma = Math.max(GA.sigmaMin, sigmaBase * Math.pow(GA.sigmaDecay, gen - 1 - lastRestartGen));

  // 1) 评估种群：全体共享同一批种子（每代更换），个体间严格可比
  const scored = [];
  for (let i = 0; i < POP_SIZE; i++) {
    const seedBase = SEED + gen * 7919 * 3;
    const r = fitnessOf(pop[i], seedBase, gen, i);
    scored.push({
      ind: pop[i], fitness: r.fitness, rawScore: r.rawScore,
      cov: r.cov, gems: r.gems, res: r.res, id: i,
    });
    curveRows.push([
      gen, i, +r.fitness.toFixed(1), +r.res.time.toFixed(2),
      r.res.wave, r.res.kills, r.res.level,
    ]);
  }
  scored.sort((a, b) => b.fitness - a.fitness);

  // 2) 冠军赛：每代前 K 名在固定验证种子上重测，赢家与历史冠军比较
  //    （验证种子跨代不变，因此冠军曲线是”诚实且单调”的真进步）
  let challenger = null;
  for (let c = 0; c < Math.min(GA.champCandidates, scored.length); c++) {
    const v = evalOnSeeds(scored[c].ind, VAL_SEEDS, gen, scored[c].id);
    if (!challenger || v.shaped > challenger.shaped) {
      challenger = { ind: scored[c].ind, shaped: v.shaped, raw: v.score, cov: v.cov, gems: v.gems, res: v.res, gen };
    }
  }
  const champImproved = !champion || challenger.shaped > champion.val;
  if (champImproved) {
    champion = {
      ind: copyIndividual(challenger.ind),
      val: challenger.shaped,      // 整形适应度（冠军赛对比口径）
      rawVal: challenger.raw,      // 纯分数（对照/展示用）
      cov: challenger.cov,
      gems: challenger.gems,
      res: challenger.res,
      gen: challenger.gen,
    };
    Live.emit({
      t: 'champion', gen,
      val: +champion.val.toFixed(1), raw: +champion.rawVal.toFixed(1),
      time: +champion.res.time.toFixed(1),
      wave: champion.res.wave, kills: champion.res.kills, level: champion.res.level,
    });
  }

  // 2.5) 冠军局部搜索（(1+λ) 微调）：围绕冠军生成几个小变异副本（σ×0.35），
  //      在固定验证种子上竞争，赢家夺冠。冠军线从“等种群运气”变成“每代爬山”，
  //      只涨不跌，也减少了停滞重启的误触发（每次重启都要烧掉几代）。
  if (champion) {
    let refine = null;
    for (let k = 0; k < GA.champCandidates; k++) {
      const cand = copyIndividual(champion.ind);
      cand.net.mutate(sigma * 0.35, rnd);
      cand.upNet.mutate(sigma * 0.35, rnd);
      const v = evalOnSeeds(cand, VAL_SEEDS, gen, -2 - k);
      if (!refine || v.shaped > refine.val) {
        refine = { cand, val: v.shaped, raw: v.score, cov: v.cov, gems: v.gems, res: v.res };
      }
    }
    if (refine.val > champion.val) {
      champion = {
        ind: refine.cand, val: refine.val, rawVal: refine.raw,
        cov: refine.cov, gems: refine.gems, res: refine.res, gen,
      };
      Live.emit({
        t: 'champion', gen, refine: true,
        val: +champion.val.toFixed(1), raw: +champion.rawVal.toFixed(1),
        time: +champion.res.time.toFixed(1),
        wave: champion.res.wave, kills: champion.res.kills, level: champion.res.level,
      });
    }
  }

  // 3) 聚合统计
  const fits = scored.map(x => x.fitness);
  const best = scored[0];
  const mean = fits.reduce((a, b) => a + b, 0) / fits.length;
  const med = median(fits);
  const worst = fits[fits.length - 1];
  const std = Math.sqrt(fits.reduce((s, x) => s + (x - mean) * (x - mean), 0) / fits.length);
  genRows.push({
    gen, best: +best.fitness.toFixed(1), mean: +mean.toFixed(1), median: +med.toFixed(1),
    worst: +worst.toFixed(1), std: +std.toFixed(1), bestId: best.id,
    bestTime: +best.res.time.toFixed(1), sigma: +sigma.toFixed(3),
    champVal: +champion.val.toFixed(1), champValTime: +champion.res.time.toFixed(1),
    bestRaw: +best.rawScore.toFixed(1), champRaw: +champion.rawVal.toFixed(1),
    bestCov: +best.cov.toFixed(2), bestGems: +best.gems.toFixed(0),
  });
  Live.emit({
    t: 'generation', gen,
    best: +best.fitness.toFixed(1), mean: +mean.toFixed(1), median: +med.toFixed(1),
    worst: +worst.toFixed(1), std: +std.toFixed(1), bestId: best.id,
    bestTime: +best.res.time.toFixed(1), sigma: +sigma.toFixed(3),
    champVal: +champion.val.toFixed(1), champGen: champion.gen,
    champValTime: +champion.res.time.toFixed(1),
    bestRaw: +best.rawScore.toFixed(1), champRaw: +champion.rawVal.toFixed(1),
    bestCov: +best.cov.toFixed(2), bestGems: +best.gems.toFixed(0),
  });
  hall.push({
    gen, id: best.id, score: +best.rawScore.toFixed(1), time: +best.res.time.toFixed(1),
    wave: best.res.wave, kills: best.res.kills, level: best.res.level,
  });

  // 4) 生成下一代：精英 + 锦标赛选择 + 交叉 + 变异 + 移民（多样性救援）
  const next = [];
  for (let e = 0; e < GA.elitism; e++) next.push(copyIndividual(scored[e].ind));
  while (next.length < POP_SIZE) next.push(makeChild(scored, rnd, sigma));
  // 冠军基因若不在精英里，注入一个副本，防止最优秀的基因丢失。
  // 注意：champion.ind 恒为副本，身份比较永远 false——这里按基因组做值比较
  const champSig = JSON.stringify(serializeInd(champion.ind));
  const isChampElite = scored.slice(0, GA.elitism)
    .some(x => JSON.stringify(serializeInd(x.ind)) === champSig);
  if (!isChampElite) next[GA.elitism] = copyIndividual(champion.ind);
  // 最后一个槽位换成全新随机个体（移民），避免种群早熟
  next[next.length - 1] = makeIndividual();
  pop = next;

  // 5) 停滞重启：冠军分连续多代不提升 → 重启变异强度 + 底部 30% 槽位重随机化
  //    （每 6 代最多一次，重启后若仍无提升可周期触发）
  if (gen - champion.gen >= GA.stagnationGens && gen - lastRestartGen >= 15) {
    lastRestartGen = gen;
    const keep = Math.ceil(POP_SIZE * 0.7);
    const reRandomized = POP_SIZE - 1 - keep;
    // 熵修复：makeIndividual 走沙箱 Math.random（恒为 mulberry32(SEED)），
    // 不换种子重启只会重新生成同一批基因组
    const savedRnd = sandbox.Math.random;
    sandbox.Math.random = mulberry32((SEED + gen * 123457 + Date.now() % 100000) >>> 0);
    for (let i = keep; i < POP_SIZE - 1; i++) next[i] = makeIndividual();
    sandbox.Math.random = savedRnd;
    const msg = `STAGNATION: 冠军连续 ${gen - champion.gen} 代未提升 → ` +
      `sigma 重启(${(GA.sigma0 * GA.restartSigma).toFixed(2)}) + 底部 ${reRandomized} 个槽位重随机化`;
    console.log('  !! ' + msg);
    Live.emit({
      t: 'restart', gen, gensSinceChamp: gen - champion.gen,
      kept: keep, reRandomized, sigma: +(GA.sigma0 * GA.restartSigma).toFixed(3),
    });
  }

  console.log(`  gen ${String(gen).padStart(3)}/${GENERATIONS} | ` +
    `best=${best.fitness.toFixed(0)} (raw ${best.rawScore.toFixed(0)}, cov ${(best.cov * 100) | 0}%, ${best.gems.toFixed(0)}g, ${best.res.time.toFixed(0)}s) ` +
    `mean=${mean.toFixed(0)} med=${med.toFixed(0)} worst=${worst.toFixed(0)} ` +
    `sigma=${sigma.toFixed(3)} | champ=${champion.val.toFixed(0)} (raw ${champion.rawVal.toFixed(0)})@gen${champion.gen} ` +
    `(${champion.res.time.toFixed(0)}s)` + (lastRestartGen === gen ? '  <<RESTART' : ''));

  if (gen % 5 === 0 || gen === GENERATIONS) {
    saveChampion(champion.ind, {
      generations: gen, population: POP_SIZE, bestScore: +champion.val.toFixed(1),
      bestRawScore: +champion.rawVal.toFixed(1),
      bestTime: +champion.res.time.toFixed(1), championGen: champion.gen,
      trainSeconds: +((Date.now() - t0) / 1000).toFixed(0),
      algorithm: 'ga',
      fitness: { coverageBonus: GA.coverageBonus, gemBonus: GA.gemBonus },
    });
  }
}

const trainSec = ((Date.now() - t0) / 1000).toFixed(0);

/* ================= 输出 ================= */
const curveHeader = 'gen,id,score,time,wave,kills,level';
fs.writeFileSync(path.join(OUT_DIR, 'ga_curve.csv'),
  [curveHeader, ...curveRows.map(r => r.join(','))].join('\n'));

const genHeader = 'gen,best,mean,median,worst,std,bestId,bestTime,sigma,champVal,champValTime';
fs.writeFileSync(path.join(OUT_DIR, 'ga_generations.csv'),
  [genHeader, ...genRows.map(r =>
    [r.gen, r.best, r.mean, r.median, r.worst, r.std, r.bestId, r.bestTime, r.sigma, r.champVal, r.champValTime].join(','))].join('\n'));

/* ---- 冠军 vs 随机基线评估（固定种子集）---- */
const EVAL_GAMES = Math.min(20, Math.max(10, POP_SIZE));
const evalRows = [];
for (let i = 1; i <= EVAL_GAMES; i++) {
  const seed = SEED + 100000 + i * 104729;
  const rb = runRandomEpisode(seed);
  evalRows.push(['random', seed, rb.time.toFixed(2), rb.wave, rb.score, rb.kills, rb.level, rb.frames]);
  Live.emit({ t: 'eval', mode: 'random', game: i, score: +rb.score.toFixed(1), time: +rb.time.toFixed(2), wave: rb.wave, kills: rb.kills, level: rb.level });
  livePhase = 'eval'; liveGen = 0; liveId = 0;
  vm.runInContext('GAAgent.setNet(' + JSON.stringify(serializeInd(champion.ind)) + ');', sandbox);
  const rc = runEpisode(seed);
  evalRows.push(['champion', seed, rc.time.toFixed(2), rc.wave, rc.score, rc.kills, rc.level, rc.frames]);
  Live.emit({ t: 'eval', mode: 'champion', game: i, score: +rc.score.toFixed(1), time: +rc.time.toFixed(2), wave: rc.wave, kills: rc.kills, level: rc.level });
}
const evalHeader = 'mode,seed,time,wave,score,kills,level,frames';
fs.writeFileSync(path.join(OUT_DIR, 'ga_eval.csv'),
  [evalHeader, ...evalRows.map(r => r.join(','))].join('\n'));

const sum = (rows) => {
  const t = rows.map(r => +r[2]), s = rows.map(r => +r[4]);
  return { time: +(t.reduce((a, b) => a + b, 0) / t.length).toFixed(1), score: +(s.reduce((a, b) => a + b, 0) / s.length).toFixed(0) };
};
const evR = sum(evalRows.filter(r => r[0] === 'random'));
const evC = sum(evalRows.filter(r => r[0] === 'champion'));
console.log(`training done in ${trainSec}s | champion gen${champion.gen} val=${champion.val.toFixed(0)}`);
Live.emit({
  t: 'done', trainSeconds: +trainSec, algo: 'ga',
  champion: { gen: champion.gen, val: +champion.val.toFixed(1), time: +champion.res.time.toFixed(1) },
});
console.log(`eval (${EVAL_GAMES} games each):`);
console.log(`  random  : avgTime=${evR.time}s avgScore=${evR.score}`);
console.log(`  champion: avgTime=${evC.time}s avgScore=${evC.score} ` +
  `(${(evC.score / Math.max(1, evR.score) * 100 - 100).toFixed(0)}% vs random)`);

/* ---- 冠军最终保存 + 仪表盘 ---- */
const hallTop = hall.slice().sort((a, b) => b.score - a.score).slice(0, 10);
saveChampion(champion.ind, {
  generations: GENERATIONS, population: POP_SIZE, gamesPerIndividual: GAMES_PER,
  bestScore: +champion.val.toFixed(1), bestRawScore: +champion.rawVal.toFixed(1),
  bestTime: +champion.res.time.toFixed(1), championGen: champion.gen,
  trainSeconds: +trainSec, algorithm: 'ga',
  fitness: { coverageBonus: GA.coverageBonus, gemBonus: GA.gemBonus },
  eval: { games: EVAL_GAMES, random: evR, champion: evC },
});

buildDashboard({
  meta: {
    generations: GENERATIONS, population: POP_SIZE, gamesPerIndividual: GAMES_PER,
    seed: SEED, trainSeconds: +trainSec, algorithm: 'ga',
    sigma0: GA.sigma0, sigmaMin: GA.sigmaMin, crossProb: GA.crossProb,
    fitness: { coverageBonus: GA.coverageBonus, gemBonus: GA.gemBonus, note: '适应度 = 分数 + 覆盖×coverageBonus + 宝石×gemBonus' },
    champion: {
      gen: champion.gen, score: +champion.val.toFixed(1), rawScore: +champion.rawVal.toFixed(1),
      time: +champion.res.time.toFixed(1),
      wave: champion.res.wave, kills: champion.res.kills, level: champion.res.level,
    },
    eval: { games: EVAL_GAMES, random: evR, champion: evC },
  },
  generations: genRows,
  individuals: curveRows,
  hall: hallTop,
});

console.log(`outputs: ${path.join(OUT_DIR, 'ga_curve.csv')} / ga_generations.csv / ga_eval.csv`);
console.log(`dashboard: ${path.join(OUT_DIR, 'ga_dashboard.html')}  (双击打开)`);
console.log(`champion: ${path.join(DATA_DIR, 'ga_best.json')} + js/ga-weights-data.js (浏览器 ?ga=1)`);
console.log(`live replay: http://localhost:8899/?run=${liveRun.stem}  (node live_dashboard.js)`);
Live.end();
