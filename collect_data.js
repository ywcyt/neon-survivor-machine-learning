'use strict';
/*
 * 无头数据收集器（Headless Data Collector）
 *
 * 不打开浏览器，直接用 Node 驱动游戏逻辑批量跑局：
 *   - 在 VM 沙箱中加载游戏 JS 源码（utils/audio/input/particles/world/entities/weapons/logger/ui/game）
 *   - 用打桩的 DOM / Canvas / Audio 让游戏逻辑无头运行
 *   - 每局用随机转向 + 随机冲刺（走 Input.setExternalController 外部控制器接口）游玩直到死亡
 *   - 通过 DataLogger 导出每局 CSV（每秒一行 + 死亡行）和升级事件 JSON 到 data/
 *
 * 用法：
 *   node collect_data.js [局数] [随机种子]
 *   例：node collect_data.js 30 42
 */
const fs = require('fs');
const path = require('path');
const vm = require('vm');

const ROOT = __dirname;
const JS_DIR = path.join(ROOT, 'neon-survivor', 'js');
const DATA_DIR = path.join(ROOT, 'data');

const GAMES = parseInt(process.argv[2] || '25', 10);
const SEED = parseInt(process.argv[3] || String(Date.now() % 100000), 10);
const MAX_FRAMES = 72000; // 单局上限：20 分钟游戏时间，防止个别局存活过久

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
  Math: Object.create(Math), // 继承 Math，仅覆盖 random（可复现）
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

const rng = mulberry32(SEED);
sandbox.Math.random = rng;
vm.createContext(sandbox);

for (const f of ['utils.js', 'audio.js', 'input.js', 'particles.js', 'world.js', 'entities.js', 'weapons.js', 'logger.js', 'ui.js', 'game.js']) {
  vm.runInContext(fs.readFileSync(path.join(JS_DIR, f), 'utf8'), sandbox, { filename: f });
}

// 无头环境：音频静音、初始化 UI 元素表和世界尺寸
vm.runInContext(`
  for (const k of Object.keys(AudioSys)) if (typeof AudioSys[k] === 'function') AudioSys[k] = function () {};
  UI.init();
  World.resize(1280, 720);
  Game.mode = 'solo';
`, sandbox);

fs.mkdirSync(DATA_DIR, { recursive: true });

const gameLoop = `
(() => {
  let ang = Math.random() * TAU;
  let frame = 0;
  Input.setExternalController(() => {
    if (frame % 50 === 0) ang += (Math.random() - 0.5) * 3.2; // 每 50 帧换一次方向
    return { x: Math.cos(ang), y: Math.sin(ang), dash: Math.random() < 0.02 };
  });
  Game.start();
  while (frame < ${MAX_FRAMES}) {
    Game.update(1 / 60);
    frame++;
    if (Game.state === 'levelup') UI.pickByIndex((Math.random() * 3) | 0);
    if (Game.state === 'over') break;
  }
  Input.clearExternalController();
  return {
    time: Game.time, wave: Game.wave, score: Game.score,
    state: Game.state, kills: Game.kills, level: player ? player.level : 0,
    rows: DataLogger.records.length, events: DataLogger.events.length,
    csv: DataLogger.exportCSV(),
    eventsJson: DataLogger.exportEventsJSON(),
  };
})()
`;

console.log(`collect_data: games=${GAMES} seed=${SEED} maxFrames=${MAX_FRAMES}`);
let written = 0, totalRows = 0;
for (let g = 0; g < GAMES; g++) {
  const res = vm.runInContext(gameLoop, sandbox);
  if (res.csv) {
    const base = `neon-survivor-game${String(g + 1).padStart(2, '0')}-wave${res.wave}-score${res.score}`;
    fs.writeFileSync(path.join(DATA_DIR, `${base}.csv`), res.csv);
    fs.writeFileSync(path.join(DATA_DIR, `${base}.events.json`), res.eventsJson);
    written++;
    totalRows += res.rows;
  }
  console.log(`  game ${String(g + 1).padStart(2, '0')}/${GAMES}: ` +
    `time=${res.time.toFixed(1)}s wave=${res.wave} score=${res.score} ` +
    `state=${res.state} rows=${res.rows} events=${res.events}`);
}
console.log(`done: written=${written}/${GAMES} totalRows=${totalRows} avgRows=${(totalRows / Math.max(1, written)).toFixed(1)}`);
console.log(`data dir: ${DATA_DIR}`);
