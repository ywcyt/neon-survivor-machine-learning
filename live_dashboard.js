'use strict';
/*
 * 实时可视化训练 · 仪表盘服务器（live_dashboard.js）
 *
 * 零依赖 SSE 服务器：尾随 outputs/live/ 下训练进程写出的 JSONL 文件，
 * 通过 Server-Sent Events 推给浏览器。训练进程不依赖本服务器。
 *
 *   GET /              实时仪表盘页面
 *   GET /runs          已录制的运行列表（JSON）
 *   GET /events?run=X  SSE 事件流（meta/episode/generation/champion/restart/...）
 *   GET /snap?run=X    SSE 快照流（迷你游戏视窗画面）
 *
 * 用法：node live_dashboard.js [端口]   （默认 8899，LIVE_PORT 环境变量可改）
 *
 * 实现要点：
 *   - 400ms 轮询 stat+增量读取（Windows 上 fs.watch 不可靠，仅作提示，不作依赖）
 *   - 事件带 id = 文件内行序号，客户端用 Last-Event-ID 断线续传
 *   - 快照文件可能被训练端环形截断（尺寸回退 → 发 snap_reset）
 *   - 已知限制：服务器中途重启后行号重新计数，页面需刷新（训练不受影响）
 */
const http = require('http');
const fs = require('fs');
const path = require('path');
const { spawn } = require('child_process');

const PORT = parseInt(process.argv[2] || process.env.LIVE_PORT || '8899', 10);
const ROOT = __dirname;
const LIVE_DIR = path.join(ROOT, 'outputs', 'live');
const MODELS_DIR = path.join(ROOT, 'models');
const GAME_DIR = path.join(ROOT, 'neon-survivor');
const POLL_MS = 400;
const EV_RING = 20000;                  // 内存环形：最近 2 万条事件
const SNAP_REPLAY_BYTES = 1.5 * 1024 * 1024;  // 快照连接时尾部回放字节数
const CHUNK = 256 * 1024;               // 增量读取块大小
const TAIL_LINES = 40;                  // 训练进程 stdout/stderr 尾部保留行数

/* ---------------- 训练进程管理（POST /train 拉起 node train_ga.js） ---------------- */
const train = { running: false, proc: null, stem: null, args: [], startedAt: 0, exitCode: null, stopRequested: false, stdout: [], stderr: [] };

function tailPush(arr, text) {
  const lines = text.replace(/\r/g, '').split('\n').filter(l => l.length > 0);
  arr.push(...lines);
  if (arr.length > TAIL_LINES) arr.splice(0, arr.length - TAIL_LINES);
}

function startTrain(body) {
  const g = parseInt(body.generations, 10);
  const p = parseInt(body.popSize, 10);
  const gs = parseInt(body.gamesPer, 10);
  const sd = parseInt(body.seed, 10);
  if (![g, p, gs, sd].every(Number.isInteger)) return { status: 400, body: { error: '代数/种群/局数/种子必须是整数' } };
  if (g < 1 || g > 1000) return { status: 400, body: { error: '代数需在 1~1000' } };
  if (p < 2 || p > 100) return { status: 400, body: { error: '种群大小需在 2~100' } };
  if (gs < 1 || gs > 10) return { status: 400, body: { error: '每个体局数需在 1~10' } };
  if (train.running) return { status: 409, body: { error: '已有训练进行中（可先停止）' } };

  const sigma0 = parseFloat(body.sigma0);   // 高级参数，非法时交给 train_ga.js 默认值
  const cross = parseFloat(body.cross);
  const stagnation = parseInt(body.stagnation, 10);
  const env = Object.assign({}, process.env, {
    LIVE_STEM: stemNow(),
    GA_SIGMA0: isNaN(sigma0) ? '' : String(sigma0),
    GA_CROSS: isNaN(cross) ? '' : String(cross),
    GA_STAGNATION: isNaN(stagnation) ? '' : String(stagnation),
  });
  // 传空串 env 会被 train_ga 的 parseFloat 判为 NaN → 走默认值，行为与 CLI 一致
  env.GA_SIGMA0 = env.GA_SIGMA0 || ''; env.GA_CROSS = env.GA_CROSS || ''; env.GA_STAGNATION = env.GA_STAGNATION || '';

  const args = [String(g), String(p), String(gs), String(sd)];
  if (body.snapshots) args.push('snapshots');
  const proc = spawn(process.execPath, ['train_ga.js', ...args], { cwd: ROOT, env, stdio: ['ignore', 'pipe', 'pipe'] });

  train.running = true; train.proc = proc; train.stem = env.LIVE_STEM; train.args = args;
  train.startedAt = Date.now(); train.exitCode = null; train.stopRequested = false;
  train.stdout = []; train.stderr = [];
  proc.stdout.on('data', d => tailPush(train.stdout, d.toString()));
  proc.stderr.on('data', d => tailPush(train.stderr, d.toString()));
  proc.on('error', (e) => { train.exitCode = -1; train.running = false; tailPush(train.stderr, 'spawn error: ' + e.message); });
  proc.on('exit', (code) => {
    // Windows 上被 kill 的进程 exit code 为 null → 用户主动停止视为正常结束（exit 0）
    train.exitCode = code != null ? code : (train.stopRequested ? 0 : -1);
    train.running = false; train.proc = null;
  });
  console.log(`[train] spawn train_ga.js ${args.join(' ')} (pid=${proc.pid}, stem=${train.stem})`);
  return { status: 200, body: { ok: true, stem: train.stem, pid: proc.pid } };
}

function stemNow() {
  const d = new Date();
  const pad = n => (n < 10 ? '0' : '') + n;
  return 'ga-' + d.getFullYear() + pad(d.getMonth() + 1) + pad(d.getDate()) + '-' +
    pad(d.getHours()) + pad(d.getMinutes()) + pad(d.getSeconds());
}

/* ---------------- 模型库 ---------------- */
const MODEL_NAME_RE = /^[a-zA-Z0-9_-]{1,64}$/;
const BUILTIN_MODELS = ['ga_best', 'rl_qtable', 'dqn_weights'];
// 各算法激活（设为默认实战）时写入的三件套：JSON + 浏览器内嵌 JS
const ACTIVATE_TARGETS = {
  ga:  { json: 'ga_best.json', js: 'ga-weights-data.js', global: 'GA_WEIGHTS_DATA' },
  rl:  { json: 'rl_qtable.json', js: 'rl-qtable-data.js', global: 'RL_QTABLE_DATA' },
  dqn: { json: 'dqn_weights.json', js: 'dqn-weights-data.js', global: 'DQN_WEIGHTS_DATA' },
};

function readModel(name) {
  if (!MODEL_NAME_RE.test(name)) return null;
  const p = path.join(MODELS_DIR, name + '.json');
  if (fs.existsSync(p)) return { path: p, source: 'saved' };
  if (BUILTIN_MODELS.includes(name)) {
    const bp = path.join(GAME_DIR, name + '.json');
    if (fs.existsSync(bp)) return { path: bp, source: 'builtin' };
  }
  return null;
}

function modelInfo(name, modelPath, source) {
  const info = { name, source, savedAt: 0, algorithm: '', bestScore: null, bestTime: null, championGen: null, generations: null };
  try { info.savedAt = fs.statSync(modelPath).mtimeMs; } catch (e) {}
  try {
    const m = JSON.parse(fs.readFileSync(modelPath, 'utf8'));
    if (m.meta) {
      info.algorithm = m.meta.algorithm || '';
      info.bestScore = m.meta.bestScore != null ? m.meta.bestScore : info.bestScore;
      info.bestTime = m.meta.bestTime != null ? m.meta.bestTime : info.bestTime;
      info.championGen = m.meta.championGen != null ? m.meta.championGen : info.championGen;
      info.generations = m.meta.generations != null ? m.meta.generations : info.generations;
    }
    if (m.training) {
      if (info.bestScore == null) info.bestScore = m.training.bestScore;
      if (info.bestTime == null) info.bestTime = m.training.bestTime;
      if (info.generations == null) info.generations = m.training.episodes;
    }
    if (!info.algorithm) info.algorithm = /^ga/.test(name) ? 'ga' : /^rl/.test(name) ? 'rl' : /^dqn/.test(name) ? 'dqn' : '';
  } catch (e) {}
  return info;
}

function listModels() {
  const out = [];
  try {
    for (const f of fs.readdirSync(MODELS_DIR)) {
      if (!f.endsWith('.json')) continue;
      const name = f.slice(0, -5);
      const p = path.join(MODELS_DIR, f);
      try { out.push(modelInfo(name, p, 'saved')); } catch (e) {}
    }
  } catch (e) {}
  for (const n of BUILTIN_MODELS) {
    const p = path.join(GAME_DIR, n + '.json');
    if (fs.existsSync(p)) out.push(modelInfo(n, p, 'builtin'));
  }
  out.sort((a, b) => b.savedAt - a.savedAt);
  return out;
}

function saveModel(body) {
  const runId = String(body.runId || '');
  const name = String(body.name || '');
  if (!/^[a-zA-Z0-9-]+$/.test(runId)) return { status: 400, body: { error: '非法运行 id' } };
  if (!MODEL_NAME_RE.test(name)) return { status: 400, body: { error: '名称仅允许字母/数字/下划线/连字符（1~64 字符）' } };
  if (BUILTIN_MODELS.includes(name)) return { status: 400, body: { error: '名称与内置模型冲突：' + BUILTIN_MODELS.join(', ') } };
  const src = path.join(LIVE_DIR, runId + '.champion.json');
  if (!fs.existsSync(src)) return { status: 404, body: { error: '该运行暂无冠军快照（可能训练中尚未保存过，或运行不存在）' } };
  fs.mkdirSync(MODELS_DIR, { recursive: true });
  fs.copyFileSync(src, path.join(MODELS_DIR, name + '.json'));
  console.log(`[models] save ${runId} → ${name}.json`);
  return { status: 200, body: { ok: true, name } };
}

function activateModel(body) {
  const name = String(body.name || '');
  const found = readModel(name);
  if (!found) return { status: 404, body: { error: '模型不存在：' + name } };
  let algo = '';
  try {
    const m = JSON.parse(fs.readFileSync(found.path, 'utf8'));
    algo = (m.meta && m.meta.algorithm) || (/^ga/.test(name) ? 'ga' : /^rl/.test(name) ? 'rl' : /^dqn/.test(name) ? 'dqn' : '');
    if (!algo) return { status: 400, body: { error: '无法识别模型算法（meta.algorithm 缺失）' } };
    const t = ACTIVATE_TARGETS[algo];
    if (!t) return { status: 400, body: { error: '不支持的算法：' + algo } };
    const payload = JSON.stringify(m);
    fs.writeFileSync(path.join(GAME_DIR, t.json), payload);
    fs.writeFileSync(path.join(GAME_DIR, 'js', t.js),
      '// 由仪表盘模型库自动生成：当前默认实战模型（浏览器 ?' + algo + '=1 模式加载，勿手改）\n' +
      'const ' + t.global + ' = ' + payload + ';\n');
    console.log(`[models] activate ${name} (${algo}) → ${t.json} + js/${t.js}`);
    return { status: 200, body: { ok: true, algorithm: algo, name } };
  } catch (e) {
    return { status: 500, body: { error: '模型文件解析失败：' + e.message } };
  }
}

/* ---------------- 静态文件服务 ---------------- */
const MIME = {
  '.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8',
  '.json': 'application/json; charset=utf-8', '.css': 'text/css; charset=utf-8',
  '.png': 'image/png', '.webp': 'image/webp', '.jpg': 'image/jpeg', '.jpeg': 'image/jpeg',
  '.svg': 'image/svg+xml', '.ico': 'image/x-icon', '.mp3': 'audio/mpeg', '.woff2': 'font/woff2',
  '.map': 'application/json',
};

function serveFile(res, filePath, contentType) {
  let data;
  try { data = fs.readFileSync(filePath); } catch (e) {
    res.writeHead(404, { 'Content-Type': 'text/plain; charset=utf-8' });
    res.end('not found');
    return;
  }
  res.writeHead(200, { 'Content-Type': contentType, 'Cache-Control': 'no-cache' });
  res.end(data);
}

const HTML = fs.readFileSync(path.join(__dirname, 'live_dashboard.html'), 'utf8');

/* ---------------- 运行状态 ---------------- */
// run = { stem, eventsPath, snapPath, evFd, snapFd, snapAvailable,
//         evState: {offset, pending}, snapState: {offset, pending},
//         evOrdinal, evRing, subs: Set, snapSubs: Set }
const runs = new Map();
const followEvents = new Set();   // 无 run 参数、等待第一个训练出现的事件流连接
const followSnaps = new Set();    // 同上，快照流连接

function createRun(stem) {
  const run = {
    stem,
    eventsPath: path.join(LIVE_DIR, stem + '.events.jsonl'),
    snapPath: path.join(LIVE_DIR, stem + '.snap.jsonl'),
    evFd: null, snapFd: null, snapAvailable: false,
    evState: { offset: 0, pending: '' },
    snapState: { offset: 0, pending: '' },
    evOrdinal: 0, evRing: [],
    subs: new Set(), snapSubs: new Set(),
  };
  try { run.evFd = fs.openSync(run.eventsPath, 'r'); } catch (e) { return null; }
  if (fs.existsSync(run.snapPath)) {
    try {
      run.snapFd = fs.openSync(run.snapPath, 'r');
      run.snapAvailable = true;
    } catch (e) { run.snapFd = null; }
  }
  runs.set(stem, run);
  return run;
}

function closeRun(run) {
  if (run.evFd) { try { fs.closeSync(run.evFd); } catch (e) {} }
  if (run.snapFd) { try { fs.closeSync(run.snapFd); } catch (e) {} }
}

/* ---------------- 增量读取 ---------------- */
/** 从 state.offset 读到 size，返回完整行数组；未终止的尾行留在 state.pending 下次拼接 */
function readLinesDelta(state, fd, size) {
  let data = state.pending;
  let off = state.offset;
  while (off < size) {
    const buf = Buffer.alloc(Math.min(CHUNK, size - off));
    let read = 0;
    while (read < buf.length) {
      const n = fs.readSync(fd, buf, read, buf.length - read, off + read);
      if (n <= 0) break;
      read += n;
    }
    data += buf.toString('utf8', 0, read);
    off += read;
  }
  state.offset = off;
  const lastNL = data.lastIndexOf('\n');
  if (lastNL === -1) { state.pending = data; return []; }
  state.pending = data.slice(lastNL + 1);
  return data.slice(0, lastNL + 1).split('\n').filter(l => l.length > 0);
}

/* ---------------- SSE ---------------- */
function sseHead(res) {
  res.writeHead(200, {
    'Content-Type': 'text/event-stream; charset=utf-8',
    'Cache-Control': 'no-cache',
    'Connection': 'keep-alive',
    'X-Accel-Buffering': 'no',
  });
  res.write('retry: 3000\n\n');
}

function sseData(res, id, json) {
  if (res.destroyed) return false;
  res.write((id != null ? 'id: ' + id + '\n' : '') + 'data: ' + json + '\n\n');
  return true;
}

/* ---------------- 轮询主循环 ---------------- */
function poll() {
  let entries = [];
  try { entries = fs.readdirSync(LIVE_DIR); } catch (e) { return; }
  const evNames = new Set(entries.filter(f => f.endsWith('.events.jsonl')));

  // 新增运行
  for (const f of evNames) {
    const stem = f.slice(0, -'.events.jsonl'.length);
    if (!runs.has(stem)) {
      const run = createRun(stem);
      if (!run) runs.delete(stem);
    }
  }
  // 清理已消失的运行
  for (const [stem, run] of runs) {
    if (!evNames.has(stem + '.events.jsonl')) { closeRun(run); runs.delete(stem); }
  }
  for (const run of runs.values()) pollRun(run);

  // "跟随最新"连接：挂到当前最新（mtime 最大）的运行上（事件流与快照流分别处理）
  if ((followEvents.size || followSnaps.size) && runs.size > 0) {
    let newest = null;
    for (const run of runs.values()) {
      let m = 0;
      try { m = fs.statSync(run.eventsPath).mtimeMs; } catch (e) {}
      if (!newest || m > newest.m) newest = { run, m };
    }
    if (newest) {
      const attach = (res, snap) => {
        if (res.destroyed) return;
        sseData(res, null, JSON.stringify({ t: 'attached', run: newest.run.stem }));
        if (snap) { replaySnap(res, newest.run); newest.run.snapSubs.add(res); }
        else { replayEvents(res, newest.run); newest.run.subs.add(res); }
      };
      for (const res of followEvents) { followEvents.delete(res); attach(res, false); }
      for (const res of followSnaps) { followSnaps.delete(res); attach(res, true); }
    }
  }
}

function pollRun(run) {
  // ---- 事件文件 ----
  let size;
  try { size = fs.fstatSync(run.evFd).size; } catch (e) { return; }
  if (size > run.evState.offset) {
    const lines = readLinesDelta(run.evState, run.evFd, size);
    for (const ln of lines) {
      let obj;
      try { obj = JSON.parse(ln); } catch (e) { continue; }
      run.evOrdinal++;
      run.evRing.push({ id: run.evOrdinal, obj });
      if (run.evRing.length > EV_RING) run.evRing.shift();
      const payload = JSON.stringify(obj);
      for (const res of run.subs) if (!sseData(res, run.evOrdinal, payload)) run.subs.delete(res);
    }
  }

  // ---- 快照文件 ----
  if (!run.snapFd) return;
  try { size = fs.fstatSync(run.snapFd).size; } catch (e) { return; }
  if (size < run.snapState.offset) {
    // 训练端环形截断：重置游标，通知客户端清空视窗
    run.snapState.offset = 0; run.snapState.pending = '';
    const payload = JSON.stringify({ t: 'snap_reset', at: Date.now(), reason: 'truncate' });
    for (const res of run.snapSubs) if (!sseData(res, null, payload)) run.snapSubs.delete(res);
  }
  if (size > run.snapState.offset) {
    const lines = readLinesDelta(run.snapState, run.snapFd, size);
    for (const ln of lines) {
      for (const res of run.snapSubs) if (!sseData(res, null, ln)) run.snapSubs.delete(res);
    }
  }
}

/* ---------------- 重放 ---------------- */
function replayEvents(res, run) {
  const lastId = parseInt(res._lastEventId || '0', 10) || 0;
  for (const { id, obj } of run.evRing) {
    if (id > lastId && !sseData(res, id, JSON.stringify(obj))) return;
  }
}

function replaySnap(res, run) {
  if (!run.snapFd) {
    sseData(res, null, JSON.stringify({ t: 'snap_reset', reason: 'nosnap' }));
    sseData(res, null, JSON.stringify({ t: 'snap_note', msg: '该运行未开启快照录制（训练时末位参数加 snapshots）' }));
    return;
  }
  sseData(res, null, JSON.stringify({ t: 'snap_reset', reason: 'subscribe' }));
  try {
    const size = fs.fstatSync(run.snapFd).size;
    if (size > 0) {
      const off = Math.max(0, size - SNAP_REPLAY_BYTES);
      const state = { offset: off, pending: '' };
      const lines = readLinesDelta(state, run.snapFd, size);
      // 找到最后一个 snap_ep 边界，从那里开始回放（保证整局连贯）
      let start = 0;
      for (let i = 0; i < lines.length; i++) {
        if (lines[i].includes('"t":"snap_ep"')) start = i;
      }
      for (let i = start; i < lines.length; i++) {
        if (!sseData(res, null, lines[i])) break;
      }
      run.snapState.offset = size;   // 后续增量从文件尾继续
      run.snapState.pending = '';
    }
  } catch (e) { /* 文件被截断等竞态：下一轮轮询会 snap_reset 自愈 */ }
}

/* ---------------- HTTP 路由 ---------------- */
function readBody(req) {
  return new Promise((resolve) => {
    let data = '';
    req.on('data', (c) => {
      data += c;
      if (data.length > 1e6) { req.destroy(); resolve({}); }
    });
    req.on('end', () => { try { resolve(JSON.parse(data || '{}')); } catch (e) { resolve({}); } });
    req.on('error', () => resolve({}));
  });
}

function sendJson(res, status, obj) {
  res.writeHead(status, { 'Content-Type': 'application/json; charset=utf-8' });
  res.end(JSON.stringify(obj));
}

const server = http.createServer((req, res) => {
  const url = new URL(req.url, 'http://localhost');
  const p = url.pathname;

  // ---- 训练控制 ----
  if (p === '/train' && req.method === 'POST') {
    readBody(req).then(body => {
      const r = startTrain(body);
      sendJson(res, r.status, r.body);
    });
    return;
  }
  if (p === '/train-status') {
    sendJson(res, 200, {
      running: train.running, stem: train.stem, args: train.args,
      startedAt: train.startedAt, elapsedSec: train.running ? Math.round((Date.now() - train.startedAt) / 1000) : 0,
      exitCode: train.exitCode, stdout: train.stdout.slice(-10), stderr: train.stderr.slice(-10),
    });
    return;
  }
  if (p === '/stop' && req.method === 'POST') {
    if (!train.running || !train.proc) { sendJson(res, 400, { error: '当前没有运行中的训练' }); return; }
    train.stopRequested = true;
    try { train.proc.kill(); } catch (e) {}
    console.log('[train] stop requested');
    sendJson(res, 200, { ok: true });
    return;
  }

  // ---- 模型库 ----
  if (p === '/models' && req.method === 'GET') { sendJson(res, 200, listModels()); return; }
  if (p === '/models/save' && req.method === 'POST') {
    readBody(req).then(body => { const r = saveModel(body); sendJson(res, r.status, r.body); });
    return;
  }
  if (p === '/models/activate' && req.method === 'POST') {
    readBody(req).then(body => { const r = activateModel(body); sendJson(res, r.status, r.body); });
    return;
  }
  const modelsMatch = p.match(/^\/models\/([^/]+)\.json$/);
  if (modelsMatch && req.method === 'GET') {
    const found = readModel(decodeURIComponent(modelsMatch[1]));
    if (!found) { sendJson(res, 404, { error: '模型不存在' }); return; }
    serveFile(res, found.path, MIME['.json']);
    return;
  }

  // ---- 游戏静态服务（模型库「实战」入口：/game/?ga=1&model=xxx）----
  if (p === '/game' || p === '/game/') {
    res.writeHead(301, { Location: '/game/index.html' + (url.search || '') });
    res.end();
    return;
  }
  if (p.startsWith('/game/')) {
    const rel = decodeURIComponent(p.slice('/game/'.length));
    const filePath = path.resolve(GAME_DIR, rel);
    if (!filePath.startsWith(GAME_DIR + path.sep) && filePath !== GAME_DIR) {
      res.writeHead(403); res.end('forbidden'); return;
    }
    if (fs.existsSync(filePath) && fs.statSync(filePath).isDirectory()) {
      res.writeHead(301, { Location: p + (p.endsWith('/') ? '' : '/') + 'index.html' });
      res.end();
      return;
    }
    serveFile(res, filePath, MIME[path.extname(filePath).toLowerCase()] || 'application/octet-stream');
    return;
  }

  if (p === '/') {
    res.setHeader('Content-Type', 'text/html; charset=utf-8');
    res.end(HTML);
    return;
  }

  if (url.pathname === '/runs') {
    const out = [];
    let entries = [];
    try { entries = fs.readdirSync(LIVE_DIR); } catch (e) {}
    for (const f of entries.filter(f => f.endsWith('.events.jsonl'))) {
      const p = path.join(LIVE_DIR, f);
      const item = { id: f.slice(0, -'.events.jsonl'.length), meta: null, mtime: 0, size: 0 };
      try {
        const stt = fs.statSync(p);
        item.mtime = stt.mtimeMs;
        item.size = stt.size;
        const first = fs.readFileSync(p, 'utf8').split('\n')[0];
        if (first) item.meta = JSON.parse(first);
      } catch (e) {}
      out.push(item);
    }
    out.sort((a, b) => b.mtime - a.mtime);
    res.setHeader('Content-Type', 'application/json; charset=utf-8');
    res.end(JSON.stringify(out));
    return;
  }

  if (url.pathname === '/events') {
    const stem = url.searchParams.get('run');
    sseHead(res);
    if (!stem) {
      // 跟随最新：先挂起，轮询里一旦有运行出现就自动挂上
      followEvents.add(res);
      sseData(res, null, JSON.stringify({ t: 'waiting', msg: '等待训练启动…（也可从右上角选择已有运行回放）' }));
      return;
    }
    let run = runs.get(stem);
    if (!run) run = createRun(stem);    // 服务器启动晚于训练：现场发现
    if (!run) {
      sseData(res, null, JSON.stringify({ t: 'error', msg: '未找到运行 ' + stem + '，请刷新运行列表' }));
      res.end();
      return;
    }
    res._lastEventId = parseInt(req.headers['last-event-id'] || '0', 10) || 0;
    replayEvents(res, run);
    run.subs.add(res);
    res.on('close', () => { run.subs.delete(res); });
    return;
  }

  if (url.pathname === '/snap') {
    const stem = url.searchParams.get('run');
    sseHead(res);
    if (!stem) {
      followSnaps.add(res);   // 快照流同样支持跟随最新（attach 后按快照订阅处理）
      sseData(res, null, JSON.stringify({ t: 'waiting', msg: '等待训练启动…' }));
      return;
    }
    let run = runs.get(stem);
    if (!run) run = createRun(stem);
    if (!run) {
      sseData(res, null, JSON.stringify({ t: 'error', msg: '未找到运行 ' + stem }));
      res.end();
      return;
    }
    replaySnap(res, run);
    run.snapSubs.add(res);
    res.on('close', () => { run.snapSubs.delete(res); });
    return;
  }

  if (url.pathname === '/favicon.ico') { res.writeHead(204); res.end(); return; }
  res.writeHead(404, { 'Content-Type': 'text/plain; charset=utf-8' });
  res.end('not found');
});

server.keepAliveTimeout = 0;   // 长连接 SSE 不被空闲超时掐断
setInterval(poll, POLL_MS);
// 心跳：防代理空闲超时
setInterval(() => {
  const hb = ':hb\n\n';
  for (const run of runs.values()) {
    for (const s of run.subs) { if (!s.destroyed) s.write(hb); }
    for (const s of run.snapSubs) { if (!s.destroyed) s.write(hb); }
  }
  for (const s of followEvents) { if (!s.destroyed) s.write(hb); }
  for (const s of followSnaps) { if (!s.destroyed) s.write(hb); }
}, 30000);

server.listen(PORT, () => {
  console.log(`⚡ 实时训练仪表盘 → http://localhost:${PORT}`);
  console.log(`   网页端可发起训练 / 停止 / 模型库实战（训练端独立，服务器重启不中断训练）`);
  console.log(`   命令行：node train_ga.js 30 16 3 20260731 snapshots`);
  console.log(`   回放：  http://localhost:${PORT}/?run=<运行id>`);
  console.log(`   游戏实战：http://localhost:${PORT}/game/?ga=1&model=<模型名>`);
});
server.on('error', (e) => {
  if (e.code === 'EADDRINUSE') {
    console.error(`端口 ${PORT} 已被占用——仪表盘很可能已在运行，直接打开浏览器访问 http://localhost:${PORT} 即可。`);
    console.error(`（若想重启它，先结束占用端口的进程，再重新执行 node live_dashboard.js）`);
  } else {
    console.error('服务器启动失败：', e);
  }
  process.exit(1);
});
