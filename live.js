'use strict';
/*
 * 实时可视化训练 · 训练侧事件发射器（live.js）
 *
 * 训练进程只做一件事：把事件追加进 JSONL 文件。不依赖仪表盘服务器——
 * 服务器没开时事件照常落盘，训练结束后可用 ?replay 回放整场。
 *
 *   outputs/live/<algo>-<时间戳>.events.jsonl  事件文件（小，全量重放）
 *   outputs/live/<algo>-<时间戳>.snap.jsonl    快照文件（大，环形截断防爆盘）
 *
 * 沙箱桥：attachSandbox() 在 vm.createContext 之前调用，
 * 训练脚本里无条件调用 __live.mark() / __live.snap()（关闭时是 no-op），
 * 保证开启/关闭时无头训练行为完全一致。
 */
const fs = require('fs');
const path = require('path');

const SNAP_EVERY = 6;              // 每 6 游戏秒一张快照（短局也能有几张）
const SNAP_MAX_PER_EP = 60;        // 单局快照上限（封顶 900 秒的超长局）
const SNAP_FILE_CAP = 128 * 1024 * 1024;  // 快照文件环形截断上限

const st = {
  on: false,
  snaps: false,
  eventsFd: null,
  snapFd: null,
  snapBytes: 0,
  ctx: null,          // 当前局上下文（mark 设置）
};

function pad(n) { return n < 10 ? '0' + n : '' + n; }
function timestamp() {
  const d = new Date();
  return d.getFullYear() + pad(d.getMonth() + 1) + pad(d.getDate()) + '-' +
    pad(d.getHours()) + pad(d.getMinutes()) + pad(d.getSeconds());
}

/** 开启记录。opts: {algo, args, snapshots, outDir, w, h}
 *  stem 默认 <algo>-<时间戳>；若设置了 LIVE_STEM 环境变量（仅 [a-zA-Z0-9-]，仪表盘
 *  拉起训练时传入），则用它作为运行 id——让仪表盘在文件出现前就能知道运行名。 */
function init(opts = {}) {
  const algo = opts.algo || 'train';
  st.outDir = opts.outDir || path.join(__dirname, 'outputs', 'live');
  fs.mkdirSync(st.outDir, { recursive: true });
  const envStem = process.env.LIVE_STEM;
  st.stem = (envStem && /^[a-zA-Z0-9-]+$/.test(envStem)) ? envStem : algo + '-' + timestamp();
  st.eventsFd = fs.openSync(path.join(st.outDir, st.stem + '.events.jsonl'), 'a');
  st.on = true;
  st.snaps = !!opts.snapshots;
  if (st.snaps) st.snapFd = fs.openSync(path.join(st.outDir, st.stem + '.snap.jsonl'), 'a');
  emit({
    t: 'meta', algo, args: opts.args || [], startTs: Date.now(),
    world: [opts.w || 1280, opts.h || 720],
    snapshots: st.snaps, snapEvery: SNAP_EVERY, snapMax: SNAP_MAX_PER_EP,
  });
  return {
    stem: st.stem,
    eventsPath: path.join(st.outDir, st.stem + '.events.jsonl'),
    snapPath: st.snaps ? path.join(st.outDir, st.stem + '.snap.jsonl') : null,
  };
}

/** 追加一行事件（events 文件） */
function emit(o) {
  if (!st.on || !st.eventsFd) return;
  fs.writeSync(st.eventsFd, JSON.stringify(o) + '\n');
}

/** 标记当前局上下文（snap_ep：客户端据此清空/复位迷你视窗） */
function mark(o) {
  if (!st.on) return;
  st.ctx = o || null;
  if (!st.snaps || !st.snapFd) return;
  // 注意：类型标记放最后——o 里的字段（如 t）不得覆盖它
  fs.writeSync(st.snapFd, JSON.stringify(Object.assign({}, o, { t: 'snap_ep' })) + '\n');
}

/** 追加一张游戏快照（snap 文件；超限时环形截断） */
function snap(o) {
  if (!st.on || !st.snaps || !st.snapFd || !st.ctx) return;
  const line = JSON.stringify(Object.assign({}, o, { t: 'snap' })) + '\n';
  st.snapBytes += Buffer.byteLength(line);
  if (st.snapBytes > SNAP_FILE_CAP) {
    fs.ftruncateSync(st.snapFd, 0);
    st.snapBytes = 0;
    fs.writeSync(st.snapFd, '{"t":"snap_reset","at":' + Date.now() + '}\n');
  }
  fs.writeSync(st.snapFd, line);
}

/** 把 __live 桥挂到沙箱上（在 vm.createContext 之前调用） */
function attachSandbox(sandbox) {
  sandbox.__live = { mark, snap };
  return sandbox;
}

function end() {
  if (st.eventsFd) { try { fs.closeSync(st.eventsFd); } catch (e) {} st.eventsFd = null; }
  if (st.snapFd) { try { fs.closeSync(st.snapFd); } catch (e) {} st.snapFd = null; }
  st.on = false;
}

module.exports = { init, emit, mark, snap, attachSandbox, end, SNAP_EVERY, SNAP_MAX_PER_EP };
