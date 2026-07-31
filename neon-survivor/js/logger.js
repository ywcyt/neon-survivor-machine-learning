'use strict';
/* ============ 数据记录器（ML 数据采集） ============ */
const DataLogger = {
  records: [],   // 每秒一行状态记录（→ CSV）
  events: [],    // 离散事件：升级决策等（→ JSON，项目 E 用）
  _timer: 0,
  _interval: 1.0,  // 每秒记录一次
  _pendingLvlUp: null,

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

  // 升级展示时记录决策前状态 + 三张候选卡（chosen 稍后由 commitLevelUp 补齐）
  prepareLevelUp(state, options) {
    this._pendingLvlUp = {
      state,
      options: options.map(o => ({ kind: o.kind, key: o.key })),
    };
  },

  commitLevelUp(chosenIdx) {
    if (!this._pendingLvlUp) return;
    this.events.push({
      type: 'levelup',
      time: Game.time,
      ...this._pendingLvlUp,
      chosen: chosenIdx, // 玩家选了第几张（0/1/2）
    });
    this._pendingLvlUp = null;
  },

  // 一次性记录升级决策（外部调用；游戏流程内部用 prepareLevelUp + commitLevelUp）
  logLevelUp(state, options, chosenIdx) {
    this.events.push({
      type: 'levelup',
      time: Game.time,
      state,
      options: options.map(o => ({ kind: o.kind, key: o.key })),
      chosen: chosenIdx,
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
    if (this.silent || this.records.length === 0) return;   // silent：AI 观看/演示模式不触发下载
    this.download(filename || `neon-survivor-${Date.now()}.csv`, this.exportCSV(), 'text/csv');
  },

  downloadEvents(filename) {
    if (this.silent) return;
    this.download(filename || `neon-survivor-${Date.now()}.events.json`, this.exportEventsJSON(), 'application/json');
  },
};
