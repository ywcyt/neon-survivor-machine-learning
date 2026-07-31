'use strict';
/* ============ 启动 & 主循环 ============ */
(function () {
  const canvas = document.getElementById('game');
  const ctx = canvas.getContext('2d');
  let last = 0;
  let dpr = 1;

  function resize() {
    dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.floor(innerWidth * dpr);
    canvas.height = Math.floor(innerHeight * dpr);
    canvas.style.width = innerWidth + 'px';
    canvas.style.height = innerHeight + 'px';
    World.resize(innerWidth, innerHeight);
  }

  function frame(t) {
    requestAnimationFrame(frame);
    let rdt = (t - last) / 1000;
    last = t;
    if (!(rdt > 0) || rdt > 0.05) rdt = 0.016;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    Game.update(rdt);
    Game.render(ctx);
  }

  World.init();
  Input.init(canvas);
  UI.init();
  Game.init();
  resize();
  addEventListener('resize', resize);

  // ---- 联机大厅按钮 ----
  const bindTap = (el, fn) => {
    el.addEventListener('click', (e) => {
      e.preventDefault(); AudioSys.init(); AudioSys.resume(); AudioSys.uiClick(); fn();
    });
  };
  const serverIP = localStorage.getItem('ns_server_ip') || 'localhost';

  // 创建房间
  bindTap(document.getElementById('btn-host'), () => {
    document.getElementById('btn-host').style.display = 'none';
    document.getElementById('btn-join-show').style.display = 'none';
    const st = document.getElementById('lobby-status');
    st.textContent = '正在连接服务器…';
    if (!Net.createRoom(serverIP)) {
      st.textContent = '连接失败，请确认服务器已启动';
      document.getElementById('btn-host').style.display = '';
      document.getElementById('btn-join-show').style.display = '';
    }
  });

  // 显示加入输入框
  bindTap(document.getElementById('btn-join-show'), () => {
    document.getElementById('join-row').classList.remove('hidden');
    document.getElementById('room-input').focus();
  });

  // 加入房间
  bindTap(document.getElementById('btn-join-go'), () => {
    const code = document.getElementById('room-input').value.trim();
    if (code.length < 4) return;
    document.getElementById('join-row').classList.add('hidden');
    UI.setLobby('正在加入 ' + code.toUpperCase() + ' …');
    if (!Net.joinRoom(serverIP, code)) {
      UI.setLobby('连接失败，请确认服务器已启动');
    }
  });

  // 单人
  bindTap(document.getElementById('btn-solo'), () => {
    Net.mode = 'solo';
    Game.start();
  });

  // 主机开始按钮
  const hostStartBtn = document.createElement('button');
  hostStartBtn.className = 'btn small';
  hostStartBtn.textContent = '开始游戏';
  hostStartBtn.id = 'btn-host-start';
  hostStartBtn.style.display = 'none';
  document.querySelector('#screen-lobby .lobby-btns').appendChild(hostStartBtn);
  bindTap(hostStartBtn, () => { Game.startHost(); });

  // ---- Net 大厅回调 ----
  Net.onRoomCode = (code) => {
    document.getElementById('lobby-code-box').classList.remove('hidden');
    document.getElementById('lobby-code').textContent = code;
    UI.setLobby('等待客机加入…');
  };
  Net.onGuestJoined = () => {
    UI.setLobby('客机已加入 ✓', true);
    hostStartBtn.style.display = '';
  };
  Net.onJoined = () => {
    UI.setLobby('已加入房间 ✓', true);
  };
  Net.onError = (msg) => {
    UI.setLobby('错误: ' + msg);
    document.getElementById('btn-host').style.display = '';
    document.getElementById('btn-join-show').style.display = '';
  };
  Net.onDisconnect = () => {
    UI.setLobby('连接断开，请重试');
    document.getElementById('btn-host').style.display = '';
    document.getElementById('btn-join-show').style.display = '';
    document.getElementById('lobby-code-box').classList.add('hidden');
    hostStartBtn.style.display = 'none';
  };
  // 客机收到开始信号
  const origGameStart = Net.onGameStart;
  Net.onGameStart = (seed) => {
    if (origGameStart) origGameStart(seed);
    UI.setLobby('游戏开始！');
  };

  UI.showLobby();
  requestAnimationFrame((t) => { last = t; requestAnimationFrame(frame); });

  /* 无头冒烟测试钩子: index.html?autotest=1[&ticks=N] */
  if (location.search.includes('autotest')) {
    setTimeout(() => {
      try {
        const m = location.search.match(/ticks=(\d+)/);
        const SIM = m ? +m[1] : 14000;
        const god = !location.search.includes('mortal');
        Game.start();
        if (god) { player.maxHp = 1e9; player.hp = 1e9; }
        let ang = 0;
        Input.getMove = () => ({ x: Math.cos(ang), y: Math.sin(ang) });
        let restarted = false;
        for (let i = 0; i < SIM; i++) {
          if (i % 50 === 0) ang += U.rand(-1.6, 1.6);
          if (god && i % 240 === 0) Game.gainXP(60);
          Game.update(1 / 60);
          if (Game.state === 'levelup') UI.pickByIndex((Math.random() * 3) | 0);
          if (Game.state === 'over') {
            if (restarted) break;
            restarted = true;
            Game.start();
          }
          if (i % 120 === 0) Game.render(ctx);
        }
        Game.render(ctx);
        // 像素统计：验证画面非黑屏且色彩丰富
        const img = ctx.getImageData(0, 0, canvas.width, canvas.height).data;
        let lit = 0, bright = 0, colored = 0;
        for (let i = 0; i < img.length; i += 40) {
          const r = img[i], g = img[i + 1], b = img[i + 2];
          const mx = Math.max(r, g, b);
          if (mx > 20) lit++;
          if (mx > 150) bright++;
          if (Math.abs(r - b) > 40 || Math.abs(g - b) > 40 || Math.abs(r - g) > 40) colored++;
        }
        const tot = img.length / 40;
        console.log('PIXELS lit=' + (lit / tot * 100).toFixed(1) + '%' +
          ' bright=' + (bright / tot * 100).toFixed(1) + '%' +
          ' colored=' + (colored / tot * 100).toFixed(1) + '%');
        console.log('AUTOTEST OK time=' + Game.time.toFixed(1) +
          ' wave=' + Game.wave + ' state=' + Game.state +
          ' kills=' + Game.kills + ' score=' + Game.score +
          ' level=' + (player ? player.level : 0) +
          ' weapons=' + (player ? player.weapons.length : 0) +
          ' enemies=' + enemies.length +
          ' restarted=' + restarted);
      } catch (err) {
        console.error('AUTOTEST FAIL: ' + err.stack);
      }
    }, 500);
  }

  /* 模型库「实战」入口（algo=auto，?model=<模型名>，仪表盘模型库按钮生成）：
   * 读模型内容自动识别算法，再重定向到对应模式（?ga=1 / ?rl=1 / ?dqn=1 & model=…）。
   * 注意：现有 ?ga / ?rl / ?dqn 是子串匹配，模型名可能含这些字母，故 auto 模式下屏蔽它们。 */
  const isAutoMode = location.search.includes('algo=auto');
  if (isAutoMode && location.search.includes('model=')) {
    const mm = location.search.match(/model=([^&]+)/);
    const name = mm ? decodeURIComponent(mm[1]) : '';
    const ticks = (location.search.match(/ticks=(\d+)/) || [])[1] || '';
    const go = (algo) => location.replace('/game/?' + algo + '=1&model=' + encodeURIComponent(name) +
      (ticks ? '&ticks=' + ticks : ''));
    if (/^[a-zA-Z0-9_-]{1,64}$/.test(name)) {
      fetch('/models/' + encodeURIComponent(name) + '.json', { cache: 'no-store' })
        .then(r => (r.ok ? r.json() : null))
        .then((data) => {
          const algo = (data && data.meta && ['ga', 'rl', 'dqn'].includes(data.meta.algorithm)) ? data.meta.algorithm
            : (data && data.q) ? 'rl' : (data && data.W) ? 'ga' : null;
          go(algo || 'ga');
        })
        .catch(() => go('ga'));
    } else {
      go('ga');
    }
  }

  /* 观看模式主循环：一帧真实游戏时间 + 一帧渲染，60fps 实时观看 AI 打游戏。
   * 之前的同步快进循环会让页面打开瞬间就跳到结算画面，看起来像"AI 直接死亡"。 */
  function runWatchLoop(SIM, onLevelUp, onFinish) {
    let i = 0;
    const step = () => {
      if (i >= SIM) { onFinish(i); return; }
      Game.update(1 / 60);
      if (Game.state === 'levelup') {
        onLevelUp();
      } else {
        if (Game.state === 'over') i = SIM; else i++;
      }
      Game.render(ctx);
      requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
  }

  /* 观看训练好的 RL Agent 游玩: index.html?rl=1[&ticks=N]
   * 训练方法：node train_rl.js（生成 js/rl-qtable-data.js + rl_qtable.json）
   * 也可以把 rl_qtable.json 放到同目录下（HTTP 服务时 fetch 兜底）。
   */
  if (!isAutoMode && location.search.includes('rl')) {
    setTimeout(async () => {
      try {
        const m = location.search.match(/ticks=(\d+)/);
        const SIM = m ? +m[1] : 180000;   // 默认上限 50 分钟
        let loaded = false, modelName = null;
        // 模型库指定模型优先（仪表盘「实战」入口：?rl=1&model=<模型名>）
        const mp = location.search.match(/model=([^&]+)/);
        if (mp) {
          const nm = decodeURIComponent(mp[1]);
          if (/^[a-zA-Z0-9_-]{1,64}$/.test(nm)) {
            try {
              const resp = await fetch('/models/' + encodeURIComponent(nm) + '.json', { cache: 'no-store' });
              if (resp.ok) {
                const data = await resp.json();
                if (data && data.q) { loaded = RLAgent.fromJSON(data); modelName = nm; }
              }
            } catch (e) { /* file:// 打开时无 fetch，回退内置 Q 表 */ }
          }
        }
        if (!loaded && typeof RL_QTABLE_DATA !== 'undefined' && RL_QTABLE_DATA && RL_QTABLE_DATA.q) {
          loaded = RLAgent.fromJSON(RL_QTABLE_DATA);
        }
        if (!loaded) {
          try {
            const resp = await fetch('rl_qtable.json', { cache: 'no-store' });
            if (resp.ok) {
              loaded = RLAgent.fromJSON(await resp.json());
            }
          } catch (e) { /* file:// 打开时无 fetch，回退随机游走 */ }
        }

        DataLogger.silent = true;   // 观看模式：不下载 CSV、不覆盖个人纪录
        Game.start();
        if (loaded) {
          RLAgent.eps = 0;   // 纯利用
          Input.setExternalController(makeRLController(RLAgent, 4));
          UI.announce('RL Agent 已加载 Q 表（ε=0）' + (modelName ? ' · 模型 ' + modelName : ''));
          console.log('RL: qtable loaded, q=' + RLAgent.q.length + (modelName ? ', model=' + modelName : ''));
        } else {
          let ang = Math.random() * TAU;
          Input.setExternalController(() => {
            if (i % 50 === 0) ang += U.rand(-1.6, 1.6);
            return { x: Math.cos(ang), y: Math.sin(ang), dash: Math.random() < 0.02 };
          });
          UI.announce('未找到 Q 表，随机游走演示');
          console.warn('RL: qtable not found, falling back to random walk');
        }

        runWatchLoop(SIM, () => {
          UI.pickByIndex((Math.random() * 3) | 0);
        }, (frames) => {
          Game.render(ctx);
          Input.clearExternalController();
          // 演示结束收尾：若游戏仍存活，直接进入 Game Over 画面
          if (Game.state === 'playing') {
            Game.state = 'over';
            Game.timeScale = 1;
            UI.showGameOver({
              time: Game.time, wave: Game.wave, level: player ? player.level : 0,
              kills: Game.kills, maxCombo: Game.maxCombo || 0,
              score: Game.score, best: Game.best ? Game.best.score : 0,
            }, false);
          }
          console.log('RL DEMO mode=' + (loaded ? 'trained' : 'random') +
            ' time=' + Game.time.toFixed(1) + 's wave=' + Game.wave +
            ' score=' + Game.score + ' kills=' + Game.kills +
            ' level=' + (player ? player.level : 0) + ' frames=' + frames);
        });
      } catch (err) {
        console.error('RL MODE FAIL: ' + err.stack);
      }
    }, 400);
  }

  /* 观看遗传算法冠军 AI 游戏：index.html?ga=1[&ticks=N]
   * 训练方法：node train_ga.js（生成 js/ga-weights-data.js + ga_best.json） */
  if (!isAutoMode && location.search.includes('ga')) {
    setTimeout(async () => {
      try {
        const m = location.search.match(/ticks=(\d+)/);
        const SIM = m ? +m[1] : 180000;
        let loaded = false, loadedMeta = null, modelName = null;
        GAAgent.init();
        // 模型库指定模型优先（仪表盘「实战」入口：?ga=1&model=<模型名>）
        const mp = location.search.match(/model=([^&]+)/);
        if (mp) {
          const nm = decodeURIComponent(mp[1]);
          if (/^[a-zA-Z0-9_-]{1,64}$/.test(nm)) {
            try {
              const resp = await fetch('/models/' + encodeURIComponent(nm) + '.json', { cache: 'no-store' });
              if (resp.ok) {
                const data = await resp.json();
                if (data && data.W) { loaded = GAAgent.fromJSON(data); loadedMeta = data.meta || null; modelName = nm; }
              }
            } catch (e) { /* file:// 打开时无 fetch，回退内置权重 */ }
          }
        }
        if (!loaded && typeof GA_WEIGHTS_DATA !== 'undefined' && GA_WEIGHTS_DATA && GA_WEIGHTS_DATA.W) {
          loaded = GAAgent.fromJSON(GA_WEIGHTS_DATA);
          loadedMeta = GA_WEIGHTS_DATA.meta || null;
        }
        if (!loaded) {
          try {
            const resp = await fetch('ga_best.json', { cache: 'no-store' });
            if (resp.ok) {
              const data = await resp.json();
              loaded = GAAgent.fromJSON(data);
              loadedMeta = data.meta || null;
            }
          } catch (e) { /* file:// 打开时无 fetch，回退随机游走 */ }
        }

        DataLogger.silent = true;   // 观看模式：不下载 CSV、不覆盖个人纪录
        Game.start();
        if (loaded) {
          Input.setExternalController(makeGAController(GAAgent, 4));
          const champGen = loadedMeta && loadedMeta.championGen != null ? loadedMeta.championGen : '?';
          UI.announce('遗传算法冠军已加载（第 ' + champGen + ' 代）' + (modelName ? ' · 模型 ' + modelName : ''));
          console.log('GA: champion loaded, champGen=' + champGen + (modelName ? ', model=' + modelName : ''));
        } else {
          let ang = Math.random() * TAU;
          Input.setExternalController(() => {
            if (i % 50 === 0) ang += U.rand(-1.6, 1.6);
            return { x: Math.cos(ang), y: Math.sin(ang), dash: Math.random() < 0.02 };
          });
          UI.announce('未找到 GA 冠军，随机游走演示');
          console.warn('GA: champion not found, falling back to random walk');
        }

        runWatchLoop(SIM, () => {
          // 升级三选一：模型携带的升级网络决策（老模型无 up 字段 → 回退随机）
          const upIdx = GAAgent.pickLevelUp(Game.getState());
          UI.pickByIndex(upIdx < 0 ? (Math.random() * 3) | 0 : upIdx);
        }, (frames) => {
          Game.render(ctx);
          Input.clearExternalController();
          // 演示结束收尾：若游戏仍存活，直接进入 Game Over 画面。
          // 否则页面会留下一盘活棋给玩家——看起来像"AI 没接管、自己在操作"
          if (Game.state === 'playing') {
            Game.state = 'over';
            Game.timeScale = 1;
            UI.showGameOver({
              time: Game.time, wave: Game.wave, level: player ? player.level : 0,
              kills: Game.kills, maxCombo: Game.maxCombo || 0,
              score: Game.score, best: Game.best ? Game.best.score : 0,
            }, false);
          }
          console.log('GA DEMO mode=' + (loaded ? 'champion' : 'random') +
            ' time=' + Game.time.toFixed(1) + 's wave=' + Game.wave +
            ' score=' + Game.score + ' kills=' + Game.kills +
            ' level=' + (player ? player.level : 0) + ' frames=' + frames);
        });
      } catch (err) {
        console.error('GA MODE FAIL: ' + err.stack);
      }
    }, 400);
  }

  /* 观看 DQN Agent 游玩：index.html?dqn=1[&ticks=N][&model=模型名]
   * 训练方法：node train_dqn.js（生成 js/dqn-weights-data.js + dqn_weights.json）
   * 模型库实战：仪表盘以 /game/?dqn=1&model=<模型名> 打开。 */
  if (!isAutoMode && location.search.includes('dqn')) {
    setTimeout(async () => {
      try {
        const m = location.search.match(/ticks=(\d+)/);
        const SIM = m ? +m[1] : 180000;
        let loaded = false, modelName = null;
        const mp = location.search.match(/model=([^&]+)/);
        if (mp) {
          const nm = decodeURIComponent(mp[1]);
          if (/^[a-zA-Z0-9_-]{1,64}$/.test(nm)) {
            try {
              const resp = await fetch('/models/' + encodeURIComponent(nm) + '.json', { cache: 'no-store' });
              if (resp.ok) {
                const data = await resp.json();
                if (data && data.W) { loaded = DQNAgent.fromJSON(data); modelName = nm; }
              }
            } catch (e) { /* file:// 打开时无 fetch，回退内置权重 */ }
          }
        }
        if (!loaded && typeof DQN_WEIGHTS_DATA !== 'undefined' && DQN_WEIGHTS_DATA && DQN_WEIGHTS_DATA.W) {
          loaded = DQNAgent.fromJSON(DQN_WEIGHTS_DATA);
        }
        if (!loaded) {
          try {
            const resp = await fetch('dqn_weights.json', { cache: 'no-store' });
            if (resp.ok) loaded = DQNAgent.fromJSON(await resp.json());
          } catch (e) { /* file:// 打开时无 fetch，回退随机游走 */ }
        }

        DataLogger.silent = true;   // 观看模式：不下载 CSV、不覆盖个人纪录
        Game.start();
        if (loaded) {
          DQNAgent.eps = 0;   // 纯利用
          Input.setExternalController(makeDQNController(DQNAgent, 4));
          UI.announce('DQN Agent 已加载（ε=0）' + (modelName ? ' · 模型 ' + modelName : ''));
          console.log('DQN: weights loaded' + (modelName ? ', model=' + modelName : ''));
        } else {
          let ang = Math.random() * TAU;
          Input.setExternalController(() => {
            if (i % 50 === 0) ang += U.rand(-1.6, 1.6);
            return { x: Math.cos(ang), y: Math.sin(ang), dash: Math.random() < 0.02 };
          });
          UI.announce('未找到 DQN 权重，随机游走演示');
          console.warn('DQN: weights not found, falling back to random walk');
        }

        runWatchLoop(SIM, () => {
          UI.pickByIndex((Math.random() * 3) | 0);
        }, (frames) => {
          Game.render(ctx);
          Input.clearExternalController();
          // 演示结束收尾：若游戏仍存活，直接进入 Game Over 画面
          if (Game.state === 'playing') {
            Game.state = 'over';
            Game.timeScale = 1;
            UI.showGameOver({
              time: Game.time, wave: Game.wave, level: player ? player.level : 0,
              kills: Game.kills, maxCombo: Game.maxCombo || 0,
              score: Game.score, best: Game.best ? Game.best.score : 0,
            }, false);
          }
          console.log('DQN DEMO mode=' + (loaded ? 'trained' : 'random') +
            ' time=' + Game.time.toFixed(1) + 's wave=' + Game.wave +
            ' score=' + Game.score + ' kills=' + Game.kills +
            ' level=' + (player ? player.level : 0) + ' frames=' + frames);
        });
      } catch (err) {
        console.error('DQN MODE FAIL: ' + err.stack);
      }
    }, 400);
  }
})();
