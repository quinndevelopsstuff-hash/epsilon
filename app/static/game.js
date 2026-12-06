// Game page: polls /api/state once per second and renders the stats, shop (Stage 1 and 2),
// exploration slider, and one card per agent: its game, what it has learned there (machine
// estimates for slots; play grid, agreement and bet table for blackjack) and its learning curve.
(function () {
  "use strict";
  const csrf = document.querySelector('meta[name="csrf-token"]').content;
  const $ = (id) => document.getElementById(id);
  const money = (v) => (v < 0 ? "-$" : "$") + Math.abs(v).toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 });
  const signed = (v) => (v > 0 ? "+" : "") + money(v);
  const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  const mmss = (s) => { const t = Math.round(s); return Math.floor(t / 60) + ":" + String(t % 60).padStart(2, "0"); };
  const duration = (s) => {
    const t = Math.round(s), h = Math.floor(t / 3600), m = Math.floor((t % 3600) / 60);
    if (h) return h + "h " + m + "m";
    if (m) return m + "m " + (t % 60) + "s";
    return (t % 60) + "s";
  };

  let state = null;
  let failures = 0;

  async function post(url, body) {
    const r = await fetch(url, {
      method: "POST", credentials: "same-origin",
      headers: { "X-CSRF-Token": csrf, "Content-Type": "application/json" },
      body: JSON.stringify(body || {}),
    });
    let data = {};
    try { data = await r.json(); } catch (e) { /* non-JSON error page */ }
    return { ok: r.ok, status: r.status, data };
  }

  // ---------- learning curve chart (one per agent) ----------
  const PAD = { l: 44, r: 12, t: 10, b: 26 };
  function niceTicks(lo, hi, n) {
    const span = hi - lo || 1;
    const step0 = span / n, mag = Math.pow(10, Math.floor(Math.log10(step0)));
    const step = [1, 2, 2.5, 5, 10].map((k) => k * mag).find((s) => span / s <= n) || 10 * mag;
    const out = [];
    for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) out.push(+v.toFixed(10));
    return out;
  }
  class Curve {
    constructor(canvas, tip) {
      this.canvas = canvas; this.tip = tip; this.points = []; this.hover = null; this.unit = "spins";
      const onHover = (ev) => this.onHover(ev);
      canvas.addEventListener("mousemove", onHover);
      canvas.addEventListener("touchstart", onHover, { passive: true });
      canvas.addEventListener("touchmove", onHover, { passive: true });
      canvas.addEventListener("mouseleave", () => this.clearHover());
      canvas.addEventListener("touchend", () => setTimeout(() => this.clearHover(), 1500));
    }
    layout() {
      const pts = this.points, w = this.canvas.clientWidth, h = this.canvas.clientHeight;
      const xs = pts.map((p) => p[0]), ys = pts.map((p) => p[1]);
      const xMin = xs.length ? xs[0] : 0, xMax = xs.length ? Math.max(xs[xs.length - 1], xMin + 1) : 1;
      let yMin = Math.min(0.6, ...ys), yMax = Math.max(1.4, ...ys);
      const yTicks = niceTicks(yMin, yMax, 5);
      yMin = Math.min(yMin, yTicks[0]); yMax = Math.max(yMax, yTicks[yTicks.length - 1]);
      const x = (v) => PAD.l + ((v - xMin) / (xMax - xMin)) * (w - PAD.l - PAD.r);
      const y = (v) => PAD.t + (1 - (v - yMin) / (yMax - yMin)) * (h - PAD.t - PAD.b);
      return { w, h, x, y, yTicks, xTicks: niceTicks(xMin, xMax, Math.max(2, Math.floor(w / 110))) };
    }
    draw() {
      const c = this.canvas, pts = this.points, dpr = window.devicePixelRatio || 1;
      const w = c.clientWidth, h = c.clientHeight;
      if (!w || !h) return;
      if (c.width !== Math.round(w * dpr) || c.height !== Math.round(h * dpr)) { c.width = Math.round(w * dpr); c.height = Math.round(h * dpr); }
      const ctx = c.getContext("2d");
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, w, h);
      const L = this.layout();
      const text2 = css("--text-2"), grid = css("--grid"), accent = css("--accent"), surface = css("--surface");
      ctx.font = "12px system-ui, sans-serif"; ctx.fillStyle = text2; ctx.lineWidth = 1;
      ctx.textAlign = "right"; ctx.textBaseline = "middle";
      for (const t of L.yTicks) {
        ctx.strokeStyle = grid;
        ctx.beginPath(); ctx.moveTo(PAD.l, Math.round(L.y(t)) + 0.5); ctx.lineTo(w - PAD.r, Math.round(L.y(t)) + 0.5); ctx.stroke();
        ctx.fillText("$" + t.toFixed(2), PAD.l - 6, L.y(t));
      }
      ctx.strokeStyle = text2; ctx.setLineDash([4, 4]);
      ctx.beginPath(); ctx.moveTo(PAD.l, L.y(1)); ctx.lineTo(w - PAD.r, L.y(1)); ctx.stroke();
      ctx.setLineDash([]);
      ctx.textAlign = "center"; ctx.textBaseline = "top";
      for (const t of L.xTicks) ctx.fillText(t >= 1000 ? (t / 1000).toLocaleString() + "k" : String(t), L.x(t), h - PAD.b + 6);
      if (pts.length < 2) {
        ctx.textBaseline = "middle";
        ctx.fillText("The curve appears after a few hundred " + this.unit + ".", w / 2, h / 2);
        return;
      }
      ctx.strokeStyle = accent; ctx.lineWidth = 2; ctx.lineJoin = "round";
      ctx.beginPath();
      pts.forEach((p, i) => (i ? ctx.lineTo(L.x(p[0]), L.y(p[1])) : ctx.moveTo(L.x(p[0]), L.y(p[1]))));
      ctx.stroke();
      const idx = this.hover != null && this.hover < pts.length ? this.hover : pts.length - 1;
      const p = pts[idx];
      if (this.hover != null) {
        ctx.strokeStyle = text2; ctx.lineWidth = 1;
        ctx.beginPath(); ctx.moveTo(L.x(p[0]), PAD.t); ctx.lineTo(L.x(p[0]), h - PAD.b); ctx.stroke();
      }
      ctx.fillStyle = accent; ctx.strokeStyle = surface; ctx.lineWidth = 2;
      ctx.beginPath(); ctx.arc(L.x(p[0]), L.y(p[1]), 4.5, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
    }
    onHover(ev) {
      if (this.points.length < 2) return;
      const rect = this.canvas.getBoundingClientRect();
      const mx = (ev.touches ? ev.touches[0].clientX : ev.clientX) - rect.left;
      const L = this.layout();
      let best = 0, bestD = Infinity;
      this.points.forEach((p, i) => { const d = Math.abs(L.x(p[0]) - mx); if (d < bestD) { bestD = d; best = i; } });
      this.hover = best;
      const p = this.points[best], tip = this.tip;
      tip.hidden = false;
      tip.textContent = p[0].toLocaleString() + " " + this.unit + " · $" + p[1].toFixed(3) + " per $1";
      tip.style.left = Math.min(Math.max(L.x(p[0]) - tip.offsetWidth / 2, 0), rect.width - tip.offsetWidth) + "px";
      tip.style.top = Math.max(L.y(p[1]) - tip.offsetHeight - 10, 0) + "px";
      this.draw();
    }
    clearHover() { this.hover = null; this.tip.hidden = true; this.draw(); }
  }

  // ---------- agent cards ----------
  const BAR_MAX = 1.6; // x-axis max (return per $1); estimates above are clamped
  const agentsEl = $("agents");
  const agentViews = [];
  function makeAgentView(slot) {
    const node = $("agent-tpl").content.firstElementChild.cloneNode(true);
    agentsEl.appendChild(node);
    const q = (sel) => node.querySelector(sel);
    const view = {
      node, slot, game: null,
      machines: q(".machines"),
      curve: new Curve(q("canvas"), q(".tip")),
      grids: q(".bj-grids"), basic: q(".bj-basic"), compare: q(".bj-compare"),
      betBody: q(".bet-table tbody"),
    };
    node.querySelectorAll(".seg-btn").forEach((b) => b.addEventListener("click", () => assign(view, b.dataset.game)));
    q(".retrain-btn").addEventListener("click", () => retrainAgent(view));
    view.compare.addEventListener("change", () => { if (state) renderAgents(state); });
    agentViews.push(view);
    return view;
  }

  // Blackjack play grid: rows of player totals, columns of dealer upcards 2..A.
  const UPCARDS = ["2", "3", "4", "5", "6", "7", "8", "9", "10", "A"];
  function gridTable(caption, rows, firstTotal, prefix, compareRows) {
    const t = document.createElement("table");
    t.className = "bj-grid";
    const cap = document.createElement("caption"); cap.textContent = caption; t.appendChild(cap);
    const head = t.createTHead().insertRow();
    const corner = document.createElement("th"); corner.textContent = ""; head.appendChild(corner);
    for (const u of UPCARDS) { const th = document.createElement("th"); th.scope = "col"; th.textContent = u; head.appendChild(th); }
    const body = t.createTBody();
    rows.forEach((row, i) => {
      const tr = body.insertRow();
      const th = document.createElement("th"); th.scope = "row"; th.textContent = prefix + (firstTotal + i); tr.appendChild(th);
      row.forEach((c, j) => {
        const td = tr.insertCell();
        td.textContent = c;
        td.className = "cell-" + c.toLowerCase();
        if (compareRows && compareRows[i][j] !== c) { td.classList.add("diff"); td.title = "Basic strategy: " + compareRows[i][j]; }
      });
    });
    return t;
  }
  function renderGrids(el, grid, compareGrid) {
    const key = JSON.stringify([grid, compareGrid]);
    if (el.dataset.key === key) return;
    el.dataset.key = key;
    el.textContent = "";
    el.append(gridTable("Hard totals", grid.hard, 5, "", compareGrid && compareGrid.hard),
              gridTable("Soft totals (with an ace counted as 11)", grid.soft, 13, "A+", compareGrid && compareGrid.soft));
    // soft rows read better as A+2 .. A+9
    el.querySelectorAll("table:last-child tbody th").forEach((th, i) => { th.textContent = "A+" + (i + 2); });
  }
  function renderBetTable(view, bj) {
    const panel = view.node.querySelector(".bet-panel");
    panel.hidden = !bj.counting;
    if (!bj.counting) return;
    const c = bj.count;
    view.node.querySelector(".bj-count").textContent = c ?
      "Running count " + (c.running > 0 ? "+" : "") + c.running + " · true count " + (c.true > 0 ? "+" : "") + c.true +
      " · " + c.decks_left + " decks left in the shoe" : "The count appears once it has played a hand.";
    view.node.querySelector(".bj-practice").textContent = "Bets 1× or up to " + bj.spread + "× (RAM). " +
      (bj.practice_per_hand ? bj.practice_per_hand + " free practice hands after every real hand (GPU) train the " +
        "estimates: " + bj.practice.toLocaleString() + " so far." : "GPU adds free practice hands that train the estimates.") +
      " Sits out (no bet) where the estimate is 0 or below: " + bj.watched.toLocaleString() + " hands so far.";
    const body = view.betBody;
    if (body.rows.length !== bj.bet_table.length) {
      body.textContent = "";
      for (let i = 0; i < bj.bet_table.length; i++) { const tr = body.insertRow(); for (let k = 0; k < 4; k++) tr.insertCell(); }
    }
    bj.bet_table.forEach((b, i) => {
      const cells = body.rows[i].cells;
      cells[0].textContent = b.bucket;
      cells[1].textContent = b.multiplier ? b.multiplier + "×" : "sit out"; cells[1].className = "num" + (b.multiplier > 1 ? " big" : "");
      cells[2].textContent = b.hands ? (b.estimate > 0 ? "+" : "") + (b.estimate * 100).toFixed(1) + "%" : "–";
      cells[2].className = "num " + (b.hands ? (b.estimate > 0 ? "pos" : "neg") : "muted");
      cells[3].textContent = b.hands.toLocaleString(); cells[3].className = "num muted";
    });
  }
  function renderMachines(el, machines) {
    if (el.children.length !== machines.length) {
      el.textContent = "";
      for (const m of machines) {
        const row = document.createElement("div");
        row.className = "machine";
        const name = document.createElement("span"); name.className = "name"; name.textContent = "Machine " + m.id;
        const track = document.createElement("div"); track.className = "track";
        const bar = document.createElement("div"); bar.className = "bar";
        const be = document.createElement("div"); be.className = "breakeven"; be.title = "Break-even: $1.00";
        be.style.left = (100 / BAR_MAX) + "%";
        track.append(bar, be);
        const meta = document.createElement("span"); meta.className = "meta";
        const est = document.createElement("span"); est.className = "est";
        const pulls = document.createElement("span"); pulls.className = "muted pulls";
        meta.append(est, pulls);
        row.append(name, track, meta);
        el.appendChild(row);
      }
    }
    let best = 0;
    machines.forEach((m, i) => { if (m.estimate > machines[best].estimate) best = i; });
    machines.forEach((m, i) => {
      const row = el.children[i];
      row.querySelector(".bar").style.width = Math.max(0, Math.min(m.estimate / BAR_MAX, 1)) * 100 + "%";
      row.querySelector(".est").textContent = m.pulls ? "$" + m.estimate.toFixed(3) : "untried";
      row.querySelector(".pulls").textContent = m.pulls.toLocaleString() + " spin" + (m.pulls === 1 ? "" : "s");
      row.classList.toggle("best", m.pulls > 0 && i === best);
      row.title = "Machine " + m.id + ": estimated $" + m.estimate.toFixed(3) + " back per $1 over " + m.pulls.toLocaleString() + " spins";
    });
  }
  function renderAgents(s) {
    s.agents.forEach((a, i) => {
      const v = agentViews[i] || makeAgentView(a.slot);
      const q = (sel) => v.node.querySelector(sel);
      const playing = a.game !== "idle", bj = a.game === "blackjack";
      const unit = bj ? "hands" : "spins";
      v.node.classList.toggle("is-bj", bj);
      q(".agent-name").textContent = a.name + (s.stage1.cleared ? (bj ? " · Blackjack" : playing ? " · Slots" : " · Waiting") : "");
      q(".agent-sub").hidden = !playing;
      q(".game-pick").hidden = !s.stage1.cleared;
      v.node.querySelectorAll(".seg-btn").forEach((b) => {
        const opt = a.options[b.dataset.game];
        b.setAttribute("aria-pressed", String(a.game === b.dataset.game));
        b.disabled = switching !== null || (a.game !== b.dataset.game && !opt.ok);
        b.title = opt.ok ? "Play " + b.dataset.game : opt.message;
      });
      const refusal = Object.entries(a.options).find(([g, o]) => g !== a.game && !o.ok);
      if (v.msgUntil === undefined || Date.now() > v.msgUntil) q(".game-msg").textContent = refusal ? refusal[1].message : "";
      q(".agent-waiting").hidden = playing;
      q(".agent-waiting").textContent = a.waiting || "";
      q(".slots-view").hidden = !playing || bj;
      q(".bj-view").hidden = !bj;
      q(".curve-view").hidden = !playing;
      q(".retrain-row").hidden = !playing || !s.retrain_owned;
      if (!playing) return;
      q(".agent-eps").textContent = "ε " + a.epsilon.toFixed(3);
      q(".agent-spins").textContent = a.spins.toLocaleString() + " " + unit;
      q(".agent-window").textContent = s.rolling_window;
      q(".agent-unit").textContent = unit;
      q(".retrain-btn").textContent = "Retrain " + (bj ? "blackjack" : "slots");
      q(".agent-latest").textContent = a.rolling_return == null ? "" :
        "Latest: $" + a.rolling_return.toFixed(3) + " back per $1 (over its last " + Math.min(a.spins, s.rolling_window).toLocaleString() + " " + unit + ").";
      if (bj) {
        const b = a.blackjack;
        q(".bj-agree").textContent = "· " + (b.agreement * 100).toFixed(1) + "% like basic strategy";
        const compare = v.compare.checked && s.basic_grid;
        q(".compare").hidden = !s.basic_grid;
        renderGrids(v.grids, b.grid, compare ? s.basic_grid : null);
        v.basic.hidden = !compare;
        if (compare) {
          if (!v.basic.firstChild) {
            const h = document.createElement("h3"); h.textContent = "Basic strategy (for comparison; the agent never sees it)";
            const inner = document.createElement("div"); v.basic.append(h, inner);
          }
          renderGrids(v.basic.lastChild, s.basic_grid, null);
        }
        renderBetTable(v, b);
      } else {
        renderMachines(v.machines, a.machines);
      }
      v.curve.unit = unit;
      v.curve.points = a.curve;
      v.curve.draw();
    });
  }
  let switching = null;
  async function assign(view, game) {
    if (switching !== null) return;
    switching = view.slot;
    try {
      const r = await post("/api/assign", { slot: view.slot, game });
      if (r.ok) render(r.data);
      else { view.node.querySelector(".game-msg").textContent = r.data.error || "Couldn't switch."; view.msgUntil = Date.now() + 4000; }
    } finally { switching = null; if (state) renderAgents(state); }
  }
  async function retrainAgent(view) {
    const a = state && state.agents.find((x) => x.slot === view.slot);
    if (!a || a.game === "idle") return;
    if (!window.confirm("Retrain " + a.name + " at " + a.game + "? It forgets everything it learned there.")) return;
    const r = await post("/api/retrain", { slot: view.slot, game: a.game });
    if (r.ok) render(r.data);
    else view.node.querySelector(".retrain-msg").textContent = r.data.error || "Couldn't retrain.";
  }
  window.addEventListener("resize", () => agentViews.forEach((v) => v.curve.draw()));
  window.matchMedia("(prefers-color-scheme: dark)").addEventListener?.("change", () => agentViews.forEach((v) => v.curve.draw()));

  // ---------- shop ----------
  const shopRows = {};
  let buying = null;
  function renderShop(s) {
    $("shop-soon").hidden = !s.stage2.cleared;
    $("shop1-head").hidden = !s.stage1.cleared;
    $("shop2-wrap").hidden = !s.stage1.cleared;
    $("slots-seats").textContent = s.slots_seats;
    $("bet-line").textContent = "Bet $" + s.bet.toFixed(2) + (s.blackjack_owned ? " · blackjack unit $" + s.unit.toFixed(2) : "");
    renderShopRows($("shop"), s.shop);
    renderShopRows($("shop2"), s.shop2);
  }
  function renderShopRows(shopEl, rows) {
    for (const u of rows) {
      let row = shopRows[u.name];
      if (!row) {
        const el = document.createElement("div");
        el.className = "shop-row";
        const info = document.createElement("div"); info.className = "shop-info";
        const title = document.createElement("div"); title.className = "shop-title";
        const label = document.createElement("span"); label.className = "shop-label";
        const level = document.createElement("span"); level.className = "shop-level muted";
        title.append(label, level);
        const effect = document.createElement("div"); effect.className = "shop-effect small";
        const next = document.createElement("div"); next.className = "shop-next small muted";
        info.append(title, effect, next);
        const btn = document.createElement("button"); btn.type = "button"; btn.className = "buy";
        btn.addEventListener("click", () => buy(u.name));
        el.append(info, btn);
        shopEl.appendChild(el);
        row = shopRows[u.name] = { el, label, level, effect, next, btn };
      }
      row.label.textContent = u.label;
      row.level.textContent = " Lv " + u.level + "/" + u.max_level;
      row.effect.textContent = u.effect;
      row.next.textContent = u.next_effect ? "Next: " + u.next_effect : "";
      row.el.classList.toggle("maxed", u.reason === "maxed");
      const busy = buying === u.name;
      row.btn.disabled = !u.can_buy || buying !== null;
      if (busy) row.btn.textContent = "Buying…";
      else if (u.can_buy) row.btn.textContent = "Buy $" + u.next_cost.toLocaleString();
      else if (u.reason === "maxed") row.btn.textContent = "Maxed";
      else row.btn.textContent = u.message + (u.next_cost != null && (u.reason === "cash" || u.reason === "reserve") ? " · $" + u.next_cost.toLocaleString() : "");
      row.btn.title = u.can_buy ? "Buy " + u.label + " level " + (u.level + 1) : u.message;
    }
  }
  async function buy(name) {
    if (buying) return;
    buying = name;
    if (state) renderShop(state);
    try {
      const r = await post("/api/buy", { upgrade: name });
      if (r.ok) render(r.data);
      else $("status").textContent = r.data.error || "That purchase didn't go through.";
    } finally {
      buying = null;
      if (state) renderShop(state);
    }
  }

  // ---------- exploration slider ----------
  const slider = $("explore");
  let sliding = false;
  function renderExplore(e) {
    $("explore-card").hidden = !e.unlocked;
    if (!e.unlocked || sliding) return;
    slider.min = e.min; slider.max = e.max;
    slider.value = e.floor;
    $("explore-value").textContent = e.floor.toFixed(2);
  }
  slider.addEventListener("input", () => { sliding = true; $("explore-value").textContent = (+slider.value).toFixed(2); });
  slider.addEventListener("change", async () => {
    const floor = +(+slider.value).toFixed(2);
    $("explore-msg").textContent = "Saving…";
    const r = await post("/api/explore", { floor });
    sliding = false;
    if (r.ok) { $("explore-msg").textContent = "Floor set to " + floor.toFixed(2) + "."; render(r.data); }
    else $("explore-msg").textContent = r.data.error || "Couldn't save that.";
  });

  // ---------- welcome back ----------
  function showWelcome(w) {
    const plays = [];
    if (w.spins || !w.hands) plays.push(w.spins.toLocaleString() + " spins");
    if (w.hands) plays.push(w.hands.toLocaleString() + " hands of blackjack");
    $("welcome-text").textContent = "You were away for " + duration(w.seconds) + ". Your agents played " +
      plays.join(" and ") + " at half speed and " + (w.profit >= 0 ? "made " : "lost ") + money(Math.abs(w.profit)) + ".";
    $("welcome").hidden = false;
  }
  $("welcome-close").addEventListener("click", () => { $("welcome").hidden = true; });

  // ---------- one-time notices (e.g. an agent moved off slots when Stage 2 opened) ----------
  function showNotice(text) {
    $("notice-text").textContent = text;
    $("notice").hidden = false;
  }
  $("notice-close").addEventListener("click", () => { $("notice").hidden = true; });

  // ---------- stats + status ----------
  function render(s) {
    state = s;
    $("bankroll").textContent = money(s.bankroll);
    const profit = $("profit");
    profit.textContent = money(s.lifetime_profit);
    profit.className = "value " + (s.lifetime_profit > 0 ? "pos" : s.lifetime_profit < 0 ? "neg" : "");
    $("sps").textContent = (+(s.spins_per_second + s.hands_per_second).toFixed(2)).toString();
    $("playtime").textContent = mmss(s.active_seconds);
    if (s.welcome) showWelcome(s.welcome);
    if (s.notice) showNotice(s.notice);
    $("cleared").hidden = !s.stage1.cleared || s.stage2.cleared;
    if (s.stage1.cleared) $("cleared-time").textContent = mmss(s.stage1.seconds);
    $("cleared2").hidden = !s.stage2.cleared;
    if (s.stage2.cleared) $("cleared2-time").textContent = mmss(s.stage2.seconds);
    const card = $("status-card"), btn = $("reset-btn");
    const n = s.agents.filter((a) => a.game !== "idle").length;
    if (s.active) {
      const resets = s.resets ? " · " + s.resets + " reset" + (s.resets === 1 ? "" : "s") : "";
      const parts = [];
      if (s.spins_per_second) parts.push((+s.spins_per_second.toFixed(2)) + " spins a second at $" + s.bet.toFixed(2) + " a bet");
      if (s.hands_per_second) parts.push((+s.hands_per_second.toFixed(2)) + " blackjack hands a second at $" + s.unit.toFixed(2) + " a unit");
      $("status").textContent = (n > 1 ? "Your " + n + " agents are" : "Your agent is") + " playing " +
        (parts.join(" and ") || "nothing yet") + "." + resets;
      card.classList.remove("broke"); btn.hidden = true;
    } else {
      $("status").textContent = "Out of money: the bankroll can't cover a $" + s.bet.toFixed(2) + " bet, so " +
        (n > 1 ? "your agents have" : "the agent has") + " stopped. Agents and upgrades are kept.";
      card.classList.add("broke"); btn.hidden = false;
    }
    renderShop(s);
    renderExplore(s.explore);
    renderAgents(s);
  }

  async function poll() {
    try {
      const r = await fetch("/api/state", { credentials: "same-origin", cache: "no-store" });
      if (r.status === 401) { location.href = "/login"; return; }
      if (!r.ok) throw new Error(r.status);
      render(await r.json());
      failures = 0;
    } catch (e) {
      failures++;
      if (failures > 2) $("status").textContent = "Can't reach the server. Retrying…";
    }
    setTimeout(poll, document.hidden ? 5000 : 1000);
  }

  $("reset-btn").addEventListener("click", async (ev) => {
    const btn = ev.currentTarget;
    btn.disabled = true;
    try {
      const r = await post("/api/reset");
      if (r.ok) render(r.data); else $("status").textContent = r.data.error || "Reset failed.";
    } finally { btn.disabled = false; }
  });

  poll();
})();
