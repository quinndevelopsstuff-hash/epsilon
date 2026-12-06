// Game page: polls /api/state once per second and renders the stats, shop, exploration slider,
// and one card per agent (machine estimates + learning curve).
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
      this.canvas = canvas; this.tip = tip; this.points = []; this.hover = null;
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
        ctx.fillText("The curve appears after a few hundred spins.", w / 2, h / 2);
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
      tip.textContent = p[0].toLocaleString() + " spins · $" + p[1].toFixed(3) + " per $1";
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
  function makeAgentView() {
    const node = $("agent-tpl").content.firstElementChild.cloneNode(true);
    agentsEl.appendChild(node);
    const view = {
      node,
      machines: node.querySelector(".machines"),
      curve: new Curve(node.querySelector("canvas"), node.querySelector(".tip")),
    };
    agentViews.push(view);
    return view;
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
      const v = agentViews[i] || makeAgentView();
      v.node.querySelector(".agent-name").textContent = a.name;
      v.node.querySelector(".agent-eps").textContent = "ε " + a.epsilon.toFixed(3);
      v.node.querySelector(".agent-spins").textContent = a.spins.toLocaleString() + " spins";
      v.node.querySelector(".agent-window").textContent = s.rolling_window;
      v.node.querySelector(".agent-latest").textContent = a.rolling_return == null ? "" :
        "Latest: $" + a.rolling_return.toFixed(3) + " back per $1 (over its last " + Math.min(a.spins, s.rolling_window).toLocaleString() + " spins).";
      renderMachines(v.machines, a.machines);
      v.curve.points = a.curve;
      v.curve.draw();
    });
  }
  window.addEventListener("resize", () => agentViews.forEach((v) => v.curve.draw()));
  window.matchMedia("(prefers-color-scheme: dark)").addEventListener?.("change", () => agentViews.forEach((v) => v.curve.draw()));

  // ---------- shop ----------
  const shopEl = $("shop");
  const shopRows = {};
  let buying = null;
  function renderShop(s) {
    $("shop-soon").hidden = !s.stage1.cleared;
    $("bet-line").textContent = "Bet $" + s.bet.toFixed(2);
    for (const u of s.shop) {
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
      else row.btn.textContent = u.message + (u.next_cost != null && u.reason !== "requires" ? " · $" + u.next_cost.toLocaleString() : "");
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
    $("welcome-text").textContent = "You were away for " + duration(w.seconds) + ". Your agents played " +
      w.spins.toLocaleString() + " spins at half speed and " + (w.profit >= 0 ? "made " : "lost ") + money(Math.abs(w.profit)) + ".";
    $("welcome").hidden = false;
  }
  $("welcome-close").addEventListener("click", () => { $("welcome").hidden = true; });

  // ---------- stats + status ----------
  function render(s) {
    state = s;
    $("bankroll").textContent = money(s.bankroll);
    const profit = $("profit");
    profit.textContent = money(s.lifetime_profit);
    profit.className = "value " + (s.lifetime_profit > 0 ? "pos" : s.lifetime_profit < 0 ? "neg" : "");
    $("sps").textContent = (+s.spins_per_second.toFixed(2)).toString();
    $("playtime").textContent = mmss(s.active_seconds);
    if (s.welcome) showWelcome(s.welcome);
    if (s.stage1.cleared) { $("cleared").hidden = false; $("cleared-time").textContent = mmss(s.stage1.seconds); }
    const card = $("status-card"), btn = $("reset-btn");
    const n = s.agents.length;
    if (s.active) {
      const resets = s.resets ? " · " + s.resets + " reset" + (s.resets === 1 ? "" : "s") : "";
      $("status").textContent = (n > 1 ? "Your " + n + " agents are" : "Your agent is") + " playing " +
        (+s.spins_per_second.toFixed(2)) + " spins a second at $" + s.bet.toFixed(2) + " a bet." + resets;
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
