// Game page: polls /api/state once per second and draws the bankroll, machine estimates and learning curve.
(function () {
  "use strict";
  const csrf = document.querySelector('meta[name="csrf-token"]').content;
  const $ = (id) => document.getElementById(id);
  const money = (v) => (v < 0 ? "-$" : "$") + Math.abs(v).toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 });
  const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

  let state = null;
  let hoverIndex = null;
  let failures = 0;

  // ---------- machines: bar per machine, estimate of return per $1 ----------
  const machinesEl = $("machines");
  const BAR_MAX = 1.6; // x-axis max (return per $1); estimates above are clamped
  function buildMachines(machines) {
    machinesEl.innerHTML = "";
    for (const m of machines) {
      const row = document.createElement("div");
      row.className = "machine";
      row.innerHTML =
        '<span class="name">Machine ' + m.id + '</span>' +
        '<div class="track"><div class="bar"></div><div class="breakeven" title="Break-even: $1.00"></div></div>' +
        '<span class="meta"><span class="est"></span><span class="muted pulls"></span></span>';
      row.querySelector(".breakeven").style.left = (100 / BAR_MAX) + "%";
      machinesEl.appendChild(row);
    }
  }
  function renderMachines(machines) {
    if (machinesEl.children.length !== machines.length) buildMachines(machines);
    let best = 0;
    machines.forEach((m, i) => { if (m.estimate > machines[best].estimate) best = i; });
    machines.forEach((m, i) => {
      const row = machinesEl.children[i];
      const pct = Math.max(0, Math.min(m.estimate / BAR_MAX, 1)) * 100;
      row.querySelector(".bar").style.width = pct + "%";
      row.querySelector(".est").textContent = m.pulls ? "$" + m.estimate.toFixed(3) : "untried";
      row.querySelector(".pulls").textContent = m.pulls.toLocaleString() + " spin" + (m.pulls === 1 ? "" : "s");
      row.classList.toggle("best", m.pulls > 0 && i === best);
      row.title = "Machine " + m.id + ": estimated $" + m.estimate.toFixed(3) + " back per $1 over " + m.pulls.toLocaleString() + " spins";
    });
  }

  // ---------- learning curve: canvas line chart with hover crosshair ----------
  const canvas = $("curve");
  const tip = $("curve-tip");
  const PAD = { l: 44, r: 12, t: 10, b: 26 };
  function niceTicks(lo, hi, n) {
    const span = hi - lo || 1;
    const step0 = span / n, mag = Math.pow(10, Math.floor(Math.log10(step0)));
    const step = [1, 2, 2.5, 5, 10].map((k) => k * mag).find((s) => span / s <= n) || 10 * mag;
    const out = [];
    for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) out.push(+v.toFixed(10));
    return out;
  }
  function layout(points) {
    const w = canvas.clientWidth, h = canvas.clientHeight;
    const xs = points.map((p) => p[0]), ys = points.map((p) => p[1]);
    const xMin = xs.length ? xs[0] : 0, xMax = xs.length ? Math.max(xs[xs.length - 1], xMin + 1) : 1;
    let yMin = Math.min(0.6, ...ys), yMax = Math.max(1.4, ...ys);
    const yTicks = niceTicks(yMin, yMax, 5);
    yMin = Math.min(yMin, yTicks[0]); yMax = Math.max(yMax, yTicks[yTicks.length - 1]);
    const x = (v) => PAD.l + ((v - xMin) / (xMax - xMin)) * (w - PAD.l - PAD.r);
    const y = (v) => PAD.t + (1 - (v - yMin) / (yMax - yMin)) * (h - PAD.t - PAD.b);
    return { w, h, x, y, xMin, xMax, yTicks, xTicks: niceTicks(xMin, xMax, Math.max(2, Math.floor(w / 110))) };
  }
  function drawCurve() {
    const points = state ? state.curve : [];
    const dpr = window.devicePixelRatio || 1;
    const w = canvas.clientWidth, h = canvas.clientHeight;
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr);
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    const L = layout(points);
    const text2 = css("--text-2"), grid = css("--grid"), accent = css("--accent"), surface = css("--surface");
    ctx.font = "12px system-ui, sans-serif";
    ctx.fillStyle = text2;
    // grid + y labels
    ctx.lineWidth = 1;
    ctx.textAlign = "right"; ctx.textBaseline = "middle";
    for (const t of L.yTicks) {
      ctx.strokeStyle = grid;
      ctx.beginPath(); ctx.moveTo(PAD.l, Math.round(L.y(t)) + 0.5); ctx.lineTo(w - PAD.r, Math.round(L.y(t)) + 0.5); ctx.stroke();
      ctx.fillText("$" + t.toFixed(2), PAD.l - 6, L.y(t));
    }
    // break-even reference
    ctx.strokeStyle = text2; ctx.setLineDash([4, 4]);
    ctx.beginPath(); ctx.moveTo(PAD.l, L.y(1)); ctx.lineTo(w - PAD.r, L.y(1)); ctx.stroke();
    ctx.setLineDash([]);
    // x labels
    ctx.textAlign = "center"; ctx.textBaseline = "top";
    for (const t of L.xTicks) ctx.fillText(t >= 1000 ? (t / 1000).toLocaleString() + "k" : String(t), L.x(t), h - PAD.b + 6);
    if (points.length < 2) {
      ctx.textAlign = "center"; ctx.textBaseline = "middle";
      ctx.fillText("The curve appears after a few hundred spins.", w / 2, h / 2);
      return;
    }
    // line
    ctx.strokeStyle = accent; ctx.lineWidth = 2; ctx.lineJoin = "round";
    ctx.beginPath();
    points.forEach((p, i) => (i ? ctx.lineTo(L.x(p[0]), L.y(p[1])) : ctx.moveTo(L.x(p[0]), L.y(p[1]))));
    ctx.stroke();
    // end marker + hover crosshair
    const idx = hoverIndex != null && hoverIndex < points.length ? hoverIndex : points.length - 1;
    const p = points[idx];
    if (hoverIndex != null) {
      ctx.strokeStyle = text2; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(L.x(p[0]), PAD.t); ctx.lineTo(L.x(p[0]), h - PAD.b); ctx.stroke();
    }
    ctx.fillStyle = accent; ctx.strokeStyle = surface; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.arc(L.x(p[0]), L.y(p[1]), 4.5, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
  }
  function onHover(ev) {
    if (!state || state.curve.length < 2) return;
    const rect = canvas.getBoundingClientRect();
    const mx = (ev.touches ? ev.touches[0].clientX : ev.clientX) - rect.left;
    const L = layout(state.curve);
    let best = 0, bestD = Infinity;
    state.curve.forEach((p, i) => { const d = Math.abs(L.x(p[0]) - mx); if (d < bestD) { bestD = d; best = i; } });
    hoverIndex = best;
    const p = state.curve[best];
    tip.hidden = false;
    tip.textContent = p[0].toLocaleString() + " spins · $" + p[1].toFixed(3) + " per $1";
    const tx = Math.min(Math.max(L.x(p[0]) - tip.offsetWidth / 2, 0), rect.width - tip.offsetWidth);
    tip.style.left = tx + "px";
    tip.style.top = Math.max(L.y(p[1]) - tip.offsetHeight - 10, 0) + "px";
    drawCurve();
  }
  function clearHover() { hoverIndex = null; tip.hidden = true; drawCurve(); }
  canvas.addEventListener("mousemove", onHover);
  canvas.addEventListener("touchstart", onHover, { passive: true });
  canvas.addEventListener("touchmove", onHover, { passive: true });
  canvas.addEventListener("mouseleave", clearHover);
  canvas.addEventListener("touchend", () => setTimeout(clearHover, 1500));
  window.addEventListener("resize", drawCurve);
  window.matchMedia("(prefers-color-scheme: dark)").addEventListener?.("change", drawCurve);

  // ---------- stats + status ----------
  function render(s) {
    state = s;
    $("bankroll").textContent = money(s.bankroll);
    const profit = $("profit");
    profit.textContent = money(s.lifetime_profit);
    profit.className = "value " + (s.lifetime_profit > 0 ? "pos" : s.lifetime_profit < 0 ? "neg" : "");
    $("spins").textContent = s.spins.toLocaleString();
    $("epsilon").textContent = s.epsilon.toFixed(3);
    $("window").textContent = s.rolling_window;
    const card = $("status-card"), btn = $("reset-btn");
    if (s.active) {
      const resets = s.resets ? " · " + s.resets + " reset" + (s.resets === 1 ? "" : "s") : "";
      $("status").textContent = "Your agent is playing 10 spins a tick at $" + s.bet.toFixed(2) + " a bet." + resets;
      card.classList.remove("broke"); btn.hidden = true;
    } else {
      $("status").textContent = "Out of money: the bankroll can't cover a $" + s.bet.toFixed(2) + " bet, so the agent has stopped. It keeps what it learned.";
      card.classList.add("broke"); btn.hidden = false;
    }
    $("curve-latest").textContent = s.rolling_return == null ? "" :
      "Latest: $" + s.rolling_return.toFixed(3) + " back per $1 (over the last " + Math.min(s.spins, s.rolling_window) + " spins).";
    renderMachines(s.machines);
    drawCurve();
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
      const r = await fetch("/api/reset", {
        method: "POST", credentials: "same-origin",
        headers: { "X-CSRF-Token": csrf, "Content-Type": "application/json" }, body: "{}",
      });
      const body = await r.json();
      if (r.ok) render(body); else $("status").textContent = body.error || "Reset failed.";
    } finally { btn.disabled = false; }
  });

  poll();
})();
