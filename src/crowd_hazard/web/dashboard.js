"use strict";

const $ = (selector) => document.querySelector(selector);
const colors = {NORMAL: "#76e4b7", ELEVATED: "#fdca89", WARNING: "#f6ad60", CRITICAL: "#ff8b9a"};
const categories = {
  bottleneck: "Bottleneck stagnation", counterflow: "Opposing crowd flow",
  fall: "Possible fall", scatter: "Sudden dispersion", turbulence: "Crowd turbulence"
};
const overlay = Object.fromEntries([...document.querySelectorAll("[data-overlay]")].map((input) => [input.dataset.overlay, input]));
const history = new Map();
const zoneElements = new Map();
let config, pending, latest, bitmap, selected, socket, activeRun;
let receivedFrame = 0;
let displayedFrame = 0;
let previousGraph = 0;
let lastEventKey = "";
let eventRequest = 0;

function element(tag, content, css) {
  const result = document.createElement(tag);
  if (content != null) result.textContent = content;
  if (css) result.className = css;
  return result;
}

async function api(path, options) {
  const response = await fetch(path, options);
  const data = await response.json();
  if (!response.ok) {
    const detail = Array.isArray(data.detail) ? data.detail.map((item) => item.msg).join("; ") : data.detail;
    throw new Error(detail || "The request failed");
  }
  return data;
}

function connection(state, label) {
  const target = $("#connection");
  target.className = "connection " + state;
  target.replaceChildren(element("i"), document.createTextNode(label));
}

function receive() {
  const scheme = location.protocol === "https:" ? "wss:" : "ws:";
  socket = new WebSocket(scheme + "//" + location.host + "/ws/live");
  socket.binaryType = "blob";
  socket.onmessage = (event) => {
    if (typeof event.data === "string") {
      const message = JSON.parse(event.data);
      status(message.status);
      if (message.type === "frame") pending = message;
      return;
    }
    if (!pending) return;
    const message = pending;
    pending = undefined;
    const frameNumber = ++receivedFrame;
    createImageBitmap(event.data).then((frame) => {
      const data = message.data;
      const key = message.status.generation;
      if (frameNumber < displayedFrame) {
        frame.close();
        return;
      }
      displayedFrame = frameNumber;
      if (activeRun !== key) {
        activeRun = key;
        history.clear();
        previousGraph = 0;
      }
      bitmap?.close();
      bitmap = frame;
      latest = data;
      drawVideo();
      updateZones(data);
      updateNotice(data);
      trackSignals(data);
    }).catch(() => connection("offline", "Video decode error"));
  };
  socket.onclose = () => {
    pending = undefined;
    connection("offline", "Reconnecting");
    $("#video-status").textContent = "OFFLINE";
    setTimeout(receive, 1500);
  };
  socket.onerror = () => socket.close();
}

function status(health) {
  const state = health.status;
  const labels = {
    running: "Live", opening: "Opening source", reconnecting: "Reconnecting",
    stalled: "Source stalled", ended: "Playback ended", error: "Source unavailable", idle: "Standby"
  };
  connection(state === "running" ? "live" : state === "error" ? "offline" : "", labels[state] || state);
  $("#video-status").textContent = state === "running" ? "ON AIR" : (labels[state] || state).toUpperCase();
  $("#feed-subtitle").textContent = health.error || (latest
    ? latest.detector + " · " + health.fps.toFixed(1) + " FPS · " + latest.frame_age_ms.toFixed(0) + " ms frame age"
    : labels[state] || "Waiting for capture");
}

function drawVideo() {
  if (!latest || !bitmap) return;
  const canvas = $("#video");
  const {width: w, height: h} = latest;
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
    $("#viewport").style.aspectRatio = w + "/" + h;
  }
  const context = canvas.getContext("2d", {alpha: false});
  context.drawImage(bitmap, 0, 0, w, h);
  $("#empty-video").hidden = true;
  const stamp = $("#video-stamp");
  stamp.hidden = false;
  stamp.textContent = latest.time_s.toFixed(1) + " s  /  " + w + " × " + h;
  const heatmap = $("#heatmap").value;
  const cells = latest.cells;
  if (heatmap !== "off") {
    const col = heatmap === "pressure" ? 5 : 4;
    const peak = Math.max(0.00001, ...cells.map((cell) => cell[col]));
    const vw = w / latest.grid[0];
    const vh = h / latest.grid[1];
    for (const cell of cells) {
      const strength = cell[col] / peak;
      if (strength < .02) continue;
      context.fillStyle = "hsla(" + (148 - 133 * strength).toFixed(0) + ",94%,60%," + (.18 + .55 * strength) + ")";
      context.fillRect(cell[0] * w - vw / 2, cell[1] * h - vh / 2, vw, vh);
    }
  }
  if (overlay.zones.checked) {
    for (const zone of latest.zones) {
      context.strokeStyle = colors[zone.level];
      context.lineWidth = zone.id === selected ? 2 : 1;
      context.globalAlpha = zone.id === selected ? .86 : .52;
      context.setLineDash([5, 4]);
      line(context, zone.polygon, w, h, true);
      context.setLineDash([]);
      context.globalAlpha = 1;
    }
  }
  if (overlay.motion.checked) {
    context.strokeStyle = "#b3ecdf";
    context.lineWidth = 1.3;
    for (const [x, y, vx, vy, occupied] of cells) {
      if (occupied < 1 || Math.hypot(vx, vy) < .016) continue;
      const sx = x * w, sy = y * h, dx = vx * w * .27, dy = vy * h * .27;
      const length = Math.hypot(dx, dy);
      if (length < 3) continue;
      const ex = sx + dx, ey = sy + dy, a = Math.atan2(dy, dx);
      context.beginPath();
      context.moveTo(sx, sy);
      context.lineTo(ex, ey);
      for (const turn of [-.55, .55]) {
        context.moveTo(ex, ey);
        context.lineTo(ex - 5 * Math.cos(a + turn), ey - 5 * Math.sin(a + turn));
      }
      context.stroke();
    }
  }
  context.font = "10px ui-monospace, monospace";
  for (const track of latest.tracks) {
    if (overlay.trail.checked && track.trail.length > 1) {
      context.strokeStyle = "#71b0f1";
      context.lineWidth = 1.5;
      line(context, track.trail, w, h, false);
    }
    if (overlay.boxes.checked) {
      const [a,b,c,d] = track.box;
      context.strokeStyle = "#9ce1ca";
      context.lineWidth = 1;
      context.strokeRect(a - 1, b - 1, c - a + 2, d - b + 2);
      context.fillStyle = "#d6f7ee";
      context.fillText(track.id, a, Math.max(11, b - 4));
    }
  }
}

function line(context, points, w, h, close) {
  context.beginPath();
  points.forEach(([x, y], index) => index ? context.lineTo(x * w, y * h) : context.moveTo(x * w, y * h));
  if (close) context.closePath();
  context.stroke();
}

function updateZones(data) {
  const ids = data.zones.map((z) => z.id);
  if (!ids.includes(selected)) selected = ids[0];
  const root = $("#zone-list");
  if (ids.join(",") !== [...zoneElements.keys()].join(",")) {
    root.replaceChildren();
    zoneElements.clear();
    const zoneFilter = $("#zone-filter");
    zoneFilter.replaceChildren(new Option("All zones", ""));
    for (const zone of data.zones) {
      const button = element("button", null, "zone");
      const name = element("b"), density = element("small"), badge = element("span", null, "badge");
      const score = element("small"), meter = element("span", null, "meter");
      const bar = element("i");
      meter.append(bar);
      button.type = "button";
      button.append(name, badge, density, score, meter);
      button.addEventListener("click", () => {selected = zone.id; updateZones(latest); drawVideo(); drawGraphs();});
      root.append(button);
      zoneFilter.add(new Option(zone.name, zone.id));
      zoneElements.set(zone.id, {button, name, density, badge, score, meter, bar});
    }
  }
  $("#zone-count").textContent = ids.length + (ids.length === 1 ? " zone" : " zones");
  for (const zone of data.zones) {
    const nodes = zoneElements.get(zone.id);
    nodes.button.setAttribute("aria-pressed", String(zone.id === selected));
    nodes.name.textContent = zone.name;
    nodes.density.textContent = zone.count.toFixed(0) + " people · " + zone.speed.toFixed(2) + " " + zone.speed_unit;
    nodes.badge.dataset.level = zone.level;
    nodes.badge.textContent = zone.level;
    nodes.score.textContent = zone.risk.ready ? zone.risk.score.toFixed(0) + "/100" : "–/100";
    nodes.meter.dataset.level = zone.level;
    nodes.bar.style.width = zone.risk.score + "%";
  }
  const zone = data.zones.find((item) => item.id === selected);
  $("#detail-name").textContent = zone.name;
  $("#signals-zone").textContent = zone.name + " · " + zone.density_unit;
  const forecast = $("#forecast-values");
  const horizonValues = Object.entries(zone.risk.horizons);
  const values = [["Now", zone.risk.ready ? zone.risk.current : null], ...horizonValues.map(([h, v]) => ["+" + h, v])];
  forecast.replaceChildren(...values.map(([label, value]) => {
    const node = element("span", label);
    node.append(element("b", value == null ? "–" : value.toFixed(0) + "%"));
    return node;
  }));
  const attribution = zone.risk.category && zone.risk.explanation.length
    ? categories[zone.risk.category] + ". " + zone.risk.explanation[0]
    : zone.risk.ready ? "No dominant hazard in the forecast." : "Forecasts start after the observation window fills.";
  $("#attribution").textContent = attribution;
}

function updateNotice(data) {
  const order = {NORMAL: 0,ELEVATED: 1,WARNING: 2,CRITICAL: 3};
  const top = [...data.zones].sort((a, b) => order[b.level] - order[a.level] || b.risk.score - a.risk.score)[0];
  const level = top.level;
  const awaitingConfirmation = level === "NORMAL" && top.risk.ready && top.risk.score >= (config?.thresholds.elevated ?? 55);
  $("#notice").dataset.level = level;
  const title = level === "NORMAL" ? (top.risk.ready ? "No active alert" : "Collecting motion history")
    : level[0] + level.slice(1).toLowerCase() + " · " + top.name;
  const description = level === "NORMAL"
    ? (awaitingConfirmation ? top.name + " · checking whether higher risk persists."
      : top.risk.ready ? "Monitoring all zones." : "Waiting for the first forecast.")
    : (categories[top.risk.category] || "Elevated crowd activity") + " · risk " + top.risk.score.toFixed(0) + "/100";
  if ($("#notice-title").textContent !== title) $("#notice-title").textContent = title;
  if ($("#notice-body").textContent !== description) $("#notice-body").textContent = description;
  const key = data.zones.map((z) => z.id + "/" + z.level).join(",");
  if (key !== lastEventKey) {
    lastEventKey = key;
    setTimeout(refreshEvents, 350);
  }
}

function trackSignals(data) {
  const now = performance.now();
  if (now - previousGraph < 220) return;
  previousGraph = now;
  for (const zone of data.zones) {
    const series = history.get(zone.id) || [];
    series.push({t: now, density: zone.density, pressure: zone.pressure,
                 entropy: zone.entropy, risk: zone.risk.score});
    while (series.length > 1 && series[0].t < now - 60000) series.shift();
    history.set(zone.id, series);
  }
  drawGraphs();
}

function drawGraphs() {
  const series = history.get(selected) || [];
  const end = series.at(-1)?.t || performance.now();
  for (const chart of document.querySelectorAll(".chart")) {
    const metric = chart.dataset.metric;
    const canvas = chart.querySelector("canvas");
    const width = canvas.clientWidth, height = canvas.clientHeight;
    if (!width || !height) continue;
    const factor = devicePixelRatio || 1;
    const actualWidth = Math.round(width * factor), actualHeight = Math.round(height * factor);
    if (canvas.width !== actualWidth || canvas.height !== actualHeight) {
      canvas.width = actualWidth;
      canvas.height = actualHeight;
    }
    const context = canvas.getContext("2d");
    context.setTransform(factor, 0, 0, factor, 0, 0);
    context.clearRect(0, 0, width, height);
    const current = series.at(-1)?.[metric];
    chart.querySelector("strong").textContent = current == null ? "–"
      : current.toFixed(metric === "pressure" ? 3 : metric === "entropy" ? 2 : metric === "density" ? 1 : 0);
    const ymax = metric === "risk" ? 100 : metric === "entropy" ? 1 :
      Math.max(metric === "density" ? 1 : .015, ...series.map((point) => point[metric] * 1.15));
    const bottom = height - 17;
    const y = (v) => bottom - (v / ymax) * (bottom - 8);
    const x = (t) => 4 + (width - 10) * (t - end + 60000) / 60000;
    const hline = (value, color) => {
      context.strokeStyle = color;
      context.beginPath();
      context.moveTo(4, y(value));
      context.lineTo(width - 6, y(value));
      context.stroke();
    };
    for (const value of [0, ymax / 2, ymax]) hline(value, "#2d3b41");
    if (metric === "risk") {
      context.setLineDash([4, 4]);
      hline(config?.thresholds.warning ?? 65, "#9e7646");
      context.setLineDash([]);
    }
    if (series.length) {
      context.strokeStyle = metric === "risk" ? "#ffc47a" : "#76e4b7";
      context.lineWidth = 1.5;
      context.beginPath();
      series.forEach((point, index) => index ? context.lineTo(x(point.t), y(point[metric])) : context.moveTo(x(point.t), y(point[metric])));
      context.stroke();
      context.fillStyle = context.strokeStyle;
      context.beginPath();
      context.arc(x(end), y(current), 2.5, 0, 2 * Math.PI);
      context.fill();
    }
    context.font = "10px system-ui";
    context.fillStyle = "#9aabb0";
    context.fillText("−60 s", 3, height - 3);
    context.fillText("now", width - 25, height - 3);
  }
}

async function refreshEvents() {
  const request = ++eventRequest;
  const query = new URLSearchParams({limit: "60"});
  if ($("#level-filter").value) query.set("level", $("#level-filter").value);
  if ($("#zone-filter").value) query.set("zone", $("#zone-filter").value);
  const table = $("#event-rows");
  try {
    const events = await api("/api/events?" + query);
    if (request !== eventRequest) return;
    if (!events.length) {
      const row = element("tr");
      const cell = element("td", "No incidents match these filters.");
      cell.colSpan = 6;
      row.append(cell);
      table.replaceChildren(row);
      return;
    }
    table.replaceChildren(...events.map((event) => {
      const row = element("tr");
      const timestamp = element("td", new Date(event.captured_at).toLocaleTimeString());
      timestamp.append(element("small", event.source_time.toFixed(1) + " s in video"));
      const zone = element("td", event.zone_name);
      zone.append(element("small", categories[event.category] || "Crowd anomaly"));
      const severity = element("td"), label = element("span", event.level, "badge");
      label.dataset.level = event.level;
      severity.append(label);
      const previewCell = element("td");
      const preview = element("button", "View", "frame-link");
      preview.type = "button";
      preview.addEventListener("click", () => {
        $("#snapshot-image").src = event.snapshot;
        $("#snapshot").showModal();
      });
      previewCell.append(preview);
      row.append(timestamp, zone, severity, element("td", event.score.toFixed(0) + "/100"),
        element("td", event.details.risk.explanation.join(". ")), previewCell);
      return row;
    }));
  } catch (error) {
    const row = element("tr"), cell = element("td", error.message);
    cell.colSpan = 6;
    row.append(cell);
    if (request === eventRequest) table.replaceChildren(row);
  }
}

function showSourceInputs() {
  const mode = $("#source-mode").value;
  $("#scenario-option").hidden = mode !== "demo";
  $("#device-option").hidden = mode !== "webcam";
  $("#path-option").hidden = mode !== "file" && mode !== "stream";
  $("#loop-option").hidden = mode !== "file";
}

async function loadConfig() {
  config = await api("/api/config");
  const mode = config.source.mode;
  $("#settings-open").hidden = config.public_demo;
  $("#run-mode").textContent = config.public_demo ? "Public demo" : "Local session";
  $("#source-description").textContent = (mode === "demo"
    ? "Synthetic footage · " + (categories[config.source.scenario] || "Normal flow")
    : {file: "Video file", webcam: "Webcam", stream: "Network stream"}[mode])
    + (config.calibrated ? " · Ground calibrated" : " · Image-space measurements");
  $("#source-mode").value = mode;
  $("#scenario").value = config.source.scenario;
  $("#device").value = config.source.device;
  $("#loop").checked = config.source.loop;
  for (const id of ["elevated", "warning", "critical"]) $("#" + id).value = config.thresholds[id];
  showSourceInputs();
}

async function updateSetting(path, method, body) {
  $("#settings-status").textContent = "Applying settings…";
  try {
    const options = {method};
    if (body) {
      options.headers = {"Content-Type": "application/json"};
      options.body = JSON.stringify(body);
    }
    await api(path, options);
    await loadConfig();
    $("#settings-status").textContent = "Settings applied.";
  } catch (error) {
    $("#settings-status").textContent = error.message;
  }
}

$("#settings-open").addEventListener("click", () => $("#settings").showModal());
$("#source-mode").addEventListener("change", showSourceInputs);
$("#source-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const mode = $("#source-mode").value;
  updateSetting("/api/source", "PUT", {
    mode, scenario: $("#scenario").value, device: Number($("#device").value),
    path: mode === "file" || mode === "stream" ? $("#source-path").value.trim() : null,
    loop: mode === "demo" || $("#loop").checked
  });
});
$("#threshold-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const body = {...config.thresholds};
  for (const id of ["elevated", "warning", "critical"]) body[id] = Number($("#" + id).value);
  updateSetting("/api/thresholds", "PUT", body);
});
$("#reload").addEventListener("click", () => updateSetting("/api/config/reload", "POST"));
for (const button of document.querySelectorAll("[data-close]")) {
  button.addEventListener("click", () => $("#" + button.dataset.close).close());
}
$("#snapshot").addEventListener("close", () => $("#snapshot-image").removeAttribute("src"));
for (const input of Object.values(overlay)) input.addEventListener("change", drawVideo);
$("#heatmap").addEventListener("change", drawVideo);
$("#zone-filter").addEventListener("change", refreshEvents);
$("#level-filter").addEventListener("change", refreshEvents);
window.addEventListener("resize", drawGraphs);
for (const link of document.querySelectorAll("nav a")) {
  link.addEventListener("click", () => {
    document.querySelector("nav .active")?.classList.remove("active");
    link.classList.add("active");
  });
}
setInterval(() => {$("#clock").textContent = new Date().toLocaleTimeString();}, 1000);
setInterval(refreshEvents, 10000);
loadConfig().catch((error) => {$("#source-description").textContent = error.message;});
refreshEvents();
receive();
