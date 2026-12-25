"use strict";
/* 253 Image Classifier Demo - canvas features + k-NN heuristic. Not a neural network. */

var FEATURE_NAMES = ["Red mean", "Green mean", "Blue mean", "Brightness", "Saturation",
  "Edge density", "Warm pixel share", "Green pixel share", "Blue pixel share",
  "Dark pixel share", "Bright pixel share"];

/* Hand-made sample feature vectors: [r,g,b,brightness,saturation,edge,warm,green,blue,dark,bright] */
var SAMPLE_VECTORS = [
  { name: "Sky A", category: "Sky and Clouds", v: [0.55, 0.70, 0.90, 0.72, 0.39, 0.05, 0.00, 0.02, 0.55, 0.00, 0.35] },
  { name: "Sky B", category: "Sky and Clouds", v: [0.65, 0.78, 0.94, 0.79, 0.31, 0.04, 0.00, 0.01, 0.45, 0.00, 0.50] },
  { name: "Sky C", category: "Sky and Clouds", v: [0.42, 0.62, 0.88, 0.64, 0.52, 0.07, 0.00, 0.03, 0.70, 0.00, 0.18] },
  { name: "Ocean A", category: "Ocean and Water", v: [0.08, 0.35, 0.65, 0.36, 0.88, 0.08, 0.00, 0.05, 0.85, 0.05, 0.00] },
  { name: "Ocean B", category: "Ocean and Water", v: [0.10, 0.45, 0.70, 0.42, 0.86, 0.10, 0.00, 0.10, 0.80, 0.02, 0.02] },
  { name: "Ocean C", category: "Ocean and Water", v: [0.05, 0.28, 0.52, 0.28, 0.90, 0.07, 0.00, 0.02, 0.88, 0.12, 0.00] },
  { name: "Forest A", category: "Forest and Greenery", v: [0.15, 0.45, 0.18, 0.26, 0.60, 0.18, 0.02, 0.70, 0.00, 0.15, 0.00] },
  { name: "Forest B", category: "Forest and Greenery", v: [0.20, 0.55, 0.22, 0.32, 0.60, 0.15, 0.05, 0.75, 0.00, 0.05, 0.02] },
  { name: "Forest C", category: "Forest and Greenery", v: [0.12, 0.38, 0.15, 0.22, 0.61, 0.20, 0.00, 0.65, 0.00, 0.25, 0.00] },
  { name: "Desert A", category: "Desert and Sand", v: [0.82, 0.66, 0.42, 0.63, 0.49, 0.05, 0.75, 0.00, 0.00, 0.00, 0.20] },
  { name: "Desert B", category: "Desert and Sand", v: [0.78, 0.60, 0.36, 0.58, 0.54, 0.06, 0.80, 0.00, 0.00, 0.00, 0.12] },
  { name: "Desert C", category: "Desert and Sand", v: [0.86, 0.72, 0.50, 0.69, 0.42, 0.04, 0.68, 0.00, 0.00, 0.00, 0.30] },
  { name: "Sunset A", category: "Sunset and Warm Light", v: [0.88, 0.45, 0.20, 0.51, 0.77, 0.08, 0.92, 0.00, 0.00, 0.02, 0.10] },
  { name: "Sunset B", category: "Sunset and Warm Light", v: [0.80, 0.38, 0.22, 0.47, 0.73, 0.09, 0.88, 0.00, 0.02, 0.06, 0.05] },
  { name: "Sunset C", category: "Sunset and Warm Light", v: [0.92, 0.55, 0.25, 0.57, 0.73, 0.07, 0.95, 0.00, 0.00, 0.00, 0.18] },
  { name: "Night A", category: "Night and Dark Scene", v: [0.05, 0.06, 0.12, 0.08, 0.50, 0.06, 0.00, 0.00, 0.20, 0.85, 0.01] },
  { name: "Night B", category: "Night and Dark Scene", v: [0.08, 0.08, 0.14, 0.10, 0.43, 0.08, 0.02, 0.00, 0.25, 0.78, 0.03] },
  { name: "Night C", category: "Night and Dark Scene", v: [0.04, 0.05, 0.08, 0.06, 0.50, 0.04, 0.00, 0.00, 0.15, 0.90, 0.00] },
  { name: "Snow A", category: "Snow and Bright Scene", v: [0.92, 0.93, 0.95, 0.93, 0.03, 0.04, 0.00, 0.00, 0.02, 0.00, 0.88] },
  { name: "Snow B", category: "Snow and Bright Scene", v: [0.88, 0.90, 0.94, 0.91, 0.06, 0.05, 0.00, 0.00, 0.05, 0.00, 0.82] },
  { name: "Snow C", category: "Snow and Bright Scene", v: [0.85, 0.87, 0.88, 0.87, 0.03, 0.06, 0.01, 0.00, 0.02, 0.00, 0.75] },
  { name: "City A", category: "City and Indoor Neutral", v: [0.48, 0.47, 0.46, 0.47, 0.08, 0.22, 0.05, 0.02, 0.02, 0.10, 0.08] },
  { name: "City B", category: "City and Indoor Neutral", v: [0.55, 0.53, 0.50, 0.53, 0.10, 0.25, 0.08, 0.02, 0.02, 0.06, 0.14] },
  { name: "City C", category: "City and Indoor Neutral", v: [0.42, 0.42, 0.44, 0.43, 0.07, 0.20, 0.02, 0.02, 0.05, 0.14, 0.05] }
];

function escapeHtml(s) {
  return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;").replace(/'/g, "&#39;");
}

/* Pure logic: data is RGBA array-like, width/height in pixels. */
function extractFeatures(data, width, height) {
  var count = width * height;
  if (!data || count <= 0 || data.length < count * 4) { return null; }
  var rSum = 0, gSum = 0, bSum = 0, satSum = 0;
  var warm = 0, green = 0, blue = 0, dark = 0, bright = 0;
  var hist = { r: [0,0,0,0,0,0,0,0], g: [0,0,0,0,0,0,0,0], b: [0,0,0,0,0,0,0,0] };
  var lum = new Float32Array(count);
  for (var i = 0; i < count; i++) {
    var r = data[i * 4], g = data[i * 4 + 1], b = data[i * 4 + 2];
    rSum += r; gSum += g; bSum += b;
    var mx = Math.max(r, g, b), mn = Math.min(r, g, b);
    satSum += mx === 0 ? 0 : (mx - mn) / mx;
    var brightness = (r + g + b) / 3;
    lum[i] = brightness;
    if (r > b + 30) { warm++; }
    if (g > r + 20 && g > b + 20) { green++; }
    if (b > r + 20 && b > g + 10) { blue++; }
    if (brightness < 60) { dark++; }
    if (brightness > 200) { bright++; }
    hist.r[Math.min(7, Math.floor(r / 32))]++;
    hist.g[Math.min(7, Math.floor(g / 32))]++;
    hist.b[Math.min(7, Math.floor(b / 32))]++;
  }
  var edgeCount = 0, edgeTotal = 0;
  for (var y = 0; y < height; y++) {
    for (var x = 0; x < width - 1; x++) {
      var idx = y * width + x;
      edgeTotal++;
      if (Math.abs(lum[idx] - lum[idx + 1]) > 40) { edgeCount++; }
    }
  }
  var vector = [
    rSum / count / 255, gSum / count / 255, bSum / count / 255,
    (rSum + gSum + bSum) / count / 3 / 255,
    satSum / count,
    edgeTotal ? edgeCount / edgeTotal : 0,
    warm / count, green / count, blue / count, dark / count, bright / count
  ];
  ["r", "g", "b"].forEach(function (ch) {
    hist[ch] = hist[ch].map(function (n) { return Math.round(n / count * 1000) / 10; });
  });
  return { vector: vector, histogram: hist, pixelCount: count };
}

function distance(a, b) {
  var s = 0;
  for (var i = 0; i < a.length; i++) { var d = a[i] - b[i]; s += d * d; }
  return Math.sqrt(s);
}

/* Pure logic: k-NN vote. Shares are relative vote shares, never accuracy. */
function classify(vector, k) {
  if (!vector || vector.length !== FEATURE_NAMES.length) { return null; }
  var kk = Math.max(1, Math.min(k || 3, SAMPLE_VECTORS.length));
  var scored = SAMPLE_VECTORS.map(function (s) {
    return { name: s.name, category: s.category, distance: distance(vector, s.v) };
  }).sort(function (a, b) { return a.distance - b.distance; });
  var neighbors = scored.slice(0, kk);
  var votes = {}, totalVote = 0;
  neighbors.forEach(function (n) {
    var w = 1 / (n.distance + 0.01);
    votes[n.category] = (votes[n.category] || 0) + w;
    totalVote += w;
  });
  var ranked = Object.keys(votes).map(function (cat) {
    return { category: cat, share: Math.round(votes[cat] / totalVote * 1000) / 10 };
  }).sort(function (a, b) { return b.share - a.share; });
  return { label: ranked[0].category, ranked: ranked, neighbors: neighbors, k: kk };
}

var HISTORY_KEY = "classifier253History";
var memoryHistory = null;
function loadHistory() {
  try {
    var raw = localStorage.getItem(HISTORY_KEY);
    var arr = raw ? JSON.parse(raw) : [];
    if (Array.isArray(arr) && arr.length) { memoryHistory = arr; return arr; }
    return memoryHistory || (Array.isArray(arr) ? arr : []);
  } catch (e) { return memoryHistory || []; }
}
function saveHistory(arr) {
  memoryHistory = arr.slice(0, 20);
  try { localStorage.setItem(HISTORY_KEY, JSON.stringify(memoryHistory)); } catch (e) { /* in-memory only */ }
}

function $(id) { return document.getElementById(id); }
var hasImage = false;
var imageSource = "";
var drawing = false;
var lastPos = null;

function getCtx() {
  try {
    var c = $("stage");
    return c && c.getContext ? c.getContext("2d") : null;
  } catch (e) { return null; }
}
function showError(msg) {
  var e = $("errorMsg");
  e.textContent = msg;
  e.hidden = !msg;
}
function setCanvasState(ready, source) {
  hasImage = ready;
  imageSource = source || "";
  $("canvasHint").textContent = ready
    ? "Ready: " + imageSource + ". Press Classify image."
    : "Canvas is empty. Upload, pick a sample, or draw below.";
}

/* Built-in sample scenes, drawn with flat shapes only. */
var SCENES = {
  "Sky": function (ctx, W, H) {
    ctx.fillStyle = "#7db8e8"; ctx.fillRect(0, 0, W, H);
    ctx.fillStyle = "#a8d0f0"; ctx.fillRect(0, 0, W, H * 0.45);
    ctx.fillStyle = "#ffffff";
    [[90, 70, 55], [150, 60, 40], [330, 90, 60], [395, 80, 42]].forEach(function (c) {
      ctx.beginPath(); ctx.arc(c[0], c[1], c[2] * 0.55, 0, 7); ctx.fill();
      ctx.beginPath(); ctx.arc(c[0] + c[2] * 0.6, c[1] + 8, c[2] * 0.42, 0, 7); ctx.fill();
    });
    ctx.fillStyle = "#f7d154"; ctx.beginPath(); ctx.arc(425, 55, 30, 0, 7); ctx.fill();
  },
  "Ocean": function (ctx, W, H) {
    ctx.fillStyle = "#14509e"; ctx.fillRect(0, 0, W, H);
    ctx.fillStyle = "#1b6ac9"; ctx.fillRect(0, 0, W, H * 0.3);
    ctx.strokeStyle = "#7db8e8"; ctx.lineWidth = 4;
    for (var i = 0; i < 7; i++) {
      ctx.beginPath();
      for (var x = 0; x <= W; x += 16) {
        var y = 60 + i * 44 + Math.sin(x / 38 + i) * 7;
        if (x === 0) { ctx.moveTo(x, y); } else { ctx.lineTo(x, y); }
      }
      ctx.stroke();
    }
  },
  "Forest": function (ctx, W, H) {
    ctx.fillStyle = "#2e6b2e"; ctx.fillRect(0, 0, W, H);
    ctx.fillStyle = "#3f8f3f"; ctx.fillRect(0, H * 0.72, W, H * 0.28);
    for (var i = 0; i < 9; i++) {
      var x = 30 + i * 52, h = 130 + (i % 3) * 42;
      ctx.fillStyle = "#5a3d1e"; ctx.fillRect(x - 5, H - 70, 10, 70);
      ctx.fillStyle = i % 2 ? "#1d5c1d" : "#267326";
      ctx.beginPath(); ctx.moveTo(x, H - 70 - h); ctx.lineTo(x - 30, H - 65); ctx.lineTo(x + 30, H - 65); ctx.closePath(); ctx.fill();
    }
  },
  "Desert": function (ctx, W, H) {
    ctx.fillStyle = "#e3c07f"; ctx.fillRect(0, 0, W, H);
    ctx.fillStyle = "#d9ae5f";
    ctx.beginPath(); ctx.moveTo(0, H * 0.62);
    ctx.quadraticCurveTo(W * 0.35, H * 0.42, W, H * 0.66);
    ctx.lineTo(W, H); ctx.lineTo(0, H); ctx.closePath(); ctx.fill();
    ctx.fillStyle = "#c9973f";
    ctx.beginPath(); ctx.moveTo(0, H * 0.85);
    ctx.quadraticCurveTo(W * 0.6, H * 0.66, W, H * 0.88);
    ctx.lineTo(W, H); ctx.lineTo(0, H); ctx.closePath(); ctx.fill();
    ctx.fillStyle = "#f2a541"; ctx.beginPath(); ctx.arc(80, 64, 34, 0, 7); ctx.fill();
  },
  "Sunset": function (ctx, W, H) {
    ctx.fillStyle = "#e86a2a"; ctx.fillRect(0, 0, W, H * 0.55);
    ctx.fillStyle = "#d94f1e"; ctx.fillRect(0, H * 0.55, W, H * 0.2);
    ctx.fillStyle = "#8a2f14"; ctx.fillRect(0, H * 0.75, W, H * 0.25);
    ctx.fillStyle = "#ffb03a"; ctx.beginPath(); ctx.arc(W / 2, H * 0.55, 58, 0, 7); ctx.fill();
    ctx.fillStyle = "#5c1f0d";
    ctx.beginPath(); ctx.moveTo(0, H); ctx.lineTo(120, H * 0.78); ctx.lineTo(240, H); ctx.closePath(); ctx.fill();
    ctx.beginPath(); ctx.moveTo(260, H); ctx.lineTo(390, H * 0.8); ctx.lineTo(W, H); ctx.closePath(); ctx.fill();
  },
  "Night": function (ctx, W, H) {
    ctx.fillStyle = "#0b1026"; ctx.fillRect(0, 0, W, H);
    ctx.fillStyle = "#f5f0d8"; ctx.beginPath(); ctx.arc(392, 66, 30, 0, 7); ctx.fill();
    ctx.fillStyle = "#0b1026"; ctx.beginPath(); ctx.arc(406, 58, 26, 0, 7); ctx.fill();
    ctx.fillStyle = "#ffffff";
    var seed = 7;
    for (var i = 0; i < 90; i++) {
      seed = (seed * 37 + 11) % 997;
      var x = seed % W; seed = (seed * 37 + 11) % 997;
      var y = seed % Math.floor(H * 0.75);
      ctx.fillRect(x, y, 2.4, 2.4);
    }
    ctx.fillStyle = "#060a18"; ctx.fillRect(0, H * 0.82, W, H * 0.18);
  },
  "Snow": function (ctx, W, H) {
    ctx.fillStyle = "#eef3f7"; ctx.fillRect(0, 0, W, H);
    ctx.fillStyle = "#ffffff"; ctx.fillRect(0, H * 0.55, W, H * 0.45);
    ctx.fillStyle = "#dbe7ef";
    ctx.beginPath(); ctx.moveTo(0, H * 0.62); ctx.lineTo(150, H * 0.3); ctx.lineTo(300, H * 0.62); ctx.closePath(); ctx.fill();
    ctx.beginPath(); ctx.moveTo(200, H * 0.62); ctx.lineTo(360, H * 0.26); ctx.lineTo(W, H * 0.62); ctx.closePath(); ctx.fill();
    ctx.fillStyle = "#ffffff";
    ctx.beginPath(); ctx.arc(120, H * 0.8, 34, 0, 7); ctx.fill();
    ctx.beginPath(); ctx.arc(120, H * 0.8 - 48, 24, 0, 7); ctx.fill();
  },
  "City": function (ctx, W, H) {
    ctx.fillStyle = "#8d9299"; ctx.fillRect(0, 0, W, H);
    var cols = ["#6e747c", "#7d838b", "#5f666f", "#878d94", "#70767f"];
    var x = 8;
    for (var i = 0; i < 6; i++) {
      var bw = 62 + (i % 3) * 12, bh = 170 + (i * 37) % 130;
      ctx.fillStyle = cols[i % cols.length];
      ctx.fillRect(x, H - bh - 42, bw, bh);
      ctx.fillStyle = "#c8ccd1";
      for (var wy = H - bh - 24; wy < H - 60; wy += 24) {
        for (var wx = x + 9; wx < x + bw - 12; wx += 20) { ctx.fillRect(wx, wy, 11, 14); }
      }
      x += bw + 10;
    }
    ctx.fillStyle = "#4c5157"; ctx.fillRect(0, H - 42, W, 42);
  }
};

function loadScene(name) {
  var ctx = getCtx();
  if (!ctx) { showError("Canvas is not available in this browser, so scenes cannot be drawn."); return; }
  var c = $("stage");
  ctx.clearRect(0, 0, c.width, c.height);
  SCENES[name](ctx, c.width, c.height);
  setCanvasState(true, "sample scene: " + name);
  showError("");
}

function renderResult(features, result) {
  $("resultEmpty").hidden = true;
  $("resultBody").hidden = false;
  $("verdict").textContent = result.label;
  $("verdictNote").textContent = "k = " + result.k + " nearest of 24 sample vectors. " +
    "Shares below are relative vote shares between categories, not accuracy. " +
    "Scanned " + features.pixelCount.toLocaleString() + " pixels from " + imageSource + ".";
  var rank = $("rankBars");
  rank.innerHTML = "";
  result.ranked.forEach(function (r, i) {
    var row = document.createElement("div");
    row.className = "barRow";
    row.innerHTML = '<span class="barName">' + escapeHtml(r.category) + '</span>' +
      '<div class="barTrack"><div class="barFill' + (i ? " alt" : "") + '" style="width:' + r.share + '%"></div></div>' +
      '<span class="barVal">' + r.share.toFixed(1) + "%</span>";
    rank.appendChild(row);
  });
  var fb = $("featureBars");
  fb.innerHTML = "";
  features.vector.forEach(function (v, i) {
    var row = document.createElement("div");
    row.className = "barRow";
    row.innerHTML = '<span class="barName">' + escapeHtml(FEATURE_NAMES[i]) + '</span>' +
      '<div class="barTrack"><div class="barFill feat" style="width:' + Math.round(v * 100) + '%"></div></div>' +
      '<span class="barVal">' + v.toFixed(2) + "</span>";
    fb.appendChild(row);
  });
  var hist = $("histogram");
  hist.innerHTML = "";
  [["r", "Red", "#e05252"], ["g", "Green", "#58b368"], ["b", "Blue", "#5b8dd9"]].forEach(function (ch) {
    var row = document.createElement("div");
    row.className = "histRow";
    var bars = features.histogram[ch[0]].map(function (pct) {
      return '<div class="histBar" title="' + pct + '%" style="height:' + Math.max(2, pct * 0.55) + 'px;background:' + ch[2] + '"></div>';
    }).join("");
    row.innerHTML = '<span class="histLabel">' + ch[1] + "</span>" + bars;
    hist.appendChild(row);
  });
  var nb = $("neighborBody");
  nb.innerHTML = "";
  result.neighbors.forEach(function (n) {
    var tr = document.createElement("tr");
    tr.innerHTML = "<td>" + escapeHtml(n.name) + "</td><td>" + escapeHtml(n.category) +
      '</td><td class="dist">' + n.distance.toFixed(3) + "</td>";
    nb.appendChild(tr);
  });
}

function renderHistory() {
  var history = loadHistory();
  var list = $("historyList");
  list.innerHTML = "";
  $("historyEmpty").hidden = history.length > 0;
  history.forEach(function (h) {
    var li = document.createElement("li");
    var when = "";
    try { when = new Date(h.at).toLocaleString(); } catch (e) { when = ""; }
    li.innerHTML = '<span class="hTag">' + escapeHtml(h.label) + '</span>' +
      '<span class="hMeta">from ' + escapeHtml(h.source) + " - top share " + Number(h.share).toFixed(1) +
      "% - " + escapeHtml(when) + "</span>";
    list.appendChild(li);
  });
}

function classifyCanvas() {
  if (!hasImage) {
    showError("Load an image first: upload a file, pick a sample scene, or draw on the canvas.");
    return null;
  }
  var ctx = getCtx();
  if (!ctx) { showError("Canvas is not available in this browser."); return null; }
  var c = $("stage"), img;
  try { img = ctx.getImageData(0, 0, c.width, c.height); }
  catch (e) { showError("Could not read the canvas pixels. Try a sample scene instead."); return null; }
  var features = extractFeatures(img.data, img.width, img.height);
  if (!features) { showError("Could not extract features from this image."); return null; }
  var result = classify(features.vector, Number($("kSelect").value));
  showError("");
  renderResult(features, result);
  var history = loadHistory();
  history.unshift({ label: result.label, source: imageSource, share: result.ranked[0].share, at: Date.now() });
  saveHistory(history);
  renderHistory();
  return result;
}

function canvasPos(ev) {
  var c = $("stage");
  var rect = c.getBoundingClientRect();
  var clientX = ev.touches && ev.touches[0] ? ev.touches[0].clientX : ev.clientX;
  var clientY = ev.touches && ev.touches[0] ? ev.touches[0].clientY : ev.clientY;
  return {
    x: (clientX - rect.left) * (c.width / rect.width),
    y: (clientY - rect.top) * (c.height / rect.height)
  };
}

function init() {
  var wrap = $("sampleBtns");
  Object.keys(SCENES).forEach(function (name) {
    var b = document.createElement("button");
    b.type = "button";
    b.className = "sampleBtn";
    b.textContent = name;
    b.addEventListener("click", function () { loadScene(name); });
    wrap.appendChild(b);
  });
  var ctx = getCtx();
  if (ctx) { ctx.fillStyle = "#ffffff"; ctx.fillRect(0, 0, $("stage").width, $("stage").height); }

  $("fileInput").addEventListener("change", function () {
    var file = this.files && this.files[0];
    if (!file) { return; }
    if (file.type.indexOf("image/") !== 0) {
      showError("That file is not an image. Choose a PNG, JPG or similar image file.");
      return;
    }
    if (file.size > 8 * 1024 * 1024) {
      showError("Image is larger than 8 MB. Choose a smaller file.");
      return;
    }
    $("fileName").textContent = file.name + " (" + Math.round(file.size / 1024) + " KB)";
    var url;
    try { url = URL.createObjectURL(file); }
    catch (e) { showError("This browser cannot open local files here."); return; }
    var img = new Image();
    img.onload = function () {
      var c = $("stage"), cx = getCtx();
      if (!cx) { showError("Canvas is not available in this browser."); return; }
      cx.fillStyle = "#ffffff"; cx.fillRect(0, 0, c.width, c.height);
      var scale = Math.max(c.width / img.width, c.height / img.height);
      var w = img.width * scale, h = img.height * scale;
      cx.drawImage(img, (c.width - w) / 2, (c.height - h) / 2, w, h);
      try { URL.revokeObjectURL(url); } catch (e) { /* ignore */ }
      setCanvasState(true, "uploaded file: " + file.name);
      showError("");
    };
    img.onerror = function () { showError("Could not load that image file. Try another one."); };
    img.src = url;
  });

  var stage = $("stage");
  function startDraw(ev) {
    drawing = true;
    lastPos = canvasPos(ev);
    drawDot(lastPos);
    if (ev.preventDefault) { ev.preventDefault(); }
  }
  function moveDraw(ev) {
    if (!drawing) { return; }
    var pos = canvasPos(ev);
    var cx = getCtx();
    if (cx && lastPos) {
      cx.strokeStyle = $("brushColor").value;
      cx.lineWidth = Number($("brushSize").value);
      cx.lineCap = "round"; cx.lineJoin = "round";
      cx.beginPath(); cx.moveTo(lastPos.x, lastPos.y); cx.lineTo(pos.x, pos.y); cx.stroke();
      setCanvasState(true, "your drawing");
    }
    lastPos = pos;
    if (ev.preventDefault) { ev.preventDefault(); }
  }
  function drawDot(pos) {
    var cx = getCtx();
    if (!cx) { return; }
    cx.fillStyle = $("brushColor").value;
    cx.beginPath();
    cx.arc(pos.x, pos.y, Number($("brushSize").value) / 2, 0, 7);
    cx.fill();
    setCanvasState(true, "your drawing");
  }
  stage.addEventListener("mousedown", startDraw);
  stage.addEventListener("mousemove", moveDraw);
  stage.addEventListener("mouseup", function () { drawing = false; });
  stage.addEventListener("mouseleave", function () { drawing = false; });
  stage.addEventListener("touchstart", startDraw, { passive: false });
  stage.addEventListener("touchmove", moveDraw, { passive: false });
  stage.addEventListener("touchend", function () { drawing = false; });

  $("brushSize").addEventListener("input", function () { $("brushSizeVal").textContent = this.value; });
  $("btnFill").addEventListener("click", function () {
    var cx = getCtx();
    if (!cx) { showError("Canvas is not available in this browser."); return; }
    cx.fillStyle = $("brushColor").value;
    cx.fillRect(0, 0, stage.width, stage.height);
    setCanvasState(true, "solid fill " + $("brushColor").value);
    showError("");
  });
  $("btnClear").addEventListener("click", function () {
    var cx = getCtx();
    if (cx) { cx.fillStyle = "#ffffff"; cx.fillRect(0, 0, stage.width, stage.height); }
    setCanvasState(false, "");
    $("fileName").textContent = "No file chosen. PNG or JPG, up to 8 MB.";
  });
  $("btnClassify").addEventListener("click", classifyCanvas);
  $("btnClearHistory").addEventListener("click", function () { saveHistory([]); renderHistory(); });
  renderHistory();
}

if (typeof document !== "undefined" && document.getElementById("stage")) { init(); }

var api253 = { extractFeatures: extractFeatures, classify: classify, distance: distance,
  escapeHtml: escapeHtml, SAMPLE_VECTORS: SAMPLE_VECTORS, FEATURE_NAMES: FEATURE_NAMES, SCENES: SCENES };
if (typeof window !== "undefined") { window.Classifier253 = api253; }
if (typeof module !== "undefined" && module.exports) { module.exports = api253; }
