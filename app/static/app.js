// NeoPixel front end. All values from the API are inserted with textContent.
const $ = (id) => document.getElementById(id);
const fmt = (n, d = 0) => Number(n).toLocaleString("en-US", { maximumFractionDigits: d, minimumFractionDigits: d });
const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text !== undefined) e.textContent = text; return e; };

let configs = [];
let currentBlob = null;

// ---------- tabs ----------
document.querySelectorAll(".tabs button").forEach((b) => b.addEventListener("click", () => {
  document.querySelectorAll(".tabs button").forEach((x) => x.setAttribute("aria-selected", x === b ? "true" : "false"));
  document.querySelectorAll(".tab-panel").forEach((p) => { p.hidden = p.id !== `tab-${b.dataset.tab}`; });
  if (b.dataset.tab === "results") loadResults();
}));

// ---------- configs ----------
async function loadConfigs() {
  const r = await fetch("/api/configs");
  const data = await r.json();
  configs = data.configs;
  $("warning").hidden = !data.random_weights;
  const sel = $("config");
  sel.replaceChildren();
  configs.forEach((c) => {
    const o = el("option", null, `${c.label} · ${fmt(c.payload_bytes)} B`);
    o.value = c.key;
    sel.append(o);
  });
  showFacts();
}

function selected() { return configs.find((c) => c.key === $("config").value); }

function showFacts() {
  const c = selected();
  if (!c) return;
  const dl = $("config-facts");
  dl.replaceChildren();
  const rows = [
    ["Camera runs", `stem + stages 1–${c.split}`],
    ["Bottleneck", `${c.channels} channels, ${c.bits} bit${c.bits > 1 ? "s" : ""} per value`],
    ["Payload", `${fmt(c.payload_bytes)} bytes per frame`],
    ["Camera compute", `${fmt(c.camera_mmacs, 1)} M MACs`],
  ];
  rows.forEach(([k, v]) => { dl.append(el("dt", null, k), el("dd", null, v)); });
}
$("config").addEventListener("change", showFacts);

// ---------- image input ----------
function setImage(blob) {
  currentBlob = blob;
  const img = $("original");
  img.src = URL.createObjectURL(blob);
  img.hidden = false;
  $("drop-hint").hidden = true;
  $("run").disabled = false;
  $("error").textContent = "";
}
$("file").addEventListener("change", (e) => { if (e.target.files[0]) setImage(e.target.files[0]); });
const drop = $("drop");
drop.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); $("file").click(); } });
["dragenter", "dragover"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
drop.addEventListener("drop", (e) => { const f = e.dataTransfer.files[0]; if (f && f.type.startsWith("image/")) setImage(f); });

let stream = null;
$("webcam-btn").addEventListener("click", async () => {
  if (stream) { stream.getTracks().forEach((t) => t.stop()); stream = null; $("video").hidden = true; $("snap-btn").hidden = true; $("webcam-btn").textContent = "Use webcam"; return; }
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: true });
    $("video").srcObject = stream; $("video").hidden = false; $("snap-btn").hidden = false; $("webcam-btn").textContent = "Stop webcam";
  } catch (err) { $("error").textContent = "Could not open the webcam."; }
});
$("snap-btn").addEventListener("click", () => {
  const v = $("video"), c = $("canvas");
  c.width = v.videoWidth; c.height = v.videoHeight;
  c.getContext("2d").drawImage(v, 0, 0);
  c.toBlob((b) => setImage(b), "image/jpeg", 0.92);
});

// ---------- pipeline ----------
function bar(label, bytes, max, cls) {
  const row = el("div", `bar ${cls || ""}`);
  const track = el("div", "track"); const fill = el("div", "fill");
  // log scale so a 9-byte payload is still visible next to a 27 KB frame
  fill.style.width = `${Math.max(1.5, (Math.log10(bytes + 1) / Math.log10(max + 1)) * 100)}%`;
  track.append(fill);
  row.append(el("span", null, label), track, el("span", "num", `${fmt(bytes)} B`));
  return row;
}

function probRows(container, models) {
  container.replaceChildren();
  Object.entries(models).forEach(([name, p]) => {
    const row = el("div", "prob");
    const track = el("div", "track"); const fill = el("div", "fill");
    fill.style.width = `${(p.person * 100).toFixed(1)}%`;
    track.append(fill);
    row.append(el("span", null, `${name}: P(person)`), track, el("span", "num", `${(p.person * 100).toFixed(1)}%`));
    container.append(row);
  });
}

function hex(bytes, limit = 96) {
  const parts = [];
  for (let i = 0; i < Math.min(bytes.length, limit); i++) parts.push(bytes[i].toString(16).padStart(2, "0"));
  return parts.join(" ") + (bytes.length > limit ? ` … (+${bytes.length - limit} bytes)` : "");
}

async function errorText(r) {
  try { const j = await r.json(); return j.detail || r.statusText; } catch { return r.statusText; }
}

$("run").addEventListener("click", async () => {
  const c = selected();
  if (!currentBlob || !c) return;
  $("run").disabled = true;
  $("error").textContent = "";
  try {
    // 1) camera
    const form = new FormData();
    form.append("image", currentBlob, "frame.jpg");
    form.append("key", c.key);
    const r1 = await fetch("/api/camera/encode", { method: "POST", body: form });
    if (!r1.ok) throw new Error(await errorText(r1));
    const cam = await r1.json();
    $("preview").src = `data:image/png;base64,${cam.preview_png_b64}`;
    $("preview").hidden = false;
    $("cam-macs").textContent = `${fmt(c.camera_mmacs, 1)} M`;
    $("cam-time").textContent = `${fmt(cam.camera_ms_on_this_pc, 1)} ms on this PC`;
    const message = Uint8Array.from(atob(cam.message_b64), (ch) => ch.charCodeAt(0));

    // 2) link
    $("link-bytes").textContent = `${fmt(cam.payload_bytes)} B features + ${cam.header_bytes} B header`;
    const max = cam.raw_frame_bytes;
    $("bars").replaceChildren(
      bar("Raw 96×96 RGB frame", cam.raw_frame_bytes, max),
      bar("JPEG of the frame (q=75)", cam.jpeg75_bytes, max),
      bar("Split payload", cam.payload_bytes, max, "payload"));
    $("latency").replaceChildren(...Object.entries(cam.estimated_latency_ms)
      .map(([k, v]) => el("span", null, `${k}: ~${fmt(v, 1)} ms`)));
    $("hex").textContent = hex(message);

    // 3) server: send the exact bytes
    const [r2, r3] = await Promise.all([
      fetch(`/api/server/infer?key=${encodeURIComponent(c.key)}`, { method: "POST", headers: { "Content-Type": "application/octet-stream" }, body: message }),
      fetch("/api/reference", { method: "POST", body: (() => { const f = new FormData(); f.append("image", currentBlob, "frame.jpg"); return f; })() }),
    ]);
    if (!r2.ok) throw new Error(await errorText(r2));
    const srv = await r2.json();
    const ref = r3.ok ? await r3.json() : { models: {} };
    const v = $("verdict");
    v.textContent = srv.prediction === "person" ? "Person detected" : "No person";
    v.className = `verdict ${srv.prediction === "person" ? "person" : "none"}`;
    $("srv-time").textContent = `received ${fmt(srv.received_bytes)} B · ${fmt(srv.server_ms_on_this_pc, 1)} ms`;
    probRows($("split-probs"), { "Split model": srv.probabilities });
    probRows($("ref-probs"), ref.models);
  } catch (err) {
    $("error").textContent = err.message || String(err);
  } finally {
    $("run").disabled = false;
  }
});

// ---------- results ----------
let resultsLoaded = false;
function table(id, rows, cols) {
  const t = $(id);
  t.replaceChildren();
  if (!rows.length) { t.append(el("caption", "muted", "No table found in outputs/tables.")); return; }
  const head = el("tr");
  cols.forEach(([k, label]) => head.append(el("th", null, label || k)));
  const thead = el("thead"); thead.append(head);
  const tbody = el("tbody");
  rows.forEach((r) => {
    const tr = el("tr");
    cols.forEach(([k, , f]) => {
      const raw = r[k];
      const num = raw !== "" && raw !== undefined && !isNaN(Number(raw));
      tr.append(el("td", num ? "n" : null, f ? f(raw) : raw ?? ""));
    });
    tbody.append(tr);
  });
  t.append(thead, tbody);
}
const pct = (x) => `${(Number(x) * 100).toFixed(1)}%`;

async function loadResults() {
  if (resultsLoaded) return;
  resultsLoaded = true;
  const d = await (await fetch("/api/results")).json();
  const best = d.model_comparison.reduce((a, b) => (Number(b.Accuracy) > Number(a?.Accuracy || 0) ? b : a), null);
  const cnn = d.model_comparison.find((m) => m.Model === "NeoPixelCNN");
  const splits = d.split_results.filter((s) => s.Bits !== "" && Number(s.Bits) < 32 && Number(s.Split) > 0);
  const smallest = splits.reduce((a, b) => (Number(b.Bytes) < Number(a?.Bytes || Infinity) ? b : a), null);
  const kpis = [
    cnn && [pct(cnn.Accuracy), `NeoPixelCNN test accuracy (${fmt(cnn.Params_M, 2)} M params)`],
    best && [pct(best.Accuracy), `Best model: ${best.Model}`],
    smallest && [`${fmt(smallest.Bytes)} B`, `Smallest split payload, ${pct(smallest.Accuracy)} accuracy`],
  ].filter(Boolean);
  $("kpis").replaceChildren(...kpis.map(([v, l]) => { const k = el("div", "kpi"); k.append(el("div", "v", v), el("div", "l", l)); return k; }));
  table("t-models", d.model_comparison, [["Model"], ["Accuracy", null, pct], ["F1", null, pct], ["ROC_AUC", "ROC-AUC"], ["Params_M", "Params (M)"], ["MACs_M", "MACs (M)", (x) => fmt(x, 1)]]);
  table("t-splits", d.split_results, [["Config"], ["Bytes", "Bytes / frame", (x) => fmt(x)], ["Camera_MMACs", "Camera MMACs", (x) => fmt(x, 2)], ["Accuracy", null, pct], ["F1", null, pct]]);
  table("t-search", d.search_algorithms, [["Algorithm"], ["Success_rate", "Success rate", pct], ["Mean_evaluations", "Mean evaluations", (x) => fmt(x, 1)]]);
  $("gallery").replaceChildren(...d.figures.map((f) => {
    const fig = el("figure"); const img = el("img"); img.src = `/figures/${encodeURIComponent(f)}`; img.alt = f; img.loading = "lazy";
    const a = el("a"); a.href = img.src; a.target = "_blank"; a.rel = "noopener"; a.append(img);
    fig.append(a, el("figcaption", null, f.replace(/_/g, " ").replace(".png", "")));
    return fig;
  }));
}

loadConfigs().catch(() => { $("error").textContent = "Could not reach the API."; });
