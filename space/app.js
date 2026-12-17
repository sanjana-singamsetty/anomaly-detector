// Static replay: score candidates with the ONNX ranker, page under a hard daily cap, measure.
(async function () {
  const $ = (id) => document.getElementById(id);
  const D = await (await fetch("data.json")).json();
  const buf = await (await fetch("ranker.onnx")).arrayBuffer();
  $("size").textContent = (buf.byteLength / 1024).toFixed(0) + " KB";
  $("team").textContent = D.team;
  $("budget").textContent = D.budget;

  ort.env.wasm.numThreads = 1;
  const sess = await ort.InferenceSession.create(buf, { executionProviders: ["wasm"] });
  const n = D.candidates.length, k = D.features.length;
  const X = new Float32Array(n * k);
  D.candidates.forEach((c, i) => X.set(c.x, i * k));
  const out = await sess.run({ [sess.inputNames[0]]: new ort.Tensor("float32", X, [n, k]) });
  const probT = out[sess.outputNames[1]];
  const prob = Array.from({ length: n }, (_, i) => probT.data[i * 2 + 1]);

  const order = D.candidates.map((c, i) => i).sort((a, b) => D.candidates[a].t - D.candidates[b].t);
  const segsBy = {};
  D.segments.forEach((s) => (segsBy[s.m] = segsBy[s.m] || []).push(s));

  function replay(th) {
    const perDay = {}, pages = [], sup = [];
    for (const i of order) {
      if (prob[i] < th) continue;
      const c = D.candidates[i], day = Math.floor(c.t / 1440);
      perDay[day] = (perDay[day] || 0) + 1;
      if (perDay[day] <= D.budget) pages.push(c); else if (c.s) sup.push(c);
    }
    const scored = pages.filter((c) => c.s);
    const hit = new Set();
    let tp = 0;
    const marks = [];
    for (const c of scored) {
      const segs = segsBy[c.m] || [];
      let ok = false;
      for (let j = 0; j < segs.length; j++) {
        const key = c.m + ":" + j;
        if (!hit.has(key) && c.t - 0 >= segs[j].a && c.t <= segs[j].b) { hit.add(key); ok = true; break; }
      }
      if (ok) tp++;
      marks.push({ c, ok });
    }
    return { pages: scored.length, tp, prec: scored.length ? tp / scored.length : null,
             rec: D.segments.length ? hit.size / D.segments.length : null, sup, marks };
  }

  const cv = $("tl"), g = cv.getContext("2d");
  const t0 = Math.min(...Object.values(D.score_start));
  const t1 = Math.max(...D.candidates.map((c) => c.t), ...D.segments.map((s) => s.b));
  function draw(r) {
    const W = cv.width, H = cv.height, L = 110, rowH = (H - 20) / D.machines.length;
    g.clearRect(0, 0, W, H);
    g.font = "12px system-ui"; g.fillStyle = "#9aa4b2";
    const x = (t) => L + ((t - t0) / (t1 - t0)) * (W - L - 10);
    D.machines.forEach((m, i) => {
      const y = 10 + i * rowH;
      g.fillStyle = "#9aa4b2"; g.fillText(m, 6, y + rowH / 2 + 4);
      g.fillStyle = "rgba(255,196,0,.28)";
      (segsBy[m] || []).forEach((s) => g.fillRect(x(s.a), y + 2, Math.max(2, x(s.b) - x(s.a)), rowH - 4));
      const row = (c, col) => { if (c.m === m && c.t >= t0) { g.fillStyle = col; g.fillRect(x(c.t) - 1, y + 4, 3, rowH - 8); } };
      r.sup.forEach((c) => row(c, "#6b7280"));
      r.marks.forEach(({ c, ok }) => row(c, ok ? "#3ddc97" : "#ff6b6b"));
    });
  }

  const fmt = (v) => (v == null ? "–" : v.toFixed(2));
  function update() {
    const th = parseFloat($("th").value);
    $("thv").textContent = th.toFixed(4);
    const r = replay(th);
    $("s-pages").textContent = r.pages; $("s-prec").textContent = fmt(r.prec);
    $("s-rec").textContent = fmt(r.rec); $("s-sup").textContent = r.sup.length;
    draw(r);
  }
  $("th").value = D.threshold;
  $("th").addEventListener("input", update);
  $("reset").addEventListener("click", () => { $("th").value = D.threshold; update(); });
  update();

  const tuned = replay(D.threshold), py = D.python_result;
  $("parity").textContent = `Parity at the tuned threshold for ${D.team}: browser ${tuned.pages} pages / ${tuned.tp} true, ` +
    `Python ${py.pages} pages / ${py.tp} true.`;
  const names = { C_full: "C. IsolationForest blend + grouping + cap", D_autoencoder: "D. tiny autoencoder instead of IF",
                  E_reranker: "E. LightGBM page re-ranker (this demo)" };
  const tb = document.querySelector("#head tbody");
  for (const [key, p] of Object.entries(D.headline)) {
    const tr = document.createElement("tr");
    tr.innerHTML = `<td>${names[key]}</td><td>${p.pages}</td><td>${fmt(p.precision)}</td><td>${fmt(p.recall)}</td><td>${p.delay.median ?? "–"}</td>`;
    tb.appendChild(tr);
  }
})().catch((e) => { document.querySelector("main").insertAdjacentHTML("beforeend", `<p class="note">Failed to load: ${e}</p>`); });
