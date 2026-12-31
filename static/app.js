(() => {
  const $ = (id) => document.getElementById(id);

  // State
  let lastAnalysis = null;
  let lastHumanized = null;
  let selectedStyle = "natural";
  let samplesCache = [];

  // Elements
  const inputText = $("inputText");
  const editorStats = $("editorStats");
  const btnScan = $("btnScan");
  const btnScanLabel = $("btnScanLabel");
  const btnQuickHumanize = $("btnQuickHumanize");
  const btnModeEdit = $("btnModeEdit");
  const btnModeHighlight = $("btnModeHighlight");
  const highlightCountBadge = $("highlightCountBadge");
  const editView = $("editView");
  const highlightView = $("highlightView");
  const highlightCanvas = $("highlightCanvas");
  const sentenceInspector = $("sentenceInspector");

  const btnUpload = $("btnUpload");
  const fileInput = $("fileInput");
  const fileBanner = $("fileBanner");
  const fileBannerText = $("fileBannerText");
  const fileBannerClose = $("fileBannerClose");
  const dropZone = $("dropZone");
  const dropOverlay = $("dropOverlay");

  const tabReportBtn = $("tabReportBtn");
  const tabHumanizerBtn = $("tabHumanizerBtn");
  const paneReport = $("paneReport");
  const paneHumanizer = $("paneHumanizer");
  const errorBox = $("errorBox");

  const reportEmptyState = $("reportEmptyState");
  const reportContent = $("reportContent");

  // Theme Toggle
  const themeToggleBtn = $("themeToggleBtn");
  const iconSun = $("iconSun");
  const iconMoon = $("iconMoon");

  function applyTheme(theme) {
    document.documentElement.setAttribute("data-theme", theme);
    localStorage.setItem("verihuman_theme", theme);
    if (theme === "dark") {
      iconSun.classList.remove("hidden");
      iconMoon.classList.add("hidden");
    } else {
      iconSun.classList.add("hidden");
      iconMoon.classList.remove("hidden");
    }
  }

  applyTheme(localStorage.getItem("verihuman_theme") || "light");
  themeToggleBtn.addEventListener("click", () => {
    const cur = document.documentElement.getAttribute("data-theme");
    applyTheme(cur === "dark" ? "light" : "dark");
  });

  // Error helper
  function showError(msg) {
    if (!msg) {
      errorBox.classList.add("hidden");
      errorBox.textContent = "";
      return;
    }
    errorBox.textContent = msg;
    errorBox.classList.remove("hidden");
  }

  // Editor word stats
  function updateWordStats() {
    const raw = inputText.value.trim();
    const words = raw ? raw.split(/\s+/).length : 0;
    editorStats.textContent = `${words.toLocaleString("id-ID")} kata • ${raw.length.toLocaleString("id-ID")} karakter`;
  }

  inputText.addEventListener("input", () => {
    updateWordStats();
    showError("");
  });

  // Mode switching (Edit vs Highlight)
  function switchEditorMode(mode) {
    if (mode === "highlight" && lastAnalysis) {
      btnModeEdit.classList.remove("active");
      btnModeHighlight.classList.add("active");
      editView.classList.add("hidden");
      highlightView.classList.remove("hidden");
    } else {
      btnModeEdit.classList.add("active");
      btnModeHighlight.classList.remove("active");
      editView.classList.remove("hidden");
      highlightView.classList.add("hidden");
    }
  }

  btnModeEdit.addEventListener("click", () => switchEditorMode("edit"));
  btnModeHighlight.addEventListener("click", () => switchEditorMode("highlight"));

  // Right Tabs switching
  function switchRightTab(tab) {
    if (tab === "humanizer") {
      tabHumanizerBtn.classList.add("active");
      tabReportBtn.classList.remove("active");
      paneHumanizer.classList.remove("hidden");
      paneReport.classList.add("hidden");
    } else {
      tabReportBtn.classList.add("active");
      tabHumanizerBtn.classList.remove("active");
      paneReport.classList.remove("hidden");
      paneHumanizer.classList.add("hidden");
    }
  }

  tabReportBtn.addEventListener("click", () => switchRightTab("report"));
  tabHumanizerBtn.addEventListener("click", () => switchRightTab("humanizer"));
  $("btnCtaHumanize").addEventListener("click", () => switchRightTab("humanizer"));

  // Copy & Clear
  $("btnCopyInput").addEventListener("click", async () => {
    if (!inputText.value) return;
    await navigator.clipboard.writeText(inputText.value);
    $("btnCopyInput").textContent = "Tersalin!";
    setTimeout(() => ($("btnCopyInput").textContent = "Salin"), 1400);
  });

  $("btnClear").addEventListener("click", () => {
    inputText.value = "";
    lastAnalysis = null;
    btnModeHighlight.disabled = true;
    highlightCountBadge.classList.add("hidden");
    fileBanner.classList.add("hidden");
    switchEditorMode("edit");
    reportContent.classList.add("hidden");
    reportEmptyState.classList.remove("hidden");
    showError("");
    updateWordStats();
    inputText.focus();
  });

  // Fetch status & samples
  async function loadStatus() {
    try {
      const res = await fetch("/api/status");
      const data = await res.json();
      if (data.detector_ready) {
        const auc = data.detector_info?.metrics?.full_doc_metrics?.roc_auc;
        $("detectorDot").className = "dot dot-ok";
        $("detectorStatusText").textContent = auc
          ? `Model Parquet Aktif (AUC ${(auc * 100).toFixed(1)}%)`
          : "Model Parquet Aktif";
      } else {
        $("detectorDot").className = "dot dot-warn";
        $("detectorStatusText").textContent = "Melatih Model Parquet...";
      }

      if (data.humanizer?.local_llm_ready) {
        $("llmDot").className = "dot dot-ok";
        const mName = (data.humanizer.model_name || "Qwen2.5").split(" ")[0];
        $("llmStatusText").textContent = `${mName} Offline Siap`;
        const optAuto = document.querySelector('#humanizeModeSelect option[value="auto"]');
        if (optAuto) {
          optAuto.textContent = `Otomatis (${mName} Lokal + Burstiness Sculptor)`;
        }
      } else {
        $("llmDot").className = "dot dot-ok";
        $("llmStatusText").textContent = "Offline Linguistic Engine Siap";
      }
    } catch (_) {
      $("detectorDot").className = "dot dot-warn";
      $("detectorStatusText").textContent = "Memeriksa Server...";
    }
  }

  async function loadSamples() {
    try {
      const res = await fetch("/api/samples");
      const data = await res.json();
      samplesCache = data.samples || [];
      const container = $("samplePills");
      container.innerHTML = "";
      samplesCache.forEach((s) => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "sample-pill";
        btn.textContent = s.title;
        btn.addEventListener("click", () => {
          inputText.value = s.text;
          fileBanner.classList.add("hidden");
          updateWordStats();
          switchEditorMode("edit");
          runDetection();
        });
        container.appendChild(btn);
      });
    } catch (_) {}
  }

  // Render detection results
  function renderAnalysis(data) {
    lastAnalysis = data;
    showError("");
    switchRightTab("report");
    reportEmptyState.classList.add("hidden");
    reportContent.classList.remove("hidden");

    // Verdict badge
    const vBadge = $("verdictBadge");
    vBadge.textContent = data.verdict;
    vBadge.className = `verdict-badge verdict-${data.verdict_code}`;
    $("langTag").textContent = data.language;
    $("confTag").textContent = `Keyakinan: ${data.confidence}`;

    // Radial gauge arc (circumference = 2 * pi * 58 = 364.4)
    const circum = 364.4;
    const arc = $("radialAiArc");
    const aiPct = data.ai_percentage;
    const humPct = data.human_percentage;
    const dash = Math.max(0, Math.min(circum, (aiPct / 100) * circum));
    arc.setAttribute("stroke-dasharray", `${dash.toFixed(1)} ${circum}`);

    if (data.verdict_code === "ai") {
      arc.style.stroke = "var(--ai-color)";
      $("gaugeMainPct").textContent = `${aiPct.toFixed(1)}%`;
      $("gaugeMainCaption").textContent = "Indikasi AI";
    } else if (data.verdict_code === "human") {
      arc.style.stroke = "var(--human-color)";
      // Show Human % arc when predominantly human
      const humDash = Math.max(0, Math.min(circum, (humPct / 100) * circum));
      arc.setAttribute("stroke-dasharray", `${humDash.toFixed(1)} ${circum}`);
      $("gaugeMainPct").textContent = `${humPct.toFixed(1)}%`;
      $("gaugeMainCaption").textContent = "Skor Human";
    } else {
      arc.style.stroke = "var(--mixed-color)";
      $("gaugeMainPct").textContent = `${aiPct.toFixed(1)}%`;
      $("gaugeMainCaption").textContent = "Campuran AI";
    }

    $("aiPctVal").textContent = `${aiPct.toFixed(1)}%`;
    $("humanPctVal").textContent = `${humPct.toFixed(1)}%`;

    // Stacked sentence bar
    const bd = data.breakdown;
    $("sentenceCountSummary").textContent = `${data.stats.sentence_count} kalimat • ${data.stats.word_count} kata`;
    $("barSegAi").style.width = `${bd.ai_sentences_pct}%`;
    $("barSegMixed").style.width = `${bd.mixed_sentences_pct}%`;
    $("barSegHuman").style.width = `${bd.human_sentences_pct}%`;
    $("bdAiTxt").textContent = `${bd.ai_sentences_pct}% (${bd.ai_sentence_count})`;
    $("bdMixedTxt").textContent = `${bd.mixed_sentences_pct}% (${bd.mixed_sentence_count})`;
    $("bdHumanTxt").textContent = `${bd.human_sentences_pct}% (${bd.human_sentence_count})`;

    // Perplexity & Burstiness
    const ppl = data.metrics.perplexity;
    const burst = data.metrics.burstiness_score;
    $("pplValue").textContent = ppl.toFixed(1);
    $("pplFill").style.width = `${Math.min(100, Math.max(8, (ppl / 95) * 100)).toFixed(0)}%`;
    $("pplStatus").textContent = data.metrics.perplexity_status;

    $("burstValue").textContent = `${burst.toFixed(0)}/100`;
    $("burstFill").style.width = `${Math.min(100, Math.max(6, burst)).toFixed(0)}%`;
    $("burstStatus").textContent = data.metrics.burstiness_status;

    // GLTR & Fast-DetectGPT Token Forensics
    if (data.metrics.gltr) {
      const g = data.metrics.gltr;
      const t10 = g.top10_pct || 0;
      const t100 = g.top100_pct || 0;
      const rest = Math.max(0, 100 - t10 - t100);
      $("gltrTop10Bar").style.width = `${t10.toFixed(1)}%`;
      $("gltrTop100Bar").style.width = `${t100.toFixed(1)}%`;
      $("gltrRestBar").style.width = `${rest.toFixed(1)}%`;
      $("gltrTop10Txt").textContent = `${t10.toFixed(1)}%`;
      $("gltrTop100Txt").textContent = `${t100.toFixed(1)}%`;
      $("gltrTailTxt").textContent = `${(g.tail_pct || 0).toFixed(1)}%`;
      const cv = data.metrics.curvature_norm ?? 0;
      $("curvatureBadge").textContent = `Curvature: ${cv >= 0 ? "+" : ""}${cv.toFixed(2)}`;
    }

    // Signals
    const sigContainer = $("signalsList");
    sigContainer.innerHTML = "";
    (data.signals || []).forEach((sig) => {
      const div = document.createElement("div");
      div.className = `signal-item signal-${sig.type}`;
      div.innerHTML = `<div class="signal-title">${escapeHtml(sig.title)}</div><div class="signal-detail">${escapeHtml(sig.detail)}</div>`;
      sigContainer.appendChild(div);
    });

    // Submodels transparency
    const subGrid = $("submodelsGrid");
    subGrid.innerHTML = "";
    const labelMap = {
      modernbert_neural: "ModernBERT Neural",
      fast_detectgpt_curvature: "Fast-DetectGPT",
      parquet_ensemble_model: "Parquet Ensemble",
      rlhf_structure_model: "Struktur RLHF",
      rlhf_discourse_model: "RLHF Discourse",
      lexical_ngram_model: "Lexical N-Gram",
      subword_char_model: "Subword Char",
      stylometric_lgbm_model: "Stylometric LGBM",
      indonesian_discourse_structure: "Wacana & Struktur ID",
      indonesian_discourse_model: "Discourse ID",
      universal_burstiness_lgbm: "Burstiness LGBM",
      perplexity_signal: "Perplexity Signal",
    };
    Object.entries(data.component_scores || {}).forEach(([k, v]) => {
      const val = Math.max(0, Math.min(100, Number(v) || 0));
      const barColor =
        val >= 64 ? "var(--ai-color)" : val >= 38 ? "var(--mixed-color)" : "var(--human-color)";
      const item = document.createElement("div");
      item.className = "submodel-box";
      item.innerHTML = `
        <div class="submodel-head">
          <span>${escapeHtml(labelMap[k] || k)}</span>
          <strong>${v}%</strong>
        </div>
        <div class="submodel-bar"><span style="width:${val}%;background:${barColor}"></span></div>
      `;
      subGrid.appendChild(item);
    });

    // Build Highlighted Sentences View
    renderSentenceHighlights(data.sentences || []);
    btnModeHighlight.disabled = false;
    highlightCountBadge.textContent = data.sentences.length;
    highlightCountBadge.classList.remove("hidden");
    switchEditorMode("highlight");
  }

  function renderSentenceHighlights(sentences) {
    highlightCanvas.innerHTML = "";
    sentenceInspector.classList.add("hidden");

    sentences.forEach((s, idx) => {
      const span = document.createElement("span");
      span.className = `hl-sent hl-${s.label}`;
      span.textContent = s.text + " ";
      if (s.label === "neutral") {
        span.title = `Baris Struktur (${s.kind === "reference" ? "Referensi" : "Judul/Subbab"}) — Dikecualikan dari skor AI`;
      } else {
        span.title = `Kalimat #${idx + 1}: ${s.ai_percentage}% AI | Perplexity ${s.perplexity}`;
      }
      span.addEventListener("click", () => {
        document.querySelectorAll(".hl-sent.selected").forEach((el) => el.classList.remove("selected"));
        span.classList.add("selected");
        if (s.label === "neutral") {
          sentenceInspector.innerHTML = `
            <div><strong>Baris Struktur / Referensi</strong></div>
            <div>Judul bab, subjudul, dan daftar pustaka dikecualikan otomatis agar tidak mendistorsi persentase AI.</div>
          `;
          sentenceInspector.classList.remove("hidden");
          return;
        }
        const lblText =
          s.label === "ai"
            ? "Terindikasi Bahasa AI"
            : s.label === "mixed"
            ? "Campuran (Mixed)"
            : "Tulisan Manusia (Human)";
        const markerNote =
          s.markers && s.markers.length
            ? ` • Frasa AI: "${s.markers.join('", "')}"`
            : "";
        const humPctSent = (100 - s.ai_percentage).toFixed(1);
        const lblColor =
          s.label === "ai"
            ? "var(--ai-color)"
            : s.label === "mixed"
            ? "var(--mixed-color)"
            : "var(--human-color)";
        sentenceInspector.innerHTML = `
          <div class="inspector-top">
            <div><strong>Kalimat #${idx + 1}</strong> &mdash; <span style="font-weight:700;color:${lblColor}">${lblText}</span></div>
            <div>AI: <strong>${s.ai_percentage}%</strong> &bull; Human: <strong>${humPctSent}%</strong> &bull; PPL: <strong>${s.perplexity}</strong>${escapeHtml(markerNote)}</div>
          </div>
          <div class="inspector-bar">
            <div class="bar-seg bar-ai" style="width:${s.ai_percentage}%"></div>
            <div class="bar-seg bar-human" style="width:${humPctSent}%"></div>
          </div>
        `;
        sentenceInspector.classList.remove("hidden");
      });
      highlightCanvas.appendChild(span);
    });
  }

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  // Run AI Detection
  async function runDetection() {
    const text = inputText.value.trim();
    if (!text) {
      showError("Silakan masukkan atau upload teks terlebih dahulu.");
      return;
    }
    btnScan.disabled = true;
    btnScanLabel.textContent = "Menganalisis...";
    showError("");

    try {
      const res = await fetch("/api/detect", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text }),
      });
      const payload = await res.json();
      if (!res.ok) {
        throw new Error(payload.detail || "Gagal menganalisis teks.");
      }
      renderAnalysis(payload);
    } catch (err) {
      showError(err.message);
    } finally {
      btnScan.disabled = false;
      btnScanLabel.textContent = "Cek Skor AI & Human";
    }
  }

  btnScan.addEventListener("click", runDetection);
  inputText.addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
      runDetection();
    }
  });

  // File Upload + Drag & Drop
  btnUpload.addEventListener("click", () => fileInput.click());
  fileInput.addEventListener("change", () => {
    if (fileInput.files && fileInput.files[0]) {
      handleFileUpload(fileInput.files[0]);
      fileInput.value = "";
    }
  });

  fileBannerClose.addEventListener("click", () => fileBanner.classList.add("hidden"));

  ["dragenter", "dragover"].forEach((ev) => {
    dropZone.addEventListener(ev, (e) => {
      e.preventDefault();
      dropOverlay.classList.remove("hidden");
    });
  });
  ["dragleave", "drop"].forEach((ev) => {
    dropZone.addEventListener(ev, (e) => {
      e.preventDefault();
      if (ev === "drop" || !dropZone.contains(e.relatedTarget)) {
        dropOverlay.classList.add("hidden");
      }
    });
  });
  dropZone.addEventListener("drop", (e) => {
    if (e.dataTransfer?.files?.length) {
      handleFileUpload(e.dataTransfer.files[0]);
    }
  });

  async function handleFileUpload(file) {
    showError("");
    btnScan.disabled = true;
    btnScanLabel.textContent = "Mengekstrak Dokumen...";
    try {
      const form = new FormData();
      form.append("file", file);
      form.append("auto_detect", "true");
      const res = await fetch("/api/upload", { method: "POST", body: form });
      const payload = await res.json();
      if (!res.ok) {
        throw new Error(payload.detail || "Gagal membaca dokumen.");
      }
      inputText.value = payload.text;
      updateWordStats();
      fileBannerText.textContent = `Dokumen dimuat: ${payload.meta.filename} (${payload.meta.word_count.toLocaleString("id-ID")} kata)`;
      fileBanner.classList.remove("hidden");
      if (payload.analysis) {
        renderAnalysis(payload.analysis);
      }
    } catch (err) {
      showError(err.message);
    } finally {
      btnScan.disabled = false;
      btnScanLabel.textContent = "Cek Skor AI & Human";
    }
  }

  // Humanizer Logic
  document.querySelectorAll("#styleGroup .pill-radio").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#styleGroup .pill-radio").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      selectedStyle = btn.dataset.style;
    });
  });

  async function runHumanizer() {
    const text = inputText.value.trim();
    if (!text) {
      switchRightTab("humanizer");
      showError("Masukkan teks di editor sebelah kiri terlebih dahulu untuk diubah ke bahasa human.");
      return;
    }
    switchRightTab("humanizer");
    showError("");

    const mode = $("humanizeModeSelect").value;
    const btnRun = $("btnRunHumanize");
    const lbl = $("btnRunHumanizeLabel");
    btnRun.disabled = true;
    btnQuickHumanize.disabled = true;
    lbl.textContent = "Sedang Menulis Ulang...";
    $("humanizeLoading").classList.remove("hidden");
    $("humanizeResultCard").classList.add("hidden");

    try {
      const res = await fetch("/api/humanize", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          text,
          style: selectedStyle,
          mode,
        }),
      });
      const payload = await res.json();
      if (!res.ok) {
        throw new Error(payload.detail || "Gagal men-generate bahasa human.");
      }
      lastHumanized = payload;
      $("humBeforeBadge").textContent = `${payload.before.ai_percentage.toFixed(1)}% AI (${payload.before.human_percentage.toFixed(1)}% Human)`;
      $("humAfterBadge").textContent = `${payload.after.human_percentage.toFixed(1)}% Human (${payload.after.ai_percentage.toFixed(1)}% AI)`;
      $("humEngineCaption").textContent = `Mesin: ${payload.engine} • Selesai dalam ${payload.elapsed_seconds} dtk`;
      $("humanizedOutput").value = payload.humanized_text;
      $("humanizeResultCard").classList.remove("hidden");
    } catch (err) {
      showError(err.message);
    } finally {
      $("humanizeLoading").classList.add("hidden");
      btnRun.disabled = false;
      btnQuickHumanize.disabled = false;
      lbl.textContent = "Generate Bahasa Human Sekarang";
    }
  }

  $("btnRunHumanize").addEventListener("click", runHumanizer);
  btnQuickHumanize.addEventListener("click", runHumanizer);

  $("btnCopyHumanized").addEventListener("click", async () => {
    const val = $("humanizedOutput").value;
    if (!val) return;
    await navigator.clipboard.writeText(val);
    $("btnCopyHumanized").textContent = "Tersalin!";
    setTimeout(() => ($("btnCopyHumanized").textContent = "Salin Hasil"), 1400);
  });

  $("btnApplyToEditor").addEventListener("click", () => {
    if (!lastHumanized) return;
    inputText.value = lastHumanized.humanized_text;
    updateWordStats();
    if (lastHumanized.after_full_analysis) {
      renderAnalysis(lastHumanized.after_full_analysis);
    } else {
      runDetection();
    }
  });

  // Init
  updateWordStats();
  loadStatus();
  loadSamples();
  setInterval(loadStatus, 12000);
})();
