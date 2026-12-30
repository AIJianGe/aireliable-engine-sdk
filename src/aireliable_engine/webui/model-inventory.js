/* AIReliable SDK 共享组件：模型清单（与平台「引擎详情 → 模型管理」同口径）
 *
 * 用法（引擎 WebUI 的 index.html）：
 *   <div id="sdk-model-inventory"></div>
 *   <script src="/sdk/model-inventory.js"></script>
 *
 * 数据源：GET /models（SDK build_engine_app 内置，读取引擎 manifest.yaml
 * 的 models 块 + config.models_root，字段名与平台 ModelFileChecker 一致）。
 * 未下载的模型也会列出：档位、期望大小、缺失文件数。
 */
(function () {
  "use strict";

  var CONTAINER_ID = "sdk-model-inventory";
  var STYLE_ID = "sdk-model-inventory-style";
  var ROLE_LABELS = {
    main: "主模型",
    mmproj: "多模态投影",
    vae: "VAE",
    clip: "CLIP",
    t5: "T5 编码器",
    clip_vision: "视觉编码器",
    text_encoder: "文本编码器",
    tokenizer: "Tokenizer",
    lora: "LoRA",
    controlnet: "ControlNet",
    ipadapter: "IP-Adapter",
    embedding: "Embedding",
    upscale: "超分",
    config: "配置",
    pe: "Prompt Enhancer",
    scheduler: "Scheduler",
  };

  function esc(value) {
    return String(value == null ? "" : value)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function fmtSize(bytes) {
    var n = Number(bytes) || 0;
    if (n <= 0) return "—";
    if (n >= 1024 * 1024 * 1024) return (n / (1024 * 1024 * 1024)).toFixed(2) + " GB";
    if (n >= 1024 * 1024) return (n / (1024 * 1024)).toFixed(1) + " MB";
    if (n >= 1024) return (n / 1024).toFixed(1) + " KB";
    return n + " B";
  }

  function roleLabel(role) {
    return ROLE_LABELS[role] || role || "—";
  }

  function injectStyle() {
    if (document.getElementById(STYLE_ID)) return;
    var style = document.createElement("style");
    style.id = STYLE_ID;
    style.textContent = [
      "#" + CONTAINER_ID + "{font-size:12px;line-height:1.5;}",
      "#" + CONTAINER_ID + " .smi-head{display:flex;align-items:center;gap:8px;flex-wrap:wrap;}",
      "#" + CONTAINER_ID + " .smi-title{font-weight:600;font-size:13px;}",
      "#" + CONTAINER_ID + " .smi-chip{display:inline-block;padding:1px 7px;border-radius:10px;",
      "border:1px solid rgba(128,128,128,.35);background:rgba(128,128,128,.10);margin-right:4px;}",
      "#" + CONTAINER_ID + " .smi-chip.ok{border-color:rgba(34,197,94,.55);color:#22c55e;}",
      "#" + CONTAINER_ID + " .smi-chip.bad{border-color:rgba(245,158,11,.55);color:#f59e0b;}",
      "#" + CONTAINER_ID + " .smi-btn{margin-left:auto;padding:2px 10px;border-radius:6px;cursor:pointer;",
      "border:1px solid rgba(128,128,128,.45);background:rgba(128,128,128,.12);color:inherit;font-size:12px;}",
      "#" + CONTAINER_ID + " .smi-muted{opacity:.65;}",
      "#" + CONTAINER_ID + " .smi-variants{display:flex;flex-direction:column;gap:3px;margin:6px 0;}",
      "#" + CONTAINER_ID + " .smi-v{display:flex;align-items:center;gap:8px;flex-wrap:wrap;",
      "padding:3px 8px;border-left:3px solid rgba(128,128,128,.35);background:rgba(128,128,128,.06);}",
      "#" + CONTAINER_ID + " .smi-v.ok{border-left-color:#22c55e;}",
      "#" + CONTAINER_ID + " .smi-v.bad{border-left-color:#f59e0b;}",
      "#" + CONTAINER_ID + " .smi-v-name{font-weight:600;}",
      "#" + CONTAINER_ID + " .smi-tag{padding:0 5px;border-radius:4px;border:1px solid rgba(128,128,128,.35);",
      "font-size:11px;opacity:.85;}",
      "#" + CONTAINER_ID + " .smi-default{color:#3b82f6;border-color:rgba(59,130,246,.6);}",
      "#" + CONTAINER_ID + " details{margin-top:6px;}",
      "#" + CONTAINER_ID + " summary{cursor:pointer;font-weight:600;padding:2px 0;}",
      "#" + CONTAINER_ID + " .smi-scroll{max-height:320px;overflow:auto;border:1px solid rgba(128,128,128,.22);",
      "border-radius:6px;margin-top:4px;}",
      "#" + CONTAINER_ID + " table{border-collapse:collapse;width:100%;font-size:11.5px;}",
      "#" + CONTAINER_ID + " th,#" + CONTAINER_ID + " td{text-align:left;padding:3px 8px;",
      "border-bottom:1px solid rgba(128,128,128,.15);vertical-align:top;}",
      "#" + CONTAINER_ID + " th{position:sticky;top:0;background:rgba(20,20,20,.06);backdrop-filter:blur(4px);",
      "font-weight:600;}",
      "#" + CONTAINER_ID + " .smi-group td{background:rgba(128,128,128,.10);font-weight:600;}",
      "#" + CONTAINER_ID + " .smi-st-ready{color:#22c55e;}",
      "#" + CONTAINER_ID + " .smi-st-bad{color:#f59e0b;}",
      "#" + CONTAINER_ID + " .smi-st-missing{opacity:.65;}",
      "#" + CONTAINER_ID + " .smi-msg{padding:6px 0;opacity:.75;}",
      "#" + CONTAINER_ID + " .smi-overflow{max-width:320px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;}",
    ].join("");
    document.head.appendChild(style);
  }

  function statusOf(file) {
    if (file.ready) return { cls: "smi-st-ready", text: "已就绪 ✓" };
    if (file.optional && !file.exists) return { cls: "smi-st-missing", text: "可选（未下载）" };
    if (file.exists && !file.size_matched) {
      return {
        cls: "smi-st-bad",
        text: "大小不符（实际 " + fmtSize(file.actual_size) + "）",
      };
    }
    if (file.placement_status === "wrong_location" || file.placement_status === "in_subdir") {
      return { cls: "smi-st-bad", text: "位置错误：" + (file.actual_target_dir || "?") };
    }
    if (file.placement_status === "incomplete_repo") {
      return { cls: "smi-st-bad", text: "整仓不完整（缺 " + (file.missing_key_files || []).length + " 个权重）" };
    }
    return {
      cls: "smi-st-missing",
      text: "未下载（预期 " + fmtSize(file.expected_size) + "）",
    };
  }

  function renderVariants(data) {
    var variants = data.variants || [];
    if (!variants.length) return "";
    var rows = variants.map(function (v) {
      var alias = v.alias_text || v.name;
      var missing = v.missing_file_ids || [];
      var title = missing.length
        ? "缺失文件：" + missing.join(", ")
        : "关联文件均已就绪";
      return (
        '<div class="smi-v ' + (v.available ? "ok" : "bad") + '" title="' + esc(title) + '">' +
        '<span class="smi-v-name">' + esc(alias) + "</span>" +
        (v.alias_text && v.alias_text !== v.name
          ? '<span class="smi-tag smi-muted">' + esc(v.name) + "</span>" : "") +
        (v.default ? '<span class="smi-tag smi-default">默认</span>' : "") +
        (v.precision ? '<span class="smi-tag">' + esc(v.precision) + "</span>" : "") +
        (v.vram_required ? '<span class="smi-tag">显存 ' + esc(v.vram_required) + "</span>" : "") +
        (v.loader ? '<span class="smi-tag">' + esc(v.loader) + "</span>" : "") +
        '<span class="smi-muted">' +
        (v.available ? "可用" : "缺 " + missing.length + " 个文件") +
        "</span></div>"
      );
    });
    return '<div class="smi-variants">' + rows.join("") + "</div>";
  }

  function renderFiles(data, open) {
    var files = data.files || [];
    if (!files.length) return "";
    var groups = [];
    var byDir = {};
    files.forEach(function (f) {
      var dir = f.target_dir || "（根目录）";
      if (!byDir[dir]) {
        byDir[dir] = { dir: dir, files: [], expected: 0 };
        groups.push(byDir[dir]);
      }
      byDir[dir].files.push(f);
      byDir[dir].expected += Number(f.expected_size) || 0;
    });

    var head =
      "<tr><th>文件</th><th>角色</th><th>预期大小</th><th>状态</th></tr>";
    var body = groups.map(function (g) {
      var rows = g.files.map(function (f) {
        var st = statusOf(f);
        var badges = [];
        if (f.exclusive_group) badges.push("互斥组 " + f.exclusive_group);
        if (f.optional) badges.push("可选");
        if (f.auto_download) badges.push("自动");
        var note = f.description
          ? '<div class="smi-muted smi-overflow" title="' + esc(f.description) + '">' +
            esc(f.description) + "</div>"
          : "";
        return (
          "<tr>" +
          '<td><div class="smi-overflow" title="' + esc(f.filename) + '">' + esc(f.filename) + "</div>" +
          (badges.length ? '<div class="smi-muted">' + esc(badges.join(" · ")) + "</div>" : "") +
          note + "</td>" +
          "<td>" + esc(roleLabel(f.role)) + "</td>" +
          "<td>" + fmtSize(f.expected_size) + "</td>" +
          '<td class="' + st.cls + '">' + esc(st.text) +
          (f.ready && f.actual_size ? '<div class="smi-muted">' + fmtSize(f.actual_size) + "</div>" : "") +
          "</td></tr>"
        );
      });
      return (
        '<tr class="smi-group"><td colspan="4">' + esc(g.dir) +
        ' <span class="smi-muted">（' + g.files.length + " 个文件 · 预期 " +
        fmtSize(g.expected) + "）</span></td></tr>" + rows.join("")
      );
    });

    return (
      "<details" + (open ? " open" : "") + "><summary>模型文件清单（" + files.length + "）</summary>" +
      '<div class="smi-scroll"><table>' + head + body.join("") + "</table></div></details>"
    );
  }

  function render(el, data) {
    var s = data.summary || {};
    var files = data.files || [];
    var variants = data.variants || [];
    var chips = [
      '<span class="smi-chip ' + (s.available_variants > 0 ? "ok" : "bad") + '">档位 ' +
        variants.length + " · 可用 " + (s.available_variants || 0) + "</span>",
      '<span class="smi-chip ' + (s.ready_files > 0 ? "ok" : "bad") + '">文件 ' +
        files.length + " · 就绪 " + (s.ready_files || 0) + "</span>",
      '<span class="smi-chip">预期合计 ' + fmtSize(s.total_expected_bytes) + "</span>",
    ];

    var meta =
      '<div class="smi-muted">模型目录：' + esc(data.models_root || "—") +
      (data.model_layout && data.model_layout.base
        ? " · 布局 " + esc(data.model_layout.base) : "") +
      (data.manifest_path ? " · 清单 " + esc(data.manifest_path) : "") + "</div>";

    var msg = data.message
      ? '<div class="smi-msg">' + esc(data.message) + "</div>"
      : "";

    // data-open="false" 的容器（如窄卡片布局）默认折叠文件表，避免撑高页面
    var open = (el.getAttribute("data-open") || "true") !== "false";

    el.innerHTML =
      '<div class="smi-head">' +
      '<span class="smi-title">模型清单</span>' + chips.join("") +
      '<button class="smi-btn" data-smi-refresh>刷新</button></div>' +
      meta + msg + renderVariants(data) + renderFiles(data, open);

    var btn = el.querySelector("[data-smi-refresh]");
    if (btn) btn.addEventListener("click", function () { load(true); });
  }

  var pending = 0;

  function load(force) {
    var el = document.getElementById(CONTAINER_ID);
    if (!el) return;
    var seq = ++pending;
    if (force || !el.innerHTML) {
      el.innerHTML = '<div class="smi-muted">模型清单加载中…</div>';
    }
    fetch("/models" + (force ? "?refresh=1" : ""), { cache: "no-store" })
      .then(function (r) {
        if (!r.ok) throw new Error("GET /models → " + r.status);
        return r.json();
      })
      .then(function (data) {
        if (seq !== pending) return;
        render(el, data);
      })
      .catch(function (e) {
        if (seq !== pending) return;
        el.innerHTML =
          '<div class="smi-msg">模型清单不可用：' + esc(e.message) +
          '<br><span class="smi-muted">需要 SDK ≥ 0.5.0（内置 GET /models）。</span></div>';
      });
  }

  function init() {
    injectStyle();
    load(false);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }

  window.SDKModelInventory = { refresh: function () { load(true); } };
})();
