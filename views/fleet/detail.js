/* 单账号下钻页。
   这是「精细化」的那一半：hermes_core 的记忆/常驻/工具三个 tab 在这里，
   但组织方式不同——先选作用域，再看该作用域里的记忆。

   为什么按作用域而不是「一张全表」：一个 bot 后面可能有几百个用户，
   全表翻页既慢又容易看串行（把 A 的偏好当成 B 的）。左栏选人，
   右栏看这个人的记忆，与「这个账号记住了谁什么」的心智一致。 */

(function () {
  "use strict";

  const F = window.Fleet;
  if (!F) return;
  const { apiGet, apiPost, el, clear, toast, relTime, fullTime, num, errMsg } = F;
  const $ = (id) => document.getElementById(id);

  const BLOCKS = [
    ["address", "怎么称呼用户", "用户希望被怎么叫。这一条必须在最前，否则会出现叫错人。"],
    ["assistant", "助手设定", "助手在这个场景里的自我设定（名字、身份、语气）。"],
    ["user", "用户信息", "稳定的客观信息：年龄、城市、职业、家庭成员等。"],
    ["preference", "偏好与忌讳", "喜欢什么、讨厌什么、过敏与禁忌。"],
    ["intimacy", "亲密关系与情感表达", "你与对方的关系、亲密度与情感表达方式。只由用户用指令维护，AI 不会改它。"],
    ["style", "回复风格", "希望怎样被回复：长度、语气、格式。"],
    ["style_examples", "口吻示例", "用户自己给的真实对话片段，AI 模仿句式与语气。留空也行；只有用户提供的才会被采纳。"],
    ["rules", "规则与避雷", "明确要求「不要做什么」。"],
  ];

  const KINDS = ["fact", "preference", "profile", "summary", "other"];
  const KIND_LABEL = {
    fact: "事实", preference: "偏好", profile: "画像", summary: "摘要", other: "其他",
  };
  const VIS_LABEL = { private: "私有", group: "本群", public: "公开" };

  const st = {
    pid: "",
    note: "",
    file: "",
    stats: null,
    scopes: [],
    groups: [],       // 该账号见过的群（来自消息与群常驻），可能还没有归档记忆
    scope: null,      // 当前选中的作用域 {scope, owner_id, group_id, count}
    items: [],
    selected: new Set(),
    tab: "memories",
    q: "",
    after: 0,
    busy: false,
    resOwner: "",
    resScope: "private",
    resLimits: null,
    loadedTabs: {},
    importFile: null,
    overrides: {},
  };

  // 单份导入文件的硬上限，与后端 MAX_EXPORT_BYTES 保持一致（100MB）。
  // 前端先挡一道：100MB 的文本走 FileReader + JSON 桥接会很慢，
  // 与其传到后端再被拒，不如选文件时立刻提示。
  const IMPORT_MAX_BYTES = 100 * 1024 * 1024;

  // ---------------------------------------------------------------- 工具

  function statOf(key, fallback) {
    const s = st.stats || {};
    return s[key] === undefined ? fallback : s[key];
  }

  function scopeLabel(s) {
    if (!s) return "—";
    if (s.scope === "global") return "全局";
    if (s.scope === "group") return "群 " + (s.group_id || "?");
    const who = s.owner_id || "(空)";
    return who;
  }

  function scopeKey(s) {
    return [s.scope, s.owner_id || "", s.group_id || ""].join("|");
  }

  // ---------------------------------------------------------------- 头部

  function renderHead() {
    $("d-pid").textContent = st.pid;
    // 有备注就主显备注（人认名字不认适配器 id），ID 留在面包屑和下面那行。
    $("d-title").textContent = st.note || st.pid;
    $("d-file").textContent = st.note ? (st.pid + " · " + (st.file || "")) : (st.file || "");

    const box = $("d-kpis");
    clear(box);
    const s = st.stats || {};
    [
      ["归档记忆", num(s.memories)],
      ["常驻词条", num(s.resident)],
      ["消息总数", num(s.messages)],
      ["未总结", num(s.unsummarized)],
    ].forEach(([k, v]) => {
      const cell = el("div", "kpi");
      cell.appendChild(el("b", "", v));
      cell.appendChild(el("span", "", k));
      box.appendChild(cell);
    });

    const info = $("d-info");
    clear(info);
    [
      ["备注", st.note || "（未设置）"],
      ["账号 ID", st.pid],
      ["库文件", st.file || "—"],
      ["记忆条数", num(s.memories)],
      ["常驻词条", num(s.resident)],
      ["消息总数", num(s.messages)],
      ["未总结消息", num(s.unsummarized)],
    ].forEach(([k, v]) => {
      info.appendChild(el("dt", "", k));
      info.appendChild(el("dd", "mono", v));
    });
  }

  // ---------------------------------------------------------------- 作用域

  /** 展示用作用域：有记忆的作用域 + 「只说过话/只写过群常驻」的群。

      群聊里常见的只有称呼这类常驻、没有归档记忆；不补上这一层，管理员在
      页面上完全看不到这个群，也就没法查看或编辑它的群常驻。
   */
  function displayScopes() {
    const out = st.scopes.slice();
    const seen = new Set();
    out.forEach((s) => {
      if (s.scope === "group" && s.group_id) seen.add(s.group_id);
    });
    (st.groups || []).forEach((g) => {
      if (!g.group_id || seen.has(g.group_id)) return;
      out.push({ scope: "group", owner_id: "", group_id: g.group_id, count: 0 });
    });
    return out;
  }

  function renderScopes() {
    const box = $("scope-list");
    clear(box);
    const rows = displayScopes();
    if (!rows.length) {
      box.appendChild(el("div", "empty small", "这个账号还没有任何记忆。"));
      return;
    }
    rows.forEach((s) => {
      const row = el("button", "scope" + (st.scope && scopeKey(st.scope) === scopeKey(s) ? " active" : ""));
      row.appendChild(el("span", "scope-name mono", scopeLabel(s)));
      row.appendChild(el("span", "scope-kind", s.scope === "user" ? "按人" : (s.scope === "group" ? "按群" : "全局")));
      row.appendChild(el("b", "scope-count", s.count));
      row.addEventListener("click", () => {
        st.scope = s;
        st.q = "";
        $("mem-q").value = "";
        renderScopes();
        loadMemories(true);
      });
      box.appendChild(row);
    });
  }

  async function loadScopes() {
    const d = await apiGet("scopes", { platform_id: st.pid });
    st.scopes = d.scopes || [];
    st.groups = d.groups || [];
    st.stats = d.stats || st.stats;
    if (!st.scope && displayScopes().length) st.scope = displayScopes()[0];
    // 选中的作用域可能因为删除而消失
    if (st.scope) {
      const found = displayScopes().find(
        (s) => scopeKey(s) === scopeKey(st.scope));
      st.scope = found || displayScopes()[0] || null;
    }
    renderScopes();
    renderHead();
  }

  // ---------------------------------------------------------------- 记忆列表

  function memCard(it) {
    const card = el("div", "mem" + (st.selected.has(it.id) ? " selected" : ""));

    const head = el("div", "mem-head");
    const cb = document.createElement("input");
    cb.type = "checkbox";
    cb.className = "checkbox";
    cb.checked = st.selected.has(it.id);
    cb.addEventListener("change", () => {
      if (cb.checked) st.selected.add(it.id); else st.selected.delete(it.id);
      card.classList.toggle("selected", cb.checked);
      syncBulk();
    });
    head.appendChild(cb);
    head.appendChild(el("span", "mem-id mono", "#" + it.id));
    head.appendChild(el("span", "badge", KIND_LABEL[it.kind] || it.kind));
    head.appendChild(el("span", "badge accent", VIS_LABEL[it.visibility] || it.visibility));
    if (it.hits) head.appendChild(el("span", "badge", "命中 " + it.hits));
    head.appendChild(el("span", "grow"));
    head.appendChild(el("span", "dim small", relTime(it.ts)));
    card.appendChild(head);

    const body = el("div", "mem-body", it.content);
    body.title = fullTime(it.ts);
    card.appendChild(body);

    const foot = el("div", "mem-foot");
    foot.appendChild(el("span", "dim small",
      it.chars + " 字" + (it.updated_ts ? " · 改于 " + relTime(it.updated_ts) : "")));
    foot.appendChild(el("span", "grow"));
    const edit = el("button", "btn tiny ghost", "编辑");
    edit.addEventListener("click", () => startEdit(card, it));
    foot.appendChild(edit);
    const del = el("button", "btn tiny danger", "删除");
    del.addEventListener("click", () => removeOne(it));
    foot.appendChild(del);
    card.appendChild(foot);

    return card;
  }

  function startEdit(card, it) {
    clear(card);
    const ta = document.createElement("textarea");
    ta.className = "input mem-edit";
    ta.value = it.content;
    card.appendChild(ta);

    const foot = el("div", "mem-foot");
    const kind = document.createElement("select");
    kind.className = "input tiny-input";
    KINDS.forEach((k) => {
      const o = document.createElement("option");
      o.value = k;
      o.textContent = KIND_LABEL[k];
      if (k === it.kind) o.selected = true;
      kind.appendChild(o);
    });
    foot.appendChild(kind);
    foot.appendChild(el("span", "grow"));

    const save = el("button", "btn tiny primary", "保存");
    save.addEventListener("click", async () => {
      save.disabled = true;
      try {
        const d = await apiPost("memories/update", {
          platform_id: st.pid, id: it.id, content: ta.value, kind: kind.value,
        });
        const idx = st.items.findIndex((x) => x.id === it.id);
        if (idx >= 0 && d.item) st.items[idx] = d.item;
        renderMemories();
        toast("已保存 #" + it.id);
      } catch (err) {
        toast("保存失败：" + errMsg(err), true);
        save.disabled = false;
      }
    });
    const cancel = el("button", "btn tiny ghost", "取消");
    cancel.addEventListener("click", renderMemories);
    foot.appendChild(save);
    foot.appendChild(cancel);
    card.appendChild(foot);
    ta.focus();
  }

  async function removeOne(it) {
    if (!confirm("删除 #" + it.id + "？\n\n软删除：不会物理消失，可回溯。")) return;
    try {
      await apiPost("memories/delete", { platform_id: st.pid, ids: [it.id] });
      st.items = st.items.filter((x) => x.id !== it.id);
      st.selected.delete(it.id);
      renderMemories();
      await loadScopes();
      toast("已删除 #" + it.id);
    } catch (err) {
      toast("删除失败：" + errMsg(err), true);
    }
  }

  function renderMemories() {
    const box = $("mem-list");
    clear(box);
    if (!st.scope) {
      box.appendChild(el("div", "empty", "先在左侧选择一个作用域。"));
      $("mem-info").textContent = "—";
      syncBulk();
      return;
    }
    if (!st.items.length) {
      box.appendChild(el("div", "empty", st.q ? "没有匹配的记忆。" : "这个作用域还没有记忆。"));
    }
    st.items.forEach((it) => box.appendChild(memCard(it)));

    $("mem-info").textContent = st.q
      ? "检索到 " + st.items.length + " 条（按相关度）"
      : "已加载 " + st.items.length + " 条 / 该作用域共 " + (st.scope ? st.scope.count : 0) + " 条";
    $("mem-more").classList.toggle("hidden", !!st.q || st.items.length >= (st.scope ? st.scope.count : 0));
    syncBulk();
  }

  function syncBulk() {
    const n = st.selected.size;
    $("mem-del").disabled = n === 0;
    $("mem-merge").disabled = n < 2;
    $("mem-del").textContent = n ? "删除选中（" + n + "）" : "删除选中";
    $("mem-merge").textContent = n >= 2 ? "合并选中（" + n + "）" : "合并选中";
  }

  async function loadMemories(reset) {
    if (!st.scope) { renderMemories(); return; }
    if (st.busy) return;
    st.busy = true;
    try {
      const params = {
        platform_id: st.pid,
        scope: st.scope.scope,
        owner_id: st.scope.owner_id || "",
        group_id: st.scope.group_id || "",
        limit: 50,
      };
      if (st.q) params.q = st.q;
      else params.after_id = reset ? 0 : st.after;

      const d = await apiGet("memories", params);
      const items = d.items || [];
      st.items = reset ? items : st.items.concat(items);
      st.after = d.next_after_id || 0;
      if (reset) st.selected.clear();
      renderMemories();
    } catch (err) {
      toast("读取记忆失败：" + errMsg(err), true);
    } finally {
      st.busy = false;
    }
  }

  // ---------------------------------------------------------------- 合并

  function openMerge() {
    const chosen = st.items.filter((x) => st.selected.has(x.id));
    if (chosen.length < 2) return;

    const mask = el("div", "mask");
    const box = el("div", "modal");
    box.appendChild(el("h3", "", "合并 " + chosen.length + " 条记忆"));
    box.appendChild(el("p", "hint", "选一条作为保留的内容；其余会被软删（可回溯）。"));

    const list = el("div", "merge-list");
    let target = chosen[0].id;
    chosen.forEach((it) => {
      const row = el("label", "merge-row");
      const radio = document.createElement("input");
      radio.type = "radio";
      radio.name = "merge-target";
      radio.value = String(it.id);
      radio.checked = it.id === target;
      radio.addEventListener("change", () => { target = it.id; });
      row.appendChild(radio);
      row.appendChild(el("span", "mono", "#" + it.id));
      row.appendChild(el("span", "merge-text", it.content));
      list.appendChild(row);
    });
    box.appendChild(list);

    const foot = el("div", "modal-foot");
    const cancel = el("button", "btn ghost", "取消");
    const ok = el("button", "btn primary", "确认合并");
    ok.addEventListener("click", async () => {
      ok.disabled = true;
      try {
        const sources = chosen.map((x) => x.id).filter((id) => id !== target);
        await apiPost("memories/merge", {
          platform_id: st.pid, source_ids: sources, into_id: target,
        });
        close();
        st.selected.clear();
        await loadMemories(true);
        await loadScopes();
        toast("已合并 " + sources.length + " 条到 #" + target);
      } catch (err) {
        toast("合并失败：" + errMsg(err), true);
        ok.disabled = false;
      }
    });
    cancel.addEventListener("click", close);
    foot.appendChild(cancel);
    foot.appendChild(ok);
    box.appendChild(foot);

    function close() {
      document.body.removeChild(mask);
    }
    mask.appendChild(box);
    mask.addEventListener("click", (e) => { if (e.target === mask) close(); });
    document.body.appendChild(mask);
  }

  async function removeSelected() {
    const ids = Array.from(st.selected);
    if (!ids.length) return;
    if (!confirm("删除选中的 " + ids.length + " 条？\n\n软删除：不会物理消失，可回溯。")) return;
    try {
      const d = await apiPost("memories/delete", { platform_id: st.pid, ids });
      st.selected.clear();
      await loadMemories(true);
      await loadScopes();
      toast("已删除 " + (d.deleted || 0) + " 条");
    } catch (err) {
      toast("删除失败：" + errMsg(err), true);
    }
  }

  // ---------------------------------------------------------------- 常驻

  function ownersFromScopes() {
    const seen = new Set();
    const out = [];
    st.scopes.forEach((s) => {
      if (s.owner_id && !seen.has(s.owner_id)) {
        seen.add(s.owner_id);
        out.push(s.owner_id);
      }
    });
    return out;
  }

  function groupsFromScopes() {
    const seen = new Set();
    const out = [];
    st.scopes.forEach((s) => {
      if (s.group_id && !seen.has(s.group_id)) {
        seen.add(s.group_id);
        out.push(s.group_id);
      }
    });
    (st.groups || []).forEach((g) => {
      if (g.group_id && !seen.has(g.group_id)) {
        seen.add(g.group_id);
        out.push(g.group_id);
      }
    });
    return out;
  }

  function renderResidentSelectors() {
    const ownerSel = $("res-owner");
    const scopeSel = $("res-scope");
    const owners = ownersFromScopes();
    const keepOwner = st.resOwner;

    clear(ownerSel);
    owners.forEach((o) => {
      const opt = document.createElement("option");
      opt.value = o;
      opt.textContent = o;
      ownerSel.appendChild(opt);
    });
    if (!owners.length) {
      const opt = document.createElement("option");
      opt.value = "";
      opt.textContent = "（该账号还没有记忆或常驻词条）";
      ownerSel.appendChild(opt);
    }
    st.resOwner = owners.includes(keepOwner) ? keepOwner : (owners[0] || "");
    ownerSel.value = st.resOwner;

    clear(scopeSel);
    const priv = document.createElement("option");
    priv.value = "private";
    priv.textContent = "私聊";
    scopeSel.appendChild(priv);
    groupsFromScopes().forEach((g) => {
      const opt = document.createElement("option");
      opt.value = "group:" + g;
      opt.textContent = "群 " + g;
      scopeSel.appendChild(opt);
    });
    if (st.resScope !== "private" && !groupsFromScopes().includes(st.resScope.slice(6))) {
      st.resScope = "private";
    }
    scopeSel.value = st.resScope;
  }

  function renderLimits() {
    const lim = st.resLimits || {};
    if (lim.block_max_chars) $("lim-block").value = lim.block_max_chars;
    if (lim.intimacy_max_chars) $("lim-intimacy").value = lim.intimacy_max_chars;
  }

  async function saveLimits() {
    const blockMax = Number($("lim-block").value);
    const intimacyMax = Number($("lim-intimacy").value);
    if (!Number.isInteger(blockMax) || !Number.isInteger(intimacyMax)) {
      toast("字数上限必须是整数", true);
      return;
    }
    const btn = $("btn-lim-save");
    btn.disabled = true;
    try {
      st.resLimits = await apiPost("resident/limits", {
        block_max_chars: blockMax,
        intimacy_max_chars: intimacyMax,
      });
      renderLimits();
      renderResident(
        Object.fromEntries(Array.from(
          document.querySelectorAll("#res-grid .res-text"))
          .map((ta) => [ta.dataset.block, ta.value])));
      toast("字数上限已保存，立即生效");
    } catch (err) {
      toast("保存上限失败：" + errMsg(err), true);
    } finally {
      btn.disabled = false;
    }
  }

  function renderResident(values) {
    const grid = $("res-grid");
    clear(grid);
    BLOCKS.forEach(([key, label, hint]) => {
      const box = el("div", "res-block");
      const head = el("div", "res-head");
      head.appendChild(el("b", "", label));
      const lim = st.resLimits || {};
      const cap = key === "intimacy" ? lim.intimacy_max_chars : lim.block_max_chars;
      if (cap) head.appendChild(el("span", "badge muted", "上限 " + cap + " 字"));
      head.appendChild(el("span", "hint", hint));
      box.appendChild(head);

      const ta = document.createElement("textarea");
      ta.className = "input res-text";
      ta.dataset.block = key;
      ta.value = (values && values[key]) || "";
      ta.placeholder = "（未设置）";
      box.appendChild(ta);
      grid.appendChild(box);
    });
  }

  async function loadResident() {
    renderResidentSelectors();
    if (!st.resOwner) {
      renderResident({});
      $("res-hint").textContent = "这个账号还没有记忆或常驻词条，先和它聊几句再来。";
      return;
    }
    try {
      const d = await apiGet("resident", {
        platform_id: st.pid, owner_id: st.resOwner, scope: st.resScope,
      });
      renderResident(d.resident || d.values || {});
      $("res-hint").textContent = st.resOwner + " · " +
        (st.resScope === "private" ? "私聊" : "群 " + st.resScope.slice(6));
    } catch (err) {
      // 读不到就显示空表单，而不是沿用上一次的内容——
      // 管理员接着编辑再保存，会把 A 的常驻写到 B 名下。
      toast("读取常驻失败：" + errMsg(err), true);
      renderResident({});
    }
  }

  async function saveResident() {
    if (!st.resOwner) { toast("没有可保存的用户", true); return; }
    const areas = Array.from(document.querySelectorAll("#res-grid .res-text"));
    const btn = $("btn-res-save");
    btn.disabled = true;
    btn.textContent = "保存中…";
    let ok = 0;
    let bad = 0;
    for (const ta of areas) {
      try {
        await apiPost("resident/save", {
          platform_id: st.pid,
          owner_id: st.resOwner,
          scope: st.resScope,
          block: ta.dataset.block,
          text: ta.value,
        });
        ok += 1;
      } catch (err) {
        bad += 1;
        toast("保存「" + ta.dataset.block + "」失败：" + errMsg(err), true);
      }
    }
    btn.disabled = false;
    btn.textContent = "保存全部改动";
    if (ok) toast("已保存 " + ok + " 个词条" + (bad ? "，" + bad + " 个失败" : ""));
    await loadScopes();
  }

  // ---------------------------------------------------------------- 消息

  async function loadMessages() {
    const box = $("msg-list");
    clear(box);
    box.appendChild(el("div", "empty", "读取中…"));
    try {
      const d = await apiGet("messages", { platform_id: st.pid, limit: 50 });
      clear(box);
      $("msg-hint").textContent = "未总结消息 " + (d.total || 0) + " 条，涉及 " +
        ((d.sessions || []).length) + " 个会话。";
      if (!d.sessions || !d.sessions.length) {
        box.appendChild(el("div", "empty", "没有待总结的消息。"));
        return;
      }
      d.sessions.forEach((s) => {
        const sec = el("div", "msg-session");
        const head = el("div", "msg-session-head");
        head.appendChild(el("b", "mono", s.session_id));
        head.appendChild(el("span", "badge warn", s.count + " 条"));
        head.appendChild(el("span", "dim small", "最后 " + relTime(s.last_ts)));
        sec.appendChild(head);
        if (s.count > s.items.length) {
          sec.appendChild(el("div", "hint", "只列最近 " + s.items.length + " 条"));
        }
        s.items.forEach((m) => {
          const row = el("div", "msg " + (m.role === "assistant" ? "bot" : "user"));
          row.appendChild(el("span", "msg-role", m.role === "assistant" ? "BOT" : "用户"));
          row.appendChild(el("span", "msg-text", m.content));
          sec.appendChild(row);
        });
        box.appendChild(sec);
      });
    } catch (err) {
      clear(box);
      box.appendChild(el("div", "empty", "读取失败：" + errMsg(err)));
    }
  }

  // ---------------------------------------------------------------- 操作

  async function runSummarize() {
    const btn = $("btn-summarize");
    btn.disabled = true;
    btn.textContent = "总结中…";
    const out = $("summarize-result");
    out.textContent = "正在调用模型…";
    try {
      const d = await apiPost("actions/summarize", { platform_id: st.pid });
      out.textContent = d.result || "完成";
      toast("总结完成：" + (d.result || "").slice(0, 40));
      await loadScopes();
      if (st.tab === "messages") loadMessages();
    } catch (err) {
      out.textContent = "失败：" + errMsg(err);
      toast("总结失败：" + errMsg(err), true);
    } finally {
      btn.disabled = false;
      btn.textContent = "开始总结";
    }
  }

  // ---------------------------------------------------------------- 导入记忆

  /** 选文件：只记住 File 对象，不读内容。真正读取在点击导入时做。
   *  这样选错文件不会白读几十 MB，且能立刻把 100MB 超限挡在前面。 */
  function onImportPick(e) {
    const file = e.target.files && e.target.files[0];
    const btn = $("btn-import");
    const out = $("import-result");
    st.importFile = null;
    if (!file) {
      btn.disabled = true;
      btn.textContent = "选择文档后导入";
      return;
    }
    if (file.size > IMPORT_MAX_BYTES) {
      out.textContent = "文件超过 100MB，拒绝导入。";
      e.target.value = "";
      btn.disabled = true;
      return;
    }
    st.importFile = file;
    btn.disabled = false;
    btn.textContent = "导入「" + file.name + "」";
    out.textContent = "已选择 " + file.name + "（" + file.size + " 字节），点按钮确认导入。";
  }

  /** 读成 UTF-8 文本。用 FileReader 而非 file.text()，兼容老一点的浏览器。 */
  function readAsText(file) {
    return new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve(String(reader.result || ""));
      reader.onerror = () => reject(new Error("读取文件失败"));
      reader.readAsText(file, "utf-8");
    });
  }

  async function runImport() {
    if (!st.importFile) { toast("请先选择记忆配置文档", true); return; }
    const btn = $("btn-import");
    const out = $("import-result");
    const file = st.importFile;
    const owner = $("import-owner").value.trim();
    // 二次确认：常驻是整段覆盖，不可撤销，必须让管理员明确知道。
    if (!confirm("把「" + file.name + "」导入到账号 " + st.pid +
                 "？\n\n常驻记忆会按词条整段覆盖，归档记忆会追加。" +
                 (owner ? "\n目标用户：" + owner : "\n目标用户：文档记录的原始用户"))) {
      return;
    }
    btn.disabled = true;
    btn.textContent = "读取中…";
    out.textContent = "正在读取文件…";
    let text;
    try {
      text = await readAsText(file);
    } catch (err) {
      out.textContent = "读取失败：" + errMsg(err);
      toast("读取文件失败：" + errMsg(err), true);
      btn.disabled = false;
      btn.textContent = "导入「" + file.name + "」";
      return;
    }
    if (new Blob([text]).size > IMPORT_MAX_BYTES) {
      out.textContent = "文本超过 100MB，拒绝导入。";
      btn.disabled = false;
      btn.textContent = "导入「" + file.name + "」";
      return;
    }
    btn.textContent = "导入中…";
    out.textContent = "正在写入记忆库…";
    try {
      const d = await apiPost("memory/import", {
        platform_id: st.pid,
        owner_id: owner,
        text: text,
      });
      out.textContent = d.message || "导入完成。";
      toast("记忆已导入");
      // 导入后刷新：作用域条数、记忆列表都可能变了。
      await loadScopes();
      if (st.scope) await loadMemories(true);
    } catch (err) {
      out.textContent = "导入失败：" + errMsg(err);
      toast("导入失败：" + errMsg(err), true);
    } finally {
      btn.disabled = false;
      btn.textContent = "导入「" + file.name + "」";
    }
  }

  // ---------------------------------------------------------------- 开关

  // 只列「策略」类开关：模型链、并发、间隔属于全局资源，按账号拆开会让
  // 「为什么这个号半夜在跑」无法归因，所以页面上也不给这些项。
  const OV_BOOLS = [
    ["capture_messages", "记录对话"],
    ["summarize_enabled", "后台总结"],
    ["consolidate_enabled", "记忆整理"],
    ["group_private_memory", "群内引用私聊记忆"],
    ["group_memory_shared", "群内共享他人记忆"],
  ];
  const OV_STATES = [["inherit", "跟随全局"], ["on", "开启"], ["off", "关闭"]];
  // 枚举型覆盖项：值和标签一一对应，保存时 null 表示回到全局。
  const OV_ENUMS = [
    ["recall_mode", "数据库模式", [
      ["classic", "经典版（只字面）"],
      ["vector", "向量版（只语义）"],
    ]],
  ];

  function renderOverrides() {
    const box = $("ov-form");
    clear(box);
    OV_BOOLS.forEach(([key, label]) => {
      const row = el("div", "ov-row");
      row.appendChild(el("span", "ov-label", label));
      const sel = el("select", "input");
      sel.id = "ov-" + key;
      OV_STATES.forEach(([value, text]) => {
        const opt = el("option", "", text);
        opt.value = value;
        sel.appendChild(opt);
      });
      const cur = st.overrides[key];
      sel.value = cur === undefined ? "inherit" : (cur ? "on" : "off");
      row.appendChild(sel);
      box.appendChild(row);
    });

    const row = el("div", "ov-row");
    row.appendChild(el("span", "ov-label", "检索条数 recall_k（1–20）"));
    const rk = el("input", "input");
    rk.id = "ov-recall_k";
    rk.type = "number";
    rk.min = "1";
    rk.max = "20";
    rk.placeholder = "跟随全局";
    if (st.overrides.recall_k !== undefined) rk.value = String(st.overrides.recall_k);
    row.appendChild(rk);
    box.appendChild(row);

    OV_ENUMS.forEach(([key, label, options]) => {
      const r = el("div", "ov-row");
      r.appendChild(el("span", "ov-label", label));
      const sel = el("select", "input");
      sel.id = "ov-" + key;
      [["inherit", "跟随全局"], ...options].forEach(([value, text]) => {
        const opt = el("option", "", text);
        opt.value = value;
        sel.appendChild(opt);
      });
      const cur = st.overrides[key];
      sel.value = cur === undefined ? "inherit" : String(cur);
      r.appendChild(sel);
      box.appendChild(r);
    });
  }

  async function saveOverrides() {
    const updates = {};
    OV_BOOLS.forEach(([key]) => {
      const value = $("ov-" + key).value;
      updates[key] = value === "inherit" ? null : value === "on";
    });
    const raw = $("ov-recall_k").value.trim();
    if (raw === "") {
      updates.recall_k = null;
    } else {
      const n = Number(raw);
      if (!Number.isInteger(n) || n < 1 || n > 20) {
        toast("检索条数必须是 1–20 的整数", true);
        return;
      }
      updates.recall_k = n;
    }
    OV_ENUMS.forEach(([key]) => {
      const value = $("ov-" + key).value;
      updates[key] = value === "inherit" ? null : value;
    });
    const btn = $("btn-ov-save");
    btn.disabled = true;
    try {
      const d = await apiPost("account-overrides",
        { platform_id: st.pid, overrides: updates });
      st.overrides = d.overrides || {};
      renderOverrides();
      toast("开关已保存，从下一条消息起生效");
    } catch (err) {
      toast("保存开关失败：" + errMsg(err), true);
    } finally {
      btn.disabled = false;
    }
  }

  // ---------------------------------------------------------------- 预览

  function renderLog(out, lines) {
    (lines || []).forEach((line) => {
      out.appendChild(el("p", "dim small", "· " + line));
    });
  }

  function scopeText(p) {
    let label = p.scope;
    if (p.scope === "group") label = "群 " + (p.group_id || "?");
    else if (p.scope === "user") label = "用户 " + (p.owner_id || "(空)");
    return label + "（活跃 " + p.active + " 条）";
  }

  async function previewSummarize() {
    const btn = $("btn-preview-summarize");
    const apply = $("btn-apply-summarize");
    const out = $("preview-summarize-result");
    btn.disabled = true;
    btn.textContent = "预览中…";
    apply.classList.add("hidden");
    clear(out);
    out.appendChild(el("p", "dim small", "正在调用模型，可能需要几十秒…"));
    try {
      const d = await apiPost("actions/summarize/preview", { platform_id: st.pid });
      clear(out);
      out.appendChild(el("p", "small",
        "会话 " + d.sessions + " 个 / 消息 " + d.messages + " 条 → 拟写 " +
        d.items.length + " 条记忆，用时 " + (d.elapsed_ms / 1000).toFixed(1) + "s"));
      if (!d.items.length) {
        out.appendChild(el("p", "dim small",
          "没有可写的记忆：这批对话没有可提炼的内容。"));
      }
      d.items.forEach((it) => {
        const row = el("div", "preview-item");
        row.appendChild(el("span", "badge muted", it.kind));
        row.appendChild(previewText(it.content));
        row.appendChild(el("span", "dim small preview-owner",
          it.owner ? "→ " + it.owner : "→ 群公共"));
        out.appendChild(row);
      });
      renderLog(out, d.log);
      if (d.items.length) {
        apply.classList.remove("hidden");
        toast("预览完成，确认后才会写库");
      } else {
        toast("预览完成：没有可写的记忆");
      }
    } catch (err) {
      clear(out);
      out.textContent = "预览失败：" + errMsg(err);
      toast("预览失败：" + errMsg(err), true);
    } finally {
      btn.disabled = false;
      btn.textContent = "生成预览";
    }
  }

  async function applySummarize() {
    const apply = $("btn-apply-summarize");
    const out = $("preview-summarize-result");
    apply.disabled = true;
    apply.textContent = "写入中…";
    try {
      const d = await apiPost("actions/summarize", { platform_id: st.pid });
      clear(out);
      out.appendChild(el("p", "small", d.result || "总结完成"));
      renderLog(out, d.log);
      apply.classList.add("hidden");
      toast("已写入 " + d.memories + " 条记忆，标记 " + d.messages + " 条消息");
    } catch (err) {
      toast("写入失败：" + errMsg(err), true);
    } finally {
      apply.disabled = false;
      apply.textContent = "确认写入";
    }
  }

  function previewText(text) {
    // 固定一行 + 省略号；完整内容放 title，悬停可看。
    const span = el("span", "preview-text", text);
    span.title = text;
    return span;
  }

  function mergeRow(g) {
    // 外层必须是纵向容器：把行套进横向 flex，内层会被压成一字一行。
    const box = el("div", "preview-box");
    const head = el("div", "preview-item");
    head.appendChild(el("span", "badge accent", "保留 #" + g.keep.id));
    head.appendChild(previewText(g.keep.content));
    box.appendChild(head);
    g.merge.forEach((m) => {
      const row = el("div", "preview-item dim");
      row.appendChild(el("span", "badge muted", "并入 #" + m.id));
      row.appendChild(previewText(m.content));
      box.appendChild(row);
    });
    if (g.content) {
      const row = el("div", "preview-item");
      row.appendChild(el("span", "badge ok", "新表述"));
      row.appendChild(previewText(g.content));
      box.appendChild(row);
    }
    return box;
  }

  function supersedeRow(s) {
    const box = el("div", "preview-box");
    const oldRow = el("div", "preview-item dim");
    oldRow.appendChild(el("span", "badge muted", "旧 #" + s.old.id));
    oldRow.appendChild(previewText(s.old.content));
    box.appendChild(oldRow);
    const newRow = el("div", "preview-item");
    newRow.appendChild(el("span", "badge ok", "改为 #" + s.new.id));
    newRow.appendChild(previewText(s.new.content));
    box.appendChild(newRow);
    return box;
  }

  async function previewConsolidate() {
    const btn = $("btn-preview-consolidate");
    const apply = $("btn-apply-consolidate");
    const out = $("preview-consolidate-result");
    btn.disabled = true;
    btn.textContent = "预览中…";
    apply.classList.add("hidden");
    clear(out);
    out.appendChild(el("p", "dim small", "正在调用模型，可能需要几十秒…"));
    try {
      const d = await apiPost("actions/consolidate/preview", { platform_id: st.pid });
      const sup = d.supersedes || 0;
      clear(out);
      out.appendChild(el("p", "small",
        "检查 " + d.scopes + " 个作用域 → " + d.groups + " 组重复（共 " +
        d.merges + " 条会被并掉），" + sup + " 条旧说法会被标记为已更新，用时 " +
        (d.elapsed_ms / 1000).toFixed(1) + "s"));
      if (!d.groups && !sup) {
        out.appendChild(el("p", "dim small", "没有可合并的重复记忆，也没有需要更新的旧版本。"));
      }
      d.plans.forEach((p) => {
        const old = p.supersede || [];
        if (!p.groups.length && !old.length && !p.error) return;
        const sec = el("div", "preview-group");
        sec.appendChild(el("p", "small", scopeText(p)));
        if (p.error) sec.appendChild(el("p", "dim small", "失败：" + p.error));
        p.groups.forEach((g) => sec.appendChild(mergeRow(g)));
        old.forEach((s) => sec.appendChild(supersedeRow(s)));
        out.appendChild(sec);
      });
      renderLog(out, d.log);
      if (d.groups || sup) {
        apply.classList.remove("hidden");
        toast("预览完成，确认后才会写库");
      } else {
        toast("预览完成：没有需要整理的记忆");
      }
    } catch (err) {
      clear(out);
      out.textContent = "预览失败：" + errMsg(err);
      toast("预览失败：" + errMsg(err), true);
    } finally {
      btn.disabled = false;
      btn.textContent = "生成预览";
    }
  }

  async function applyConsolidate() {
    const apply = $("btn-apply-consolidate");
    const out = $("preview-consolidate-result");
    apply.disabled = true;
    apply.textContent = "整理中…";
    try {
      const d = await apiPost("actions/consolidate", { platform_id: st.pid });
      clear(out);
      out.appendChild(el("p", "small", d.result || "整理完成"));
      renderLog(out, d.log);
      apply.classList.add("hidden");
      toast("已合并 " + d.merged + " 条记忆（" + d.groups + " 组）");
    } catch (err) {
      toast("整理失败：" + errMsg(err), true);
    } finally {
      apply.disabled = false;
      apply.textContent = "确认整理";
    }
  }

  // ---------------------------------------------------------------- 向量索引

  // 这一块刻意不放进「开关」页：开关改的是策略，索引状态是「现在有多少
  // 东西被向量化」，两者一起看才知道「开了向量召回但还没建索引」。
  function renderVector(d) {
    const box = $("vector-status");
    clear(box);
    const on = !!d.enabled;
    const rows = [
      ["状态", on ? "已启用" : (d.not_ready || "未启用（设置里配置向量模型）")],
      ["来源", d.provider || "—"],
      ["模型", d.model || "—"],
      ["维度", d.dim ? String(d.dim) : "—"],
      ["索引 / 活跃", num(d.indexed) + " / " + num(d.active)],
      ["待索引", num(d.pending)],
      ["最后同步", d.last_sync_ts ? fullTime(d.last_sync_ts) : "—"],
    ];
    if (d.layout !== "v2") {
      rows.push(["布局", d.layout === "legacy"
        ? "v1 平铺布局（迁移完成后自动启用）"
        : "库文件缺失"]);
    }
    if (d.numpy === false) {
      rows.push(["性能", "未安装 numpy，只扫最近 " + num(d.scan_cap)
        + " 条向量（全库精确检索建议 pip install numpy）"]);
    }
    if (d.last_error) rows.push(["最近错误", d.last_error]);
    rows.forEach(([k, v]) => {
      box.appendChild(el("dt", "", k));
      box.appendChild(el("dd", "", v));
    });
    const usable = on && d.layout === "v2";
    $("btn-vector-rebuild").disabled = !usable;
    $("btn-vector-clear").disabled = !(d.indexed > 0);
  }

  async function loadVector() {
    const box = $("vector-status");
    if (!st.pid) return;
    clear(box);
    box.appendChild(el("dt", "", "状态"));
    box.appendChild(el("dd", "", "读取中…"));
    try {
      renderVector(await apiGet("vector/status", { platform_id: st.pid }));
    } catch (err) {
      clear(box);
      box.appendChild(el("dt", "", "状态"));
      box.appendChild(el("dd", "", "读取失败：" + errMsg(err)));
    }
  }

  async function rebuildVector() {
    const btn = $("btn-vector-rebuild");
    const out = $("vector-result");
    btn.disabled = true;
    btn.textContent = "重建中…";
    out.textContent = "正在调用 embedding 服务，可能需要一会儿…";
    try {
      const d = await apiPost("vector/rebuild", { platform_id: st.pid });
      out.textContent = d.message || (d.error ? "失败：" + d.error : "完成");
      toast(d.error ? "重建失败：" + d.error : "向量索引已更新", !!d.error);
      await loadVector();
    } catch (err) {
      out.textContent = "重建失败：" + errMsg(err);
      toast("重建失败：" + errMsg(err), true);
    } finally {
      btn.disabled = false;
      btn.textContent = "重建索引";
    }
  }

  async function clearVector() {
    if (!window.confirm("清空这个账号的向量索引？记忆本身不会删除，之后可以重建。")) {
      return;
    }
    const out = $("vector-result");
    try {
      const d = await apiPost("vector/clear", { platform_id: st.pid });
      out.textContent = d.message || "已清空";
      toast("向量索引已清空");
      await loadVector();
    } catch (err) {
      out.textContent = "清空失败：" + errMsg(err);
      toast("清空失败：" + errMsg(err), true);
    }
  }

  // ---------------------------------------------------------------- tab

  function switchTab(name) {
    st.tab = name;
    document.querySelectorAll("#d-tabs .tab").forEach((b) => {
      b.classList.toggle("active", b.dataset.tab === name);
    });
    ["memories", "resident", "messages", "actions", "overrides"].forEach((k) => {
      $("pane-" + k).classList.toggle("hidden", k !== name);
    });
    if (name === "overrides") renderOverrides();
    if (name === "actions") loadVector();
    if (name === "resident" && !st.loadedTabs.resident) {
      st.loadedTabs.resident = true;
      loadResident();
    }
    if (name === "messages") loadMessages();
  }

  // ---------------------------------------------------------------- 进入

  async function enter(r) {
    const pid = r.pid;
    const changed = pid !== st.pid;
    st.pid = pid;
    if (changed) {
      st.stats = null;
      st.scopes = [];
      st.groups = [];
      st.scope = null;
      st.items = [];
      st.selected.clear();
      st.q = "";
      st.after = 0;
      st.loadedTabs = {};
      st.resOwner = "";
      st.resScope = "private";
      st.importFile = null;
      st.overrides = {};
      st.resLimits = null;
      $("mem-q").value = "";
      $("import-file").value = "";
      $("import-owner").value = "";
      $("import-result").textContent = "";
      $("btn-import").disabled = true;
      $("btn-import").textContent = "选择文档后导入";
      // 预览结果跟着账号走：换账号必须先清掉上一家的，否则会误以为
      // 这些待写记忆属于当前账号。
      $("preview-summarize-result").textContent = "";
      $("preview-consolidate-result").textContent = "";
      $("btn-apply-summarize").classList.add("hidden");
      $("btn-apply-consolidate").classList.add("hidden");
      clear($("mem-list"));
      renderHead();
      renderMemories();
    }

    // 详情接口给 stats 与文件名（列表里可能有，但直接进来时要现取）
    try {
      const d = await apiGet("account", { platform_id: pid });
      st.stats = d.stats || null;
      st.note = d.note || "";
      st.overrides = d.overrides || {};
      st.resLimits = d.resident_limits || st.resLimits;
      renderLimits();
      st.file = (d.file || "").replace(/\.db$/, "") || st.file || "";
      renderHead();
    } catch (err) {
      toast("读取账号详情失败：" + errMsg(err), true);
    }

    await loadScopes();
    if (st.scope) await loadMemories(true);
    switchTab(st.tab || "memories");
  }

  // ---------------------------------------------------------------- 绑定

  function bind() {
    $("d-tabs").addEventListener("click", (e) => {
      const btn = e.target.closest(".tab");
      if (btn) switchTab(btn.dataset.tab);
    });

    $("btn-scopes").addEventListener("click", () => { loadScopes(); });
    $("btn-res-load").addEventListener("click", loadResident);
    $("btn-res-save").addEventListener("click", saveResident);
    $("btn-lim-save").addEventListener("click", saveLimits);
    $("btn-msg").addEventListener("click", loadMessages);
    $("btn-summarize").addEventListener("click", runSummarize);
    $("btn-ov-save").addEventListener("click", saveOverrides);
    $("btn-vector-rebuild").addEventListener("click", rebuildVector);
    $("btn-vector-clear").addEventListener("click", clearVector);
    $("btn-preview-summarize").addEventListener("click", previewSummarize);
    $("btn-apply-summarize").addEventListener("click", applySummarize);
    $("btn-preview-consolidate").addEventListener("click", previewConsolidate);
    $("btn-apply-consolidate").addEventListener("click", applyConsolidate);
    $("import-file").addEventListener("change", onImportPick);
    $("btn-import").addEventListener("click", runImport);

    // 备注就在标题上改：改完不用回列表确认，标题当场变。
    $("d-note-edit").addEventListener("click", () => {
      const title = $("d-title");
      F.inlineEdit(title, st.note, {
        maxlength: 40,
        placeholder: "例如：客服号（测试）",
        onSave: async (val) => {
          try {
            st.note = await F.saveNote(st.pid, val);
            toast(st.note ? "备注已保存：" + st.note : "备注已清除");
          } catch (err) {
            toast("保存备注失败：" + errMsg(err), true);
          }
          renderHead();
        },
      });
    });

    $("res-owner").addEventListener("change", (e) => {
      st.resOwner = e.target.value;
      loadResident();
    });
    $("res-scope").addEventListener("change", (e) => {
      st.resScope = e.target.value;
      loadResident();
    });

    $("mem-selall").addEventListener("click", () => {
      st.items.forEach((it) => st.selected.add(it.id));
      renderMemories();
    });
    $("mem-merge").addEventListener("click", openMerge);
    $("mem-del").addEventListener("click", removeSelected);
    $("mem-clear").addEventListener("click", () => {
      st.q = "";
      $("mem-q").value = "";
      loadMemories(true);
    });
    $("mem-more").addEventListener("click", () => loadMemories(false));

    let timer = null;
    $("mem-q").addEventListener("input", (e) => {
      clearTimeout(timer);
      const v = e.target.value.trim();
      timer = setTimeout(() => {
        st.q = v;
        st.after = 0;
        loadMemories(true);
      }, 300);
    });
  }

  bind();
  F.pages.detail = { enter };
})();
