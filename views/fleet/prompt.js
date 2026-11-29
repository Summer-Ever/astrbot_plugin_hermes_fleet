/* 注入提示词页：编辑每轮插到对话里的常驻记忆块。

   三条约束（与其他页面一致）：
   1. 不用 innerHTML 插数据：模板与预览里会出现用户写的词条正文。
   2. 不猜状态：读不到模板就显示错误，不拿空串冒充「默认」。
   3. 预览是本地即时渲染，但**保存**走同一个校验函数——预览能过、
      保存却写进一份坏模板，是这里最需要避免的分叉。 */

(function () {
  "use strict";

  const F = window.Fleet;
  if (!F) return;
  const { apiGet, apiPost, el, clear, toast, errMsg } = F;
  const $ = (id) => document.getElementById(id);

  const st = { timer: null, loading: false };

  const NOTICE =
    "这段模板每轮都会拼进上下文，但不落会话历史、不影响提示词缓存。" +
    "{{blocks}} 会被替换成当前用户/群的常驻词条；{{note}} 只在" +
    "「本轮说到自己的情况变了」时出现。保存后下一轮对话立即生效，不用重载插件。";

  function setState(custom) {
    $("prompt-state").textContent = custom ? "当前：自定义" : "当前：内置默认";
  }

  function renderTokens(rows) {
    const box = $("prompt-tokens");
    clear(box);
    (rows || []).forEach((it) => {
      const tr = document.createElement("tr");
      tr.appendChild(el("td", "mono", it.token));
      tr.appendChild(el("td", null, it.hint));
      box.appendChild(tr);
    });
    if (!rows || !rows.length) {
      const tr = document.createElement("tr");
      const td = el("td", "hint", "没有可用的占位符信息。");
      td.colSpan = 2;
      tr.appendChild(td);
      box.appendChild(tr);
    }
  }

  /** 渲染一次预览。`loud` 为 true 时失败会弹 toast（手动点按钮），
   *  否则只把错误写进预览框（输入防抖触发，不打扰）。 */
  async function preview(loud) {
    const btn = $("btn-prompt-preview");
    btn.disabled = true;
    try {
      const d = await apiPost("inject/preview", {
        template: $("prompt-editor").value,
        is_group: $("prompt-group").checked,
      });
      $("prompt-preview").textContent = d.text;
      const n = Number(d.chars) || 0;
      $("prompt-chars").textContent =
        "共 " + n + " 字" + (n > 800 ? "，偏长：每轮都会占掉这些上下文预算" : "");
    } catch (err) {
      $("prompt-preview").textContent = "预览失败：" + errMsg(err);
      $("prompt-chars").textContent = "";
      if (loud) toast("预览失败：" + errMsg(err), true);
    } finally {
      btn.disabled = false;
    }
  }

  async function load() {
    if (st.loading) return;
    st.loading = true;
    try {
      const d = await apiGet("inject/prompt");
      $("prompt-editor").value = d.template || "";
      setState(!!d.custom);
      renderTokens(d.placeholders);
      $("prompt-msg").textContent = "";
    } catch (err) {
      $("prompt-editor").value = "";
      $("prompt-editor").placeholder = "读取模板失败：" + errMsg(err);
      $("prompt-state").textContent = "—";
      toast("读取模板失败：" + errMsg(err), true);
    } finally {
      st.loading = false;
    }
  }

  async function save() {
    const btn = $("btn-prompt-save");
    btn.disabled = true;
    $("prompt-msg").textContent = "";
    try {
      const d = await apiPost("inject/prompt/save", {
        template: $("prompt-editor").value,
      });
      $("prompt-editor").value = d.template || "";
      setState(!!d.custom);
      toast("已保存，下一轮对话即生效");
      await preview(false);
    } catch (err) {
      $("prompt-msg").textContent = "保存失败：" + errMsg(err);
      toast("保存失败：" + errMsg(err), true);
    } finally {
      btn.disabled = false;
    }
  }

  async function reset() {
    if (!window.confirm("恢复内置默认模板？当前的修改会丢失。")) return;
    const btn = $("btn-prompt-reset");
    btn.disabled = true;
    try {
      const d = await apiPost("inject/prompt/save", { reset: true });
      $("prompt-editor").value = d.template || "";
      setState(false);
      toast("已恢复默认模板");
      await preview(false);
    } catch (err) {
      toast("恢复失败：" + errMsg(err), true);
    } finally {
      btn.disabled = false;
    }
  }

  $("prompt-notice").textContent = NOTICE;

  $("btn-prompt-save").addEventListener("click", save);
  $("btn-prompt-reset").addEventListener("click", reset);
  $("btn-prompt-preview").addEventListener("click", () => preview(true));
  $("prompt-group").addEventListener("change", () => preview(false));
  $("prompt-editor").addEventListener("input", () => {
    clearTimeout(st.timer);
    st.timer = setTimeout(() => preview(false), 600);
  });

  F.pages.prompt = {
    enter() {
      return load().then(() => preview(false));
    },
    leave() {
      clearTimeout(st.timer);
    },
  };
})();
