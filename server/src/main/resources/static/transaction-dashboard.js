(() => {
  "use strict";

  const $ = id => document.getElementById(id);
  const historyApi = "/api/dashboard/history";
  const inputApi = "/api/dashboard/input";
  const pageSize = 20;
  const kinds = {card: "카드 결제", bank: "계좌이체"};
  const recordId = /^[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}$/;
  const legacyViews = {
    live: "bank", transfer: "bank", contextual: "bank",
    review: "history", workbench: "history", monitoring: "history",
    overview: "card", evaluation: "card",
  };
  const h1s = {card: $("card-heading"), bank: $("bank-heading"), history: $("history-heading")};
  const sections = [...document.querySelectorAll("[data-view]")];
  const links = [...document.querySelectorAll("[data-route]")];
  const formStates = new Map();
  let route;
  let catalogRequest;
  let recentRequest;
  let historyRequest;

  function element(tag, text, className) {
    const node = document.createElement(tag);
    if (text !== undefined) node.textContent = text;
    if (className) node.className = className;
    return node;
  }

  function action(text, callback) {
    const button = element("button", text, "secondary");
    button.type = "button";
    button.addEventListener("click", callback);
    return button;
  }

  function anchor(text, href) {
    const link = element("a", text, "text-link");
    link.href = href;
    return link;
  }

  function notice(target, message, retry) {
    const text = element("p", message, "notice");
    target.replaceChildren(text);
    if (retry) target.append(action("다시 불러오기", retry));
  }

  class ApiError extends Error {
    constructor(status, body) {
      super(typeof body?.message === "string" ? body.message : "");
      this.status = status;
      this.code = body?.code;
      this.field = body?.field;
    }
  }

  async function request(url, {signal, ...options} = {}) {
    const timeout = AbortSignal.timeout(45000);
    const response = await fetch(url, {
      ...options,
      cache: "no-store",
      signal: signal ? AbortSignal.any([signal, timeout]) : timeout,
    });
    const body = await response.json().catch(() => null);
    if (!response.ok || !body) throw new ApiError(response.status, body);
    return body;
  }

  function isRecord(value, detail = false) {
    return typeof value?.id === "string" && recordId.test(value.id) &&
      Object.hasOwn(kinds, value.type) && typeof value.occurredAt === "string" &&
      /^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}/.test(value.occurredAt) &&
      typeof value.amount === "string" && /^\d+(\.\d+)?$/.test(value.amount) &&
      typeof value.alert === "boolean" && Array.isArray(value.limitations) &&
      value.limitations.every(note => typeof note === "string") &&
      (!detail || Number.isFinite(value.score) && Number.isFinite(value.threshold));
  }

  function validatePage(data) {
    if (!Array.isArray(data.items) || !data.items.every(item => isRecord(item)) ||
      ![data.page, data.size, data.totalCount, data.alertCount].every(Number.isInteger) || data.size < 1) {
      throw new Error("Invalid history page");
    }
  }

  function catalogFor(value, kind) {
    if (typeof value?.ready !== "boolean" || typeof value.amountMax !== "string" ||
      !/^[1-9][0-9]*$/.test(value.amountMax)) return null;
    const options = (list, valid = () => true) => Array.isArray(list) &&
      list.every(item => item && typeof item.id === "string" && item.id &&
        typeof item.label === "string" && item.label && valid(item));
    if (kind === "card") {
      const industryOptions = value.industries;
      if (!options(industryOptions, item => options(item.paymentMethods)) ||
        value.ready && !industryOptions.some(item => item.paymentMethods.length)) return null;
    } else if (!options(value.methods) || !options(value.recipients) ||
      value.ready && (!value.methods.length || !value.recipients.length)) {
      return null;
    }
    return value;
  }

  function nowInKorea() {
    const formatter = new Intl.DateTimeFormat("sv-SE", {
      timeZone: "Asia/Seoul", year: "numeric", month: "2-digit", day: "2-digit",
      hour: "2-digit", minute: "2-digit", hourCycle: "h23",
    });
    return formatter.format(new Date()).replace(" ", "T");
  }

  function formatAmount(amount) {
    const [whole, fraction] = String(amount).split(".");
    const grouped = whole.replace(/\B(?=(\d{3})+(?!\d))/g, ",");
    return grouped + (fraction ? "." + fraction : "") + "원";
  }

  function displayPlace(record) {
    return record.displayName || (record.type === "card" ? "사용처 정보 없음" : "수취처 정보 없음");
  }

  function transactionTime(record) {
    const [date, clock] = String(record.occurredAt).split("T");
    const label = date.replaceAll("-", ".");
    if (!clock) return element("time", label);
    const hours = {hour: 1, three_hour: 3}[record.timePrecision];
    const start = clock.slice(0, 2);
    const end = hours ? String(Number(start) + hours).padStart(2, "0") : "";
    const text = label + " " + (hours ? start + ":00~" + end + ":00" : clock);
    const time = element("time", text);
    time.dateTime = record.occurredAt;
    return time;
  }

  function verdict(record, heading = false) {
    const text = record.alert ? "이상 의심 · 검토 필요" : "경보 없음";
    const className = heading ? "result-title" : "record-verdict";
    return element(heading ? "h3" : "span", text, className + (record.alert ? " alert" : ""));
  }

  function summary(record) {
    const box = element("div", undefined, "result-summary");
    box.append(element("strong", displayPlace(record) + " · " + formatAmount(record.amount)),
      transactionTime(record));
    return box;
  }

  function limitations(record) {
    const box = element("div", undefined, "result-notes");
    if (!record.limitations?.length) return box;
    const list = element("ul");
    for (const note of record.limitations) list.append(element("li", note));
    box.append(list);
    return box;
  }

  function evidence(record) {
    const count = value => value == null ? null : formatAmount(value).replace(/원$/, "건");
    const score = value => value == null ? null : Number(value)
      .toLocaleString("ko-KR", {maximumSignificantDigits: 10, useGrouping: false});
    const entries = [
      ["모델 점수", score(record.score)],
      ["경보 기준", score(record.threshold)],
      ["경보 정책", record.policyVersion],
      ["참조 거래", count(record.historyCount)],
      ["참조 시작일", record.historyWindowStart],
      ["같은 카드의 이전 거래", count(record.cardHistoryCount)],
      ["같은 가맹점의 이전 거래", count(record.merchantHistoryCount)],
      ["같은 출금계좌의 이전 거래", count(record.senderLifetimeCount)],
      ["같은 수취계좌의 이전 거래", count(record.recipientLifetimeCount)],
    ];
    const list = element("dl", undefined, "key-values");
    for (const [label, value] of entries) {
      if (value == null) continue;
      list.append(element("dt", label), element("dd", value));
    }
    return list;
  }

  function setOptions(select, options, placeholder, allowFixed = false) {
    const selected = select.value;
    const fixed = allowFixed && options.length === 1;
    const first = new Option(placeholder, "");
    first.disabled = true;
    select.replaceChildren(first, ...options.map(item => new Option(item.label, item.id)));
    select.value = fixed ? options[0].id : options.some(item => item.id === selected) ? selected : "";
    select.disabled = fixed || !options.length;
    select.classList.toggle("fixed-option", fixed);
  }

  function syncPayment(state) {
    const industry = state.catalog?.industries.find(item => item.id === state.form.elements.industry.value);
    const payment = state.form.elements.paymentMethod;
    const options = industry?.paymentMethods ?? [];
    setOptions(payment, options, industry ? "결제수단을 선택하세요" : "업종을 먼저 선택하세요", true);
    state.form.elements.occurredAt.min = industry?.availableFrom ?? "";
  }

  function syncBankDates(state) {
    const {minDate, maxDate} = state.catalog ?? {};
    const date = state.form.elements.occurredAt;
    date.min = minDate ? minDate + "T00:00" : "";
    date.max = maxDate ? maxDate + "T23:59:59" : "";
    const note = $("bank-date-range");
    note.hidden = !maxDate;
    note.textContent = maxDate ? (minDate ? minDate + "부터 " : "") + maxDate + "까지" : "";
  }

  function syncCatalog(state, catalog) {
    state.catalog = catalog;
    if (state.kind === "card") {
      setOptions(state.form.elements.industry, catalog?.industries ?? [], "업종을 선택하세요");
      syncPayment(state);
    } else {
      const methodLabels = new Map([["internet", "ATM"], ["mobile", "인터넷 뱅킹"]]);
      const methods = (catalog?.methods ?? []).map(option => ({
        ...option,
        label: methodLabels.get(option.id) ?? option.label,
      }));
      setOptions(state.form.elements.method, methods, "이체 방식을 선택하세요");
      setOptions(state.form.elements.recipient, catalog?.recipients ?? [], "수취처를 선택하세요", true);
      syncBankDates(state);
    }
    state.fieldset.disabled = !catalog?.ready;
    renderForm(state);
  }

  function renderForm(state) {
    const {result, submit, phase} = state;
    submit.disabled = !state.catalog?.ready || Boolean(state.active) || phase.kind === "saved";
    submit.textContent = state.active ? "판별 중" : "판별하기";
    result.removeAttribute("aria-busy");

    if (phase.kind === "saved") {
      const {record} = phase;
      const details = element("details", undefined, "details-toggle");
      details.append(element("summary", "모델 점수와 경보 기준"), evidence(record));
      result.replaceChildren(verdict(record, true), summary(record), limitations(record), details);
      const actions = element("div", undefined, "result-actions");
      actions.append(anchor("저장된 기록 보기", historyHash({}, state.kind, record.id)));
      result.append(actions);
      return;
    }

    if (phase.kind === "pending") {
      const text = phase.recheck ? "이전 요청의 저장 여부를 확인하고 있습니다." : "입력한 거래를 판별하고 있습니다.";
      result.replaceChildren(element("p", text, "muted"));
      result.setAttribute("aria-busy", "true");
      return;
    }

    if (phase.kind === "failed" || phase.kind === "unconfirmed") {
      const unconfirmed = phase.kind === "unconfirmed";
      const title = unconfirmed ? "저장 확인 필요" : "판별할 수 없음";
      result.replaceChildren(element("h3", title, "result-title"),
        element("p", phase.message, "result-notes"));
      if (unconfirmed) {
        const actions = element("div", undefined, "result-actions");
        actions.append(action("같은 요청 다시 확인", () => state.form.requestSubmit()));
        result.append(actions);
      }
      return;
    }

    if (!state.catalog?.ready) {
      const reason = state.catalog?.reason ??
        (catalogRequest ? "판별 서비스에 연결하는 중입니다." : "판별 서비스 연결을 확인해 주세요.");
      result.replaceChildren(element("p", reason, "muted"));
      if (!catalogRequest) {
        result.prepend(element("h3", "판별할 수 없음", "result-title"));
        const actions = element("div", undefined, "result-actions");
        actions.append(action("연결 다시 확인", loadCatalog));
        result.append(actions);
      }
      return;
    }

    const text = state.active
      ? "이전 입력을 처리하고 있습니다. 완료되면 바뀐 입력을 판별할 수 있습니다."
      : "판별하기를 누르면 이번 거래의 결과가 표시됩니다.";
    result.replaceChildren(element("p", text, "muted"));
  }

  async function loadCatalog() {
    if (catalogRequest) return;
    catalogRequest = new AbortController();
    for (const state of formStates.values()) renderForm(state);
    let catalog;
    try {
      catalog = await request(inputApi, {signal: catalogRequest.signal});
    } catch {
      catalog = null;
    } finally {
      catalogRequest = null;
    }
    for (const state of formStates.values()) syncCatalog(state, catalogFor(catalog?.[state.kind], state.kind));
  }

  function newRequestKey() {
    if (crypto.randomUUID) return crypto.randomUUID();
    return hex(crypto.getRandomValues(new Uint8Array(16)));
  }

  function hex(bytes) {
    return Array.from(bytes, byte => byte.toString(16).padStart(2, "0")).join("");
  }

  async function requestKeySlot(kind, body) {
    if (!crypto.subtle) return null;
    const digest = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(body));
    return "fraud-lab:pending:" + kind + ":" + hex(new Uint8Array(digest));
  }

  function rememberKey(slot, id) {
    if (!slot) return null;
    try {
      if (id === undefined) return sessionStorage.getItem(slot);
      if (id === null) sessionStorage.removeItem(slot);
      else sessionStorage.setItem(slot, id);
    } catch {
      // The in-memory key still permits retry when tab storage is unavailable.
    }
    return null;
  }

  function correctField(state, name, message) {
    const field = state.form.elements.namedItem(name);
    if (!field) return;
    field.setAttribute("aria-invalid", "true");
    field.setCustomValidity(message);
    if (route.view === state.kind) field.reportValidity();
  }

  function fieldsChanged(state, target) {
    target.setCustomValidity("");
    target.removeAttribute("aria-invalid");
    if (target.name === "industry") {
      const payment = state.form.elements.paymentMethod;
      payment.setCustomValidity("");
      payment.removeAttribute("aria-invalid");
      syncPayment(state);
    }
    state.revision++;
    state.phase = {kind: "idle"};
    renderForm(state);
  }

  function reportFormValidity(form, date, replayOutsideRange) {
    if (!replayOutsideRange) return form.reportValidity();
    const {min, max} = date;
    date.min = "";
    date.max = "";
    try {
      return form.reportValidity();
    } finally {
      date.min = min;
      date.max = max;
    }
  }

  async function submitForm(state) {
    if (state.active || !state.catalog?.ready || state.phase.kind === "saved") return;
    const date = state.form.elements.occurredAt;
    const outsideBankRange = state.kind === "bank" && (date.validity.rangeUnderflow || date.validity.rangeOverflow);
    const fields = new FormData(state.form);
    for (const select of state.form.querySelectorAll(".fixed-option")) fields.set(select.name, select.value);
    const data = Object.fromEntries(fields);
    if (!/^[0-9]+$/.test(data.amount ?? "")) {
      state.form.reportValidity();
      return;
    }
    const amount = BigInt(data.amount);
    if (amount < 1n || amount > BigInt(state.catalog.amountMax)) {
      const message = "1원부터 " + formatAmount(state.catalog.amountMax) + "까지 정수로 입력하세요.";
      state.phase = {kind: "failed", message};
      renderForm(state);
      correctField(state, "amount", message);
      return;
    }
    data.amount = amount.toString();
    const body = JSON.stringify(data, Object.keys(data).sort());
    const revision = state.revision;
    let recheck = false;
    state.active = true;

    let slot;
    let id;
    try {
      slot = await requestKeySlot(state.kind, body);
      const remembered = state.keys.get(body) ?? rememberKey(slot);
      recheck = remembered?.startsWith("!") === true;
      if (state.revision !== revision || !reportFormValidity(state.form, date, outsideBankRange && recheck)) return;
      state.phase = {kind: "pending", recheck};
      renderForm(state);
      id = remembered?.replace(/^!/, "") ?? newRequestKey();
      state.keys.set(body, "!" + id);
      rememberKey(slot, "!" + id);
      const response = await request("/api/dashboard/" + state.kind, {
        method: "POST",
        headers: {"Content-Type": "application/json", "Idempotency-Key": id},
        body,
      });
      const record = {...response, type: state.kind};
      if (!isRecord(record, true)) throw new Error("Invalid decision");
      state.keys.delete(body);
      rememberKey(slot, null);
      if (state.kind === "bank" && state.catalog) {
        const savedDate = record.occurredAt.slice(0, 10);
        if (savedDate > (state.catalog.minDate ?? "")) {
          state.catalog.minDate = savedDate;
          syncBankDates(state);
        }
      }
      if (state.revision === revision) {
        state.phase = {kind: "saved", record};
      }
      if (route.view === "card") refreshRecent();
      if (route.view === "history" && !route.id) loadHistory(route);
    } catch (error) {
      const unconfirmed = ["storage_unconfirmed", "in_progress"].includes(error.code) ||
        (recheck && error.status >= 500) ||
        (!(error instanceof ApiError) || !error.code);
      if (state.revision === revision) {
        const message = error.message && error instanceof ApiError
          ? error.message
          : unconfirmed
            ? "서버 응답을 받지 못했습니다. 같은 요청으로 저장 여부를 다시 확인하세요."
            : "판별 서비스 연결을 확인하고 다시 시도하세요.";
        state.phase = {kind: unconfirmed ? "unconfirmed" : "failed", message};
        if (error.field && !unconfirmed) correctField(state, error.field, message);
      }
      if (error.field && !unconfirmed) {
        state.keys.delete(body);
        rememberKey(slot, null);
      } else if (id) {
        const savedKey = unconfirmed ? "!" + id : id;
        state.keys.set(body, savedKey);
        rememberKey(slot, savedKey);
      }
      if (state.kind === "bank" && ["date_order", "future_date"].includes(error.code)) loadCatalog();
    } finally {
      state.active = null;
      renderForm(state);
    }
  }

  for (const kind of Object.keys(kinds)) {
    const form = $(kind + "-form");
    if (kind === "bank") form.noValidate = true;
    const state = {
      kind, form, fieldset: form.querySelector("fieldset"), submit: form.querySelector("button"),
      result: $(kind + "-result"), catalog: null, keys: new Map(),
      revision: 0, active: null, phase: {kind: "idle"},
    };
    formStates.set(kind, state);
    form.elements.occurredAt.value = nowInKorea();
    form.addEventListener("input", event => fieldsChanged(state, event.target));
    form.addEventListener("submit", event => {
      event.preventDefault();
      submitForm(state);
    });
  }

  function readRoute() {
    const [name, query = ""] = location.hash.slice(1).split("?");
    const [head, type, id] = name.split("/");
    const view = Object.hasOwn(legacyViews, head) ? legacyViews[head] :
      (["bank", "history"].includes(head) ? head : "card");
    const search = new URLSearchParams(query);
    const typeFilter = search.get("type");
    const alertFilter = search.get("alert");
    const page = Number(search.get("page") ?? 0);
    const filters = {
      type: Object.hasOwn(kinds, typeFilter) ? typeFilter : "",
      alert: ["true", "false"].includes(alertFilter) ? alertFilter : "",
      page: Number.isInteger(page) && page >= 0 && page <= 2147483647 ? page : 0,
    };
    const detailId = view === "history" && Object.hasOwn(kinds, type) && recordId.test(id) ? id : null;
    return {view, filters, type: detailId ? type : null, id: detailId};
  }

  function filterParams({type, alert, page}) {
    const search = new URLSearchParams();
    if (type) search.set("type", type);
    if (alert) search.set("alert", alert);
    if (page) search.set("page", String(page));
    return search;
  }

  function historyHash(filters, type, id) {
    const search = filterParams(filters).toString();
    const detail = id ? "/" + type + "/" + encodeURIComponent(id) : "";
    return "#history" + detail + (search ? "?" + search : "");
  }

  function rows(items, filters) {
    const list = element("ul", undefined, "records");
    for (const record of items) {
      const li = element("li");
      const link = element("a", undefined, "record");
      link.href = historyHash(filters, record.type, record.id);
      const meta = element("span", kinds[record.type], "record-meta");
      meta.append(transactionTime(record));
      link.append(meta, element("span", displayPlace(record), "record-place"),
        element("span", formatAmount(record.amount), "record-amount"), verdict(record));
      if (record.limitations.length) {
        link.append(element("span", record.limitations.join(" "), "record-limitation"));
      }
      li.append(link);
      list.append(li);
    }
    return list;
  }

  function renderCounts(data) {
    const counts = $("recent-counts");
    counts.replaceChildren();
    for (const [label, value] of [["저장", data.totalCount], ["경보", data.alertCount]]) {
      const group = element("div");
      group.append(element("dt", label), element("dd", value.toLocaleString("ko-KR") + "건"));
      counts.append(group);
    }
    counts.hidden = false;
  }

  async function refreshRecent() {
    recentRequest?.abort();
    const controller = new AbortController();
    recentRequest = controller;
    const target = $("recent-records");
    try {
      const data = await request(historyApi + "?size=3", {signal: controller.signal});
      if (controller.signal.aborted) return;
      validatePage(data);
      renderCounts(data);
      if (data.items.length) target.replaceChildren(rows(data.items, {}));
      else notice(target, "저장된 거래가 없습니다.");
    } catch {
      if (controller.signal.aborted) return;
      $("recent-counts").hidden = true;
      notice(target, "최근 저장 기록을 불러오지 못했습니다.", refreshRecent);
    }
  }

  function filterValues() {
    return Object.fromEntries(new FormData($("history-filters")));
  }

  function goToPage(page) {
    location.hash = historyHash({...filterValues(), page});
  }

  const prev = $("history-previous");
  const next = $("history-next");
  const filtersForm = $("history-filters");
  filtersForm.addEventListener("submit", event => event.preventDefault());
  filtersForm.addEventListener("change", () => goToPage(0));
  prev.addEventListener("click", () => goToPage(route.filters.page - 1));
  next.addEventListener("click", () => goToPage(route.filters.page + 1));

  async function loadHistory(view) {
    historyRequest?.abort();
    const controller = new AbortController();
    historyRequest = controller;
    const {filters, id, type} = view;
    $("history-list").hidden = Boolean(id);
    $("history-detail").hidden = !id;
    filtersForm.elements.type.value = filters.type;
    filtersForm.elements.alert.value = filters.alert;
    $("history-back").href = historyHash(filters);
    const target = id ? $("detail-result") : $("history-records");
    notice(target, id ? "거래 상세를 불러오는 중입니다." : "판별 이력을 불러오는 중입니다.");
    prev.disabled = true;
    next.disabled = true;
    try {
      if (id) {
        const record = await request(historyApi + "/" + type + "/" + encodeURIComponent(id), {signal: controller.signal});
        if (controller.signal.aborted) return;
        if (!isRecord(record, true) || record.type !== type || record.id !== id) {
          throw new Error("Invalid history detail");
        }
        target.replaceChildren(verdict(record, true), summary(record), limitations(record), evidence(record));
        return;
      }
      const search = filterParams(filters);
      search.set("size", String(pageSize));
      const data = await request(historyApi + "?" + search, {signal: controller.signal});
      if (controller.signal.aborted) return;
      validatePage(data);
      const pageCount = Math.ceil(data.totalCount / data.size);
      if (filters.page >= pageCount && filters.page > 0) {
        location.replace(historyHash({...filters, page: Math.max(0, pageCount - 1)}));
        return;
      }
      const pager = $("history-pager");
      if (!pageCount) {
        pager.hidden = true;
        notice(target, filters.type || filters.alert ? "조건에 맞는 거래가 없습니다." : "저장된 거래가 없습니다.");
        return;
      }
      target.replaceChildren(rows(data.items, filters));
      $("history-page-label").textContent = (data.page + 1) + " / " + pageCount +
        " 페이지 · " + data.totalCount.toLocaleString("ko-KR") + "건";
      prev.disabled = data.page === 0;
      next.disabled = data.page + 1 >= pageCount;
      pager.hidden = false;
    } catch (error) {
      if (controller.signal.aborted) return;
      if (!id) $("history-pager").hidden = true;
      const message = id && error.status === 404 ? "해당 저장 기록을 찾지 못했습니다." : "판별 이력을 불러오지 못했습니다.";
      notice(target, message, () => loadHistory(view));
    }
  }

  function navigate(moveFocus) {
    const previous = route;
    route = readRoute();
    for (const section of sections) section.hidden = section.dataset.view !== route.view;
    for (const link of links) {
      if (link.dataset.route === route.view) link.setAttribute("aria-current", "page");
      else link.removeAttribute("aria-current");
    }
    if (route.view === "history") {
      loadHistory(route);
    } else {
      historyRequest?.abort();
      if (route.view === "card") refreshRecent();
    }
    if (moveFocus && (route.view !== previous?.view || route.id !== previous?.id)) {
      (route.id ? $("detail-heading") : h1s[route.view]).focus();
      window.scrollTo(0, 0);
    }
  }

  document.querySelector(".skip-link").addEventListener("click", event => {
    event.preventDefault();
    (route.id ? $("detail-heading") : h1s[route.view]).focus();
  });
  window.addEventListener("hashchange", () => navigate(true));
  navigate(false);
  loadCatalog();
})();
