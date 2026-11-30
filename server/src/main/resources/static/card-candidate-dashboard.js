(() => {
  'use strict';
  const workspace = document.getElementById('cardWorkspace');
  if (!workspace) return;
  const endpoint = '/api/card/fiveclass-candidate/analyses';
  const fields = [
    '가맹점KEY', '가맹점광역시도코드', '가맹점상태코드', '가맹점승인업종코드', '가맹점형태구분코드',
    '개인법인구분코드_가맹점', '개인법인구분코드_회원', '국내해외여부', '남녀구분코드', '로고구분코드',
    '승인거래코드', '승인발생경로코드', '승인시간대', '승인일자', '연령', '인터넷판매여부',
    '일시불할부구분코드', '카드KEY', '카드구분코드', '카드이용한도금액', '통합승인금액', '할부가능개월수'
  ];
  const primary = ['카드KEY', '가맹점KEY', '승인일자', '승인시간대', '통합승인금액'];
  const numeric = new Set(['승인시간대', '통합승인금액', '카드이용한도금액', '할부가능개월수']);
  const state = { phase: 'checking', source: 'live', nextCursor: null, listBusy: false, records: [], lookup: 0, request: null };
  const node = (tag, text, className) => {
    const element = document.createElement(tag);
    if (text !== undefined) element.textContent = text;
    if (className) element.className = className;
    return element;
  };
  const button = (text, action) => {
    const element = node('button', text);
    element.type = 'button';
    element.addEventListener('click', action);
    return element;
  };
  const sources = node('div', undefined, 'candidate-sources review-source');
  sources.setAttribute('role', 'group');
  sources.setAttribute('aria-label', '카드 판별 자료');
  const liveButton = button('입력·저장 판별', () => selectSource('live'));
  const demoButton = button('시연 사례 8건', () => selectSource('demo'));
  const availability = node('span', '실시간 카드 연결 확인 중', 'candidate-availability');
  availability.setAttribute('role', 'status');
  sources.append(liveButton, demoButton, availability);
  const area = node('section', undefined, 'candidate-area');
  area.setAttribute('aria-label', '실시간 카드 판별과 저장 기록');
  const form = node('form', undefined, 'panel candidate-form');
  form.id = 'cardCandidateForm';
  form.append(node('h2', '카드 거래 입력'), node('p', '입력한 거래를 서버 모델에 보내고, 적용된 경보 기준과 결과를 저장합니다.'));
  const mainFields = node('div', undefined, 'candidate-fields');
  const advanced = node('details', undefined, 'candidate-advanced');
  advanced.append(node('summary', '추가 입력 17개 · 빈 항목은 결측값'));
  const extraFields = node('div', undefined, 'candidate-fields');
  const inputs = new Map();
  for (const name of [...primary, ...fields.filter(name => !primary.includes(name))]) {
    const label = node('label', name === '승인일자' ? '승인일자 · YYYYMMDD' : name);
    const input = node('input');
    input.name = name;
    input.autocomplete = 'off';
    input.maxLength = 64;
    input.required = primary.includes(name);
    if (numeric.has(name)) {
      input.type = 'number';
      input.min = '0';
      input.step = name === '승인시간대' ? '1' : 'any';
      if (name === '승인시간대') input.max = '23';
      if (name === '통합승인금액') input.max = '99999999999999999';
    } else if (name === '승인일자') {
      input.pattern = '[0-9]{8}';
      input.inputMode = 'numeric';
      input.placeholder = '20241126';
    }
    label.append(input);
    (primary.includes(name) ? mainFields : extraFields).append(label);
    inputs.set(name, input);
  }
  advanced.append(extraFields);
  const actions = node('div', undefined, 'candidate-actions');
  const submit = node('button', '판별하고 저장', 'primary');
  submit.id = 'cardCandidateSubmit';
  submit.type = 'submit';
  const newRequest = button('같은 입력으로 새 거래', () => {
    state.request = null;
    message.textContent = '다음 제출은 새 거래로 저장합니다.';
  });
  actions.append(submit, newRequest);
  const message = node('p', '연결 확인 중입니다.', 'candidate-message');
  message.id = 'cardCandidateMessage';
  message.setAttribute('role', 'status');
  form.append(mainFields, advanced, actions, message);
  const side = node('div', undefined, 'candidate-side');
  const result = node('article', undefined, 'panel candidate-result');
  result.id = 'cardCandidateResult';
  result.setAttribute('aria-live', 'polite');
  result.append(node('h2', '확정된 서버 결과'), node('p', '판별하거나 저장 기록을 선택하면 결과를 표시합니다.'));
  const history = node('article', undefined, 'panel candidate-history');
  const historyHead = node('div', undefined, 'section-head');
  historyHead.append(node('h2', '저장된 카드 판별'));
  const refresh = button('새로고침', () => loadRecords());
  refresh.id = 'cardCandidateRefresh';
  historyHead.append(refresh);
  const historyMessage = node('p', '기록 확인 중입니다.');
  historyMessage.setAttribute('role', 'status');
  const records = node('div', undefined, 'candidate-records');
  records.id = 'cardCandidateRecords';
  const more = button('기록 더 보기', () => loadRecords(true));
  more.hidden = true;
  history.append(historyHead, historyMessage, records, more);
  side.append(result, history);
  area.append(form, side);
  workspace.prepend(sources, area);
  const demoPanel = workspace.querySelector(':scope > .panel');
  if (demoPanel) {
    demoPanel.classList.add('candidate-demo-list');
    demoPanel.querySelector('h2').textContent = '시연 사례 8건';
    demoPanel.querySelector('p').textContent = '기존 모델의 가상 거래 시연입니다. 위 입력·저장 판별 기록과 별개입니다.';
  }
  function selectSource(source) {
    state.source = source;
    workspace.dataset.cardSource = source;
    area.hidden = source !== 'live';
    for (const [element, selected] of [[liveButton, source === 'live'], [demoButton, source === 'demo']]) {
      element.classList.toggle('active', selected);
      element.setAttribute('aria-pressed', String(selected));
    }
  }
  function renderPhase() {
    submit.disabled = state.phase !== 'ready';
    newRequest.disabled = state.phase === 'submitting';
    form.setAttribute('aria-busy', String(state.phase === 'submitting'));
    for (const input of inputs.values()) input.disabled = state.phase === 'submitting';
  }
  async function request(path, options = {}) {
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), 60000);
    try {
      const response = await fetch(path, { ...options, signal: controller.signal });
      let body;
      try { body = await response.json(); } catch (_) { body = null; }
      if (!response.ok) {
        const error = new Error(`HTTP ${response.status}${typeof body?.error === 'string' ? ` · ${body.error}` : ''}`);
        error.status = response.status;
        throw error;
      }
      if (!body || typeof body !== 'object') throw new Error('서버 응답 형식을 확인할 수 없습니다.');
      return body;
    } catch (error) {
      if (error.name === 'AbortError') throw new Error('응답 시간 초과 · 같은 입력으로 재시도하면 같은 요청 키를 사용합니다.');
      throw error;
    } finally { clearTimeout(timeout); }
  }
  function transactionFromForm() {
    const transaction = {};
    for (const name of fields) {
      const value = inputs.get(name).value;
      if (value.length > 64) throw new Error(`${name}는 64자 이하여야 합니다.`);
      if ((name === '카드KEY' || name === '가맹점KEY') && value.trim() !== value) throw new Error(`${name} 앞뒤 공백을 제거해 주세요.`);
      transaction[name] = value === '' && !primary.includes(name) ? null : value;
    }
    const rawDate = transaction['승인일자'];
    const date = new Date(`${rawDate.slice(0, 4)}-${rawDate.slice(4, 6)}-${rawDate.slice(6, 8)}T00:00:00Z`);
    if (!/^\d{8}$/.test(rawDate) || rawDate.slice(0, 4) === '0000' || !Number.isFinite(date.getTime()) || date.toISOString().slice(0, 10).replaceAll('-', '') !== rawDate) {
      throw new Error('승인일자를 실제 달력 날짜 8자리로 입력해 주세요.');
    }
    if (!Number.isInteger(Number(transaction['승인시간대'])) || Number(transaction['승인시간대']) > 23) throw new Error('승인시간대는 0~23의 정수여야 합니다.');
    for (const name of numeric) {
      const value = transaction[name];
      if (value !== null && (!Number.isFinite(Number(value)) || Number(value) < 0)) throw new Error(`${name}는 0 이상의 수여야 합니다.`);
    }
    if (Number(transaction['통합승인금액']) >= 1e17) throw new Error('승인금액은 1e17 미만이어야 합니다.');
    return transaction;
  }
  const score = value => typeof value === 'number' && Number.isFinite(value) ? `${(value * 100).toFixed(4)}%` : '저장 정보 없음';
  function showResult(analysis, transaction, source, inputLabel = '저장된 입력값 22개') {
    if (!analysis || typeof analysis.id !== 'string' || typeof analysis.alert !== 'boolean' || !analysis.modelResult || typeof analysis.modelResult.riskScore !== 'number' || !Number.isFinite(analysis.modelResult.riskScore)) {
      throw new Error('저장된 판별 응답의 필수 정보를 확인할 수 없습니다.');
    }
    const model = analysis.modelResult;
    const comparison = Array.isArray(model.policyComparisons) ? model.policyComparisons.find(item => item.policyId === analysis.policyId) : null;
    const threshold = typeof analysis.threshold === 'number' ? analysis.threshold : comparison?.threshold;
    result.replaceChildren(node('h2', source), node('strong', analysis.alert ? '경보' : '경보 없음', 'candidate-verdict'));
    result.append(node('p', `모델 점수 ${score(model.riskScore)} · 적용 기준 ${score(threshold)}`, 'candidate-score'));
    const info = node('dl', undefined, 'candidate-evidence');
    const rows = [
      ['거래', `${transaction?.['승인일자'] ?? '정보 없음'} · ${transaction?.['승인시간대'] ?? '—'}시 · ${transaction?.['통합승인금액'] ?? '—'}원`],
      ['판별 ID', analysis.id], ['경보 정책', analysis.policyId ?? '저장 정보 없음'],
      ['정책 버전', analysis.policyVersion ?? '이전 기록 · 정책 버전 저장 전'],
      ['모델 버전', model.modelVersion ?? '저장 정보 없음'],
      ['기준 이력', analysis.referenceDatasetId ?? '저장 정보 없음'], ['사용 이력 수', analysis.historyCount ?? '저장 정보 없음']
    ];
    for (const [key, value] of rows) info.append(node('dt', key), node('dd', String(value)));
    result.append(info);
    const details = node('details');
    details.append(node('summary', inputLabel));
    const inputList = node('dl', undefined, 'candidate-evidence');
    for (const name of fields) inputList.append(node('dt', name), node('dd', transaction?.[name] == null ? '결측값' : String(transaction[name])));
    details.append(inputList);
    result.append(details, node('p', '합성 데이터로 학습한 연구 후보 모델의 출력입니다.', 'candidate-boundary'));
  }
  function renderRecords() {
    records.replaceChildren();
    for (const entry of state.records) {
      const transaction = entry.transaction;
      const row = button(`${transaction?.['승인일자'] ?? '입력 없음'} · ${transaction?.['통합승인금액'] ?? '—'}원 · ${entry.id}`, () => loadRecord(entry.id));
      row.disabled = entry.status !== 'input_available';
      if (row.disabled) row.textContent = `저장 오류 · ${entry.id}`;
      row.dataset.recordId = entry.id;
      records.append(row);
    }
    more.hidden = !state.nextCursor;
  }
  async function loadRecords(append = false) {
    if (state.listBusy) return;
    state.listBusy = true;
    refresh.disabled = more.disabled = true;
    historyMessage.textContent = '저장 기록을 조회하고 있습니다.';
    try {
      const query = new URLSearchParams({ limit: '20' });
      if (append && state.nextCursor) query.set('cursor', state.nextCursor);
      const page = await request(`${endpoint}?${query}`);
      if (!Array.isArray(page.records) || page.records.some(entry => typeof entry?.id !== 'string' || typeof entry.status !== 'string') || (page.nextCursor !== null && typeof page.nextCursor !== 'string')) throw new Error('기록 목록 응답을 확인할 수 없습니다.');
      state.records = append ? [...state.records, ...page.records.filter(entry => !state.records.some(previous => previous.id === entry.id))] : page.records;
      state.nextCursor = page.nextCursor;
      if (state.phase === 'checking' || state.phase === 'unavailable') state.phase = 'ready';
      availability.textContent = '실시간 카드 경로 연결됨';
      renderPhase();
      renderRecords();
      historyMessage.textContent = state.records.length ? `${state.records.length}건 불러옴 · 선택하면 저장된 응답을 조회합니다.` : '저장된 카드 판별이 없습니다.';
      if (message.textContent === '연결 확인 중입니다.' || message.dataset.unavailable === 'true') {
        message.textContent = '입력 후 판별을 요청해 주세요. 정책은 서버의 현재 설정을 적용합니다.';
        delete message.dataset.unavailable;
      }
    } catch (error) {
      historyMessage.textContent = `기록 조회 실패 · ${error.message}`;
      if (state.phase === 'checking' || error.status === 404) {
        state.phase = 'unavailable';
        availability.textContent = error.status === 404 ? '실시간 카드 경로 비활성 · 별도 후보 서버에서 이용' : '실시간 카드 경로 연결 실패';
        message.dataset.unavailable = 'true';
        message.textContent = error.status === 404 ? '이 서버에서는 실시간 카드 후보 경로가 활성화되지 않았습니다. 기존 시연 사례는 계속 열 수 있습니다. 후보 서버를 별도로 실행했다면 해당 서버의 이 대시보드를 이용해 주세요.' : `실시간 카드 연결을 확인할 수 없습니다. 새로고침으로 재시도해 주세요. ${error.message}`;
        if (error.status === 404) selectSource('demo');
      }
      renderPhase();
    } finally { state.listBusy = false; refresh.disabled = more.disabled = false; }
  }
  async function loadRecord(id) {
    const lookup = ++state.lookup;
    historyMessage.textContent = '선택한 저장 응답을 조회하고 있습니다.';
    try {
      const saved = await request(`${endpoint}/${encodeURIComponent(id)}/record`);
      if (lookup !== state.lookup) return;
      if (saved.id !== id || saved.analysis?.id !== id || !saved.transaction) throw new Error('선택한 기록과 서버 응답 ID가 다릅니다.');
      showResult(saved.analysis, saved.transaction, '저장된 서버 결과');
      for (const row of records.children) row.classList.toggle('selected', row.dataset.recordId === id);
      historyMessage.textContent = `저장된 판별 ${id} 조회 완료`;
    } catch (error) {
      if (lookup === state.lookup) historyMessage.textContent = `기록 조회 실패 · ${error.message} · 이전 결과가 있으면 유지합니다.`;
    }
  }
  form.addEventListener('submit', async event => {
    event.preventDefault();
    if (state.phase !== 'ready' || !form.reportValidity()) return;
    let transaction;
    try { transaction = transactionFromForm(); } catch (error) { message.textContent = error.message; return; }
    const body = JSON.stringify({ transaction });
    if (state.request?.body !== body) state.request = { body, key: crypto.randomUUID() };
    state.phase = 'submitting';
    ++state.lookup;
    renderPhase();
    message.textContent = '서버 모델 판별과 저장을 요청하고 있습니다.';
    try {
      const analysis = await request(`${endpoint}/configured`, { method: 'POST', headers: { 'Content-Type': 'application/json', 'Idempotency-Key': state.request.key }, body });
      showResult(analysis, transaction, '저장 완료 · 서버 결과', '전송한 입력값 22개');
      message.textContent = '판별 결과를 저장했습니다. 같은 입력을 다시 제출하면 같은 요청을 조회합니다.';
      await loadRecords();
      await loadRecord(analysis.id);
    } catch (error) {
      message.textContent = `판별·저장 확인 실패 · ${error.message} · 같은 입력으로 재시도하면 같은 요청 키를 사용합니다.`;
    } finally { state.phase = 'ready'; renderPhase(); }
  });
  selectSource('live');
  renderPhase();
  loadRecords();
})();
