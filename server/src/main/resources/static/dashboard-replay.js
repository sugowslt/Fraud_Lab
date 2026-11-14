(() => {
  const form = document.getElementById('contextualForm');
  if (!form) return;
  const panel = document.createElement('div');
  panel.className = 'dashboard-replay';
  panel.innerHTML = `<div class="replay-heading"><strong>데이터셋 거래 재생</strong><span id="replayScope">실행 환경 확인 중</span></div>
    <div class="replay-actions"><button type="button" id="replayStart" disabled>25건 시간순 판별</button><button type="button" id="replayPause" disabled>일시정지</button><button type="button" id="replayLoad" disabled>마지막 거래 입력</button></div>
    <div class="replay-progress"><progress id="replayProgress" max="25" value="0" aria-label="저장된 재생 거래 수"></progress><span id="replayCounts">0 / 25건</span></div>
    <p id="replayStatus" role="status">0.3초 간격으로 거래를 보내며, 결과는 모델이 요청마다 계산합니다.</p>
    <details><summary>데이터 범위</summary><p>AI Hub의 2023년 1분기 합성 이체 중 과거 기록 24건과 이상 라벨 사례 1건을 선택했습니다. 계좌·금융회사 식별자는 일관된 가명으로 바꿨습니다. 정답 라벨은 판별 API로 보내지 않습니다. 일부 이력 재생이며 전체 원장이나 성능 평가가 아닙니다.</p></details>`;
  form.querySelector('.contextual-fields').before(panel);
  const get = id => document.getElementById(id);
  let dataset;
  let running = false;
  let paused = false;
  let completed = 0;
  let alerts = 0;
  const request = async (url, options) => {
    const response = await fetch(url, options);
    const body = await response.json();
    if (!response.ok) throw new Error(body.error || `HTTP ${response.status}`);
    return body;
  };
  const lock = value => {
    form.querySelectorAll('input, select, button').forEach(element => {
      if (!element.id.startsWith('replay') && value) { element.dataset.replayDisabled = String(element.disabled); element.disabled = true; }
    });
    if (!value) form.querySelectorAll('[data-replay-disabled]').forEach(element => { element.disabled = element.dataset.replayDisabled === 'true'; delete element.dataset.replayDisabled; });
    const selector = get('contextualModel');
    if (value) { selector.dataset.replayDisabled = String(selector.disabled); selector.disabled = true; }
    else { selector.disabled = selector.dataset.replayDisabled === 'true'; delete selector.dataset.replayDisabled; }
    for (const id of ['contextualWindowReview', 'contextualWindowLookup', 'contextualSelectedWindowLookup']) {
      const element = get(id);
      if (value) { element.dataset.replayDisabled = String(element.disabled); element.disabled = true; }
      else { element.disabled = element.dataset.replayDisabled === 'true'; delete element.dataset.replayDisabled; }
    }
  };
  const render = () => {
    get('replayProgress').value = completed;
    get('replayCounts').textContent = `${completed} / ${dataset.items.length}건 · 경보 ${alerts}건`;
    get('replayStart').disabled = running;
    get('replayStart').textContent = completed === dataset.items.length ? '저장 결과 다시 확인' : completed ? '이어서 판별' : '25건 시간순 판별';
    get('replayPause').disabled = !running;
    get('replayLoad').disabled = running || completed !== dataset.items.length;
  };
  get('replayPause').addEventListener('click', () => {
    paused = true;
    get('replayStatus').textContent = '현재 요청이 저장된 뒤 멈춥니다. 이어서 판별하면 같은 요청 키로 재개합니다.';
  });
  get('replayLoad').addEventListener('click', () => {
    document.dispatchEvent(new CustomEvent('dashboard:load-transaction', { detail: dataset.items.at(-1).transaction }));
  });
  get('replayStart').addEventListener('click', async () => {
    if (running || !dataset) return;
    running = true; get('replayStart').disabled = true;
    const ready = await new Promise(resolve => document.dispatchEvent(new CustomEvent('dashboard:prepare-replay', { detail: { resolve } })));
    if (!ready) { running = false; render(); get('replayStatus').textContent = '모델 연결 또는 진행 중인 요청을 확인한 뒤 재시도하세요.'; return; }
    const startIndex = completed === dataset.items.length ? 0 : completed;
    paused = false;
    if (startIndex === 0) { completed = 0; alerts = 0; }
    lock(true); render();
    try {
      for (let index = startIndex; index < dataset.items.length && !paused; index++) {
        get('replayStatus').textContent = `${index + 1}번째 거래: 과거 이력 조회 → 모델 판별 → 서버 저장`;
        const evidence = await request('/api/bank/contextual-v2-events', {
          method: 'POST', headers: { 'Content-Type': 'application/json', 'Idempotency-Key': `replay-${dataset.id}-${index}` },
          body: JSON.stringify(dataset.items[index].transaction),
        });
        completed++; alerts += Number(evidence.decision.alert);
        document.dispatchEvent(new CustomEvent('dashboard:replay-evidence', { detail: evidence }));
        render();
        if (index < dataset.items.length - 1) await new Promise(resolve => setTimeout(resolve, 300));
      }
      get('replayStatus').textContent = paused ? '재생을 멈췄습니다. 저장된 거래는 유지됩니다.' : '25건의 실제 응답을 저장했습니다. 마지막 입력을 수정해 새 판별을 요청하거나 오른쪽 저장 기록을 선택하세요.';
    } catch (error) {
      get('replayStatus').textContent = `재생 중단: ${error.message}. 저장된 거래는 유지되며 재시도 시 중복 저장하지 않습니다.`;
    } finally {
      running = false; lock(false); render();
      document.dispatchEvent(new Event('dashboard:data-changed'));
    }
  });
  Promise.all([request('/api/dashboard/session'), request('/bank-replay.json')]).then(async ([session, data]) => {
    dataset = data;
    get('replayScope').textContent = session.preview ? '별도 시연 원장 · HGB 모델' : '기존 로컬 원장 · 재생 꺼짐';
    if (!session.replayEnabled) {
      get('replayStatus').textContent = '데이터 재생은 python scripts/run_demo.py --preview로 실행한 별도 원장에서 사용할 수 있습니다.';
      return;
    }
    get('replayProgress').max = dataset.items.length;
    await new Promise(resolve => document.dispatchEvent(new CustomEvent('dashboard:prepare-replay', { detail: { resolve } })));
    render();
  }).catch(error => { get('replayStatus').textContent = `재생 준비 실패: ${error.message}`; });
})();
