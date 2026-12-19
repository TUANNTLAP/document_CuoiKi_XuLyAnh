const $ = id => document.getElementById(id);
const esc = text => String(text).replace(/[&<>"']/g, c => `&#${c.charCodeAt(0)};`);

let selectedFiles = [];
let cleanFile = null;
let state = null;          // kết quả của phiên đang làm
let running = false;

const SAMPLES = {
  coffee: { images: ['single/noise/coffee.jpg'], clean: 'single/clean/coffee.jpg' },
  butterfly: { images: ['single/noise/butterfly.jpg'], clean: 'single/clean/butterfly.jpg' },
  river: { images: [
    'scenes/S02_song_thanh_pho/noise/view1.jpg',
    'scenes/S02_song_thanh_pho/noise/view2.jpg',
    'scenes/S02_song_thanh_pho/noise/view3.jpg',
  ] },
};

/* ---------------- tiện ích ---------------- */
function setMessage(id, text, kind = '') {
  const element = $(id);
  element.textContent = text;
  element.className = `message ${kind}`;
}

async function fetchJson(url, options) {
  let response;
  try {
    response = await fetch(url, options);
  } catch (_) {
    throw new Error('Mất kết nối tới máy chủ. Kiểm tra cửa sổ đang chạy app.py rồi thử lại.');
  }
  let data;
  try {
    data = await response.json();
  } catch (_) {
    throw new Error(`Máy chủ gặp lỗi (HTTP ${response.status}). Xem chi tiết ở cửa sổ đang chạy app.py.`);
  }
  if (!response.ok) throw new Error(data.error?.message || `Lỗi HTTP ${response.status}`);
  return data;
}

function figure(url, label, extra = '') {
  return `<figure class="${extra}"><img src="${url}" alt="${esc(label)}"><figcaption>${esc(label)}</figcaption></figure>`;
}

/* ---------------- trạng thái máy chủ ---------------- */
async function loadStatus() {
  const badge = $('appStatus');
  try {
    const [data, warm] = await Promise.all([fetchJson('/api/status'), fetchJson('/api/progress/status')]);
    badge.textContent = warm.warming ? 'Đang nạp mô hình…' : 'Sẵn sàng';
    badge.className = `status ${warm.warming ? 'loading' : 'ready'}`;
    badge.title = `Chiều sâu: ${data.depth} · Tìm kiếm: ${data.search}`;
    const idx = data.search_index || {};
    $('searchInfo').textContent =
      `Mô hình ${idx.model || data.search} · ${idx.indexed ?? 0}/${idx.images ?? 0} ảnh đã lập chỉ mục ` +
      `(${idx.library_images ?? 0} ảnh từ các lượt xử lý)`;
    if (warm.warming) setTimeout(loadStatus, 3000);
  } catch (_) {
    badge.textContent = 'Không kết nối được máy chủ';
    badge.className = 'status offline';
    setTimeout(loadStatus, 5000);
  }
}

/* ---------------- chọn ảnh ---------------- */
function resetResults() {
  state = null;
  effectPending = null;
  $('results').hidden = true;
  $('rejectedChoice').hidden = true;
  $('emptyState').hidden = false;
}

function showSelection() {
  $('thumbs').querySelectorAll('img').forEach(img => URL.revokeObjectURL(img.src));
  $('thumbs').innerHTML = selectedFiles.map((file, i) =>
    `<img src="${URL.createObjectURL(file)}" alt="Ảnh ${i + 1}" title="${esc(file.name)}">`).join('');
  $('reference').innerHTML = (selectedFiles.length ? selectedFiles : [null])
    .map((_, i) => `<option value="${i + 1}">Ảnh ${i + 1}</option>`).join('');
  $('cleanInfo').textContent = cleanFile ? `Có ảnh sạch để đo PSNR/SSIM: ${cleanFile.name}` : '';
  updateButtons();
}

function chooseImages(files) {
  if (running) return;
  const images = [...files].filter(file => file.type.startsWith('image/'));
  if (images.length > 3) {
    setMessage('pipelineMessage', 'Chỉ chọn tối đa 3 ảnh.', 'error');
    return;
  }
  if (!images.length) {
    setMessage('pipelineMessage', 'File đã chọn không phải ảnh JPG hoặc PNG.', 'error');
    return;
  }
  selectedFiles = images;
  cleanFile = null;               // ảnh sạch cũ không còn đúng với ảnh mới
  resetResults();
  $('clean').value = '';
  setMessage('pipelineMessage', '');
  showSelection();
}

$('images').addEventListener('change', event => {
  if (event.target.files.length) chooseImages(event.target.files);
  event.target.value = '';
});
$('clean').addEventListener('change', event => {
  cleanFile = event.target.files[0] || null;
  showSelection();
});

const dropzone = $('dropzone');
['dragenter', 'dragover'].forEach(type => dropzone.addEventListener(type, event => {
  event.preventDefault();
  dropzone.classList.add('drag');
}));
['dragleave', 'drop'].forEach(type => dropzone.addEventListener(type, event => {
  event.preventDefault();
  dropzone.classList.remove('drag');
}));
dropzone.addEventListener('drop', event => chooseImages(event.dataTransfer.files));
window.addEventListener('dragover', event => event.preventDefault());
window.addEventListener('drop', event => event.preventDefault());

async function sampleFile(path) {
  const response = await fetch(`/api/samples/${path}`);
  if (!response.ok) throw new Error(`Không tìm thấy ảnh mẫu ${path}`);
  const blob = await response.blob();
  return new File([blob], path.split('/').pop(), { type: 'image/jpeg' });
}

document.querySelectorAll('[data-sample]').forEach(button => button.addEventListener('click', async () => {
  if (running) return;
  const sample = SAMPLES[button.dataset.sample];
  try {
    const files = await Promise.all(sample.images.map(sampleFile));
    const clean = sample.clean ? await sampleFile(sample.clean) : null;
    if (running) return;
    selectedFiles = files;
    cleanFile = clean;
    resetResults();
    $('clean').value = '';
    setMessage('pipelineMessage', 'Đã chọn ảnh mẫu. Bây giờ chạy cả 4 bước hoặc từng chức năng.', 'ok');
    showSelection();
  } catch (error) {
    setMessage('pipelineMessage', error.message, 'error');
  }
}));

function showMetrics(restoration) {
  const metric = restoration.metrics || {};
  if (metric.error) {
    $('metrics').innerHTML = `<p class="message warn">Không đo được PSNR/SSIM: ${esc(metric.error)}</p>`;
    return;
  }
  if (!metric.enhanced) {
    $('metrics').innerHTML = '<p class="note">Thêm ảnh sạch (mục Tùy chọn nâng cao) để đo PSNR/SSIM.</p>';
    return;
  }
  const row = (label, value, extra = '') =>
    `<tr class="${extra}"><td>${esc(label)}</td><td>${Number(value.psnr).toFixed(2)} dB</td><td>${Number(value.ssim).toFixed(3)}</td></tr>`;
  $('metrics').innerHTML =
    '<table><tr><th>So với ảnh sạch</th><th>PSNR</th><th>SSIM</th></tr>' +
    row(`Baseline (${restoration.baseline})`, metric.baseline) +
    row(restoration.enhanced, metric.enhanced, 'best') + '</table>';
}

/* ---------------- chạy pipeline: từng bước hoặc cả lượt ---------------- */
const STEP_NAMES = { stitch: 'Ghép ảnh', restore: 'Phục hồi ảnh', depth: 'Chiều sâu', index: 'Lưu thư viện' };
const mode = () => document.querySelector('[name=mode]:checked').value;

function canRun(step) {
  const count = selectedFiles.length;
  if (step === 'stitch') return count >= 2;
  if (step === 'restore') return Boolean(state) || count === 1;
  if (step === 'depth') return Boolean(state) || count === 1;
  return Boolean(state?.done.includes('restore')) && !state.done.includes('index');
}

function updateButtons() {
  $('runPipeline').disabled = running || !selectedFiles.length;
  document.querySelectorAll('[data-run]').forEach(button => {
    const enabled = canRun(button.dataset.run);
    button.disabled = running || !enabled;
    button.setAttribute('aria-disabled', String(button.disabled));
    button.title = enabled ? `Chạy riêng: ${STEP_NAMES[button.dataset.run]}` : (
      button.dataset.run === 'stitch' ? 'Cần chọn 2–3 ảnh để ghép'
      : button.dataset.run === 'restore' ? 'Cần 1 ảnh hoặc một phiên đã ghép'
      : button.dataset.run === 'depth' ? 'Cần 1 ảnh hoặc một phiên đã tạo'
      : 'Cần chạy bước Phục hồi trước'
    );
  });
  $('continueReference').disabled = running;
  document.querySelectorAll('[data-sample], #images, #clean, #reference, #crop, [name=mode]')
    .forEach(element => { element.disabled = running; });
  $('dropzone').classList.toggle('locked', running);
}

document.querySelectorAll('[name=mode]').forEach(radio => radio.addEventListener('change', () => {
  $('runPipeline').hidden = mode() !== 'all';
  $('stepButtons').hidden = mode() !== 'step';
  updateButtons();
}));

async function callStep(step) {
  const form = new FormData();
  const job = (window.crypto?.randomUUID?.() || `${Date.now()}-${Math.random()}`).replace(/[^a-zA-Z0-9-]/g, '').slice(0, 64);
  const fresh = step === 'stitch' || !state;
  if (fresh) selectedFiles.forEach(file => form.append('images', file));
  else form.append('session', state.session);
  form.append('steps', step);
  form.append('async', '1');
  form.append('job', job);
  form.append('reference', $('reference').value);
  form.append('crop', $('crop').checked ? '1' : '0');
  form.append('intensity', $('intensity').value);
  form.append('index_effect', $('indexEffect').checked ? '1' : '0');
  if (step === 'restore' && cleanFile) form.append('clean', cleanFile);
  const accepted = await fetchJson('/api/pipeline', { method: 'POST', body: form });
  if (!accepted.accepted) throw new Error('Máy chủ không nhận được yêu cầu xử lý nền.');

  while (true) {
    await new Promise(resolve => setTimeout(resolve, 1000));
    const result = await fetchJson(`/api/progress/${encodeURIComponent(job)}`);
    if (result.status === 'done') {
      state = result.response;
      return;
    }
    if (result.status === 'failed') {
      throw new Error(result.response?.error?.message || 'Bước xử lý gặp lỗi.');
    }
  }
}

function showStages(steps, current) {
  document.querySelectorAll('#stages li').forEach(item => {
    const name = item.dataset.stage;
    const index = steps.indexOf(name);
    item.className = index < 0 ? 'skip' : index < current ? 'done' : index === current ? 'active' : '';
  });
}

async function runSteps(steps) {
  if (running) return;
  running = true;
  updateButtons();
  setMessage('pipelineMessage', '');
  $('rejectedChoice').hidden = true;
  $('emptyState').hidden = true;
  $('progress').hidden = false;
  if (!state || steps[0] === 'stitch') $('results').hidden = true;
  $('progress').scrollIntoView({ block: 'nearest' });

  const started = Date.now();
  const elapsed = () => {
    const seconds = Math.floor((Date.now() - started) / 1000);
    return `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, '0')}`;
  };
  let current = steps[0];
  const clock = setInterval(() => { $('timer').textContent = elapsed(); }, 500);
  const poll = setInterval(async () => {
    try {
      const { warming } = await fetchJson('/api/progress/status');
      if (running) {
        $('progressTitle').textContent = warming
          ? 'Đang nạp mô hình (1–2 phút, chỉ sau khi mở app)…' : `Đang chạy: ${STEP_NAMES[current]}…`;
      }
    } catch (_) { /* lỗi kết nối được báo ở yêu cầu chính */ }
  }, 1500);
  $('timer').textContent = '0:00';

  try {
    for (let i = 0; i < steps.length; i += 1) {
      current = steps[i];
      $('progressTitle').textContent = `Đang chạy: ${STEP_NAMES[current]}…`;
      showStages(steps, i);
      await callStep(current);
      render(current);
      if (current === 'stitch' && state.stitch_status === 'rejected' && steps.length > 1) {
        $('rejectedChoice').hidden = false;
        setMessage('pipelineMessage', 'Đã dừng sau bước ghép ảnh.', 'warn');
        return;
      }
    }
    setMessage('pipelineMessage', `Xong sau ${elapsed()}.`, 'ok');
  } catch (error) {
    setMessage('pipelineMessage', error.message, 'error');
    if (!state) $('emptyState').hidden = false;
  } finally {
    running = false;
    clearInterval(clock);
    clearInterval(poll);
    $('progress').hidden = true;
    updateButtons();
    loadStatus();
  }
}

$('runPipeline').addEventListener('click', () => {
  state = null;
  const steps = ['restore', 'depth', 'index'];
  runSteps(selectedFiles.length > 1 ? ['stitch', ...steps] : steps);
});
$('continueReference').addEventListener('click', () => runSteps(['restore', 'depth', 'index']));
document.querySelectorAll('[data-run]').forEach(button =>
  button.addEventListener('click', () => runSteps([button.dataset.run])));

/* ---------------- hiển thị kết quả ---------------- */
function renderStitch() {
  const images = state.images;
  const done = state.done.includes('stitch');
  const badge = $('stitchBadge');
  badge.textContent = done ? (state.stitch_status === 'accepted' ? 'Đạt' : 'Không ghép được') : '';
  badge.className = `badge ${done ? state.stitch_status : ''}`;
  if (!done) return;
  $('stitchMessage').textContent = state.stitch_message;
  $('stitchImages').innerHTML =
    figure(images.panorama, 'Ảnh sau ghép (đầu vào của bước 2)', 'wide') +
    figure(images.warp_overlay, 'Chồng ảnh sau khi biến đổi (warp)') +
    figure(images.valid_mask, 'Vùng pixel hợp lệ');
  $('pairList').innerHTML = (state.stitch.pairs || []).map((pair, i) => {
    const urls = state.pair_images[i];
    return `<div class="pair"><h3>Cặp ảnh ${pair.source_index + 1} ↔ ${pair.reference_index + 1}</h3>
      <p class="note">${pair.matches_before_filtering} cặp điểm ban đầu → ${pair.matches_after_ratio_test} sau ratio test →
      ${pair.inliers} inlier (${(pair.inlier_ratio * 100).toFixed(0)}%), chồng lấp ${(pair.overlap_ratio * 100).toFixed(0)}%.
      ${pair.accepted ? '' : esc(pair.reason)}</p>
      <div class="gallery">` +
      figure(urls.matches_before_filtering, 'Cặp điểm trước khi lọc') +
      figure(urls.matches_after_ratio_test, 'Sau ratio test') +
      figure(urls.matches_inliers, 'Inlier được giữ lại') +
      '</div></div>';
  }).join('');
}

function renderRestore() {
  const images = state.images;
  $('beforeImage').src = images.panorama;
  $('afterImage').src = images.restored;
  setSplit(50);
  showMetrics(state.restoration);
  const size = state.restoration.crop_box?.[2];
  $('compareImages').innerHTML =
    figure(images.compare_crops,
      `Cùng một vùng ${size}×${size} px: ảnh đầu vào · baseline · sau phục hồi` +
      (images.diff_restored ? ' · ảnh sạch' : ''), 'wide') +
    (images.diff_baseline ? figure(images.diff_baseline, 'Sai khác so với ảnh sạch – baseline (càng tối càng tốt)') : '') +
    (images.diff_restored ? figure(images.diff_restored, 'Sai khác so với ảnh sạch – sau phục hồi (càng tối càng tốt)') : '');
  $('compareNote').textContent = state.restoration.clean_note || '';
}

function renderDepth() {
  const images = state.images;
  const fresh = `?v=${Date.now()}`;
  $('effectImage').src = $('intensity').value === '0' ? images.restored : images.effect + fresh;
  $('depthImages').innerHTML =
    figure(images.depth_map + fresh, 'Bản đồ độ sâu (sáng = gần)') +
    figure(images.foreground_mask + fresh, 'Vùng chọn tiền cảnh') +
    figure(images.object_edges + fresh, 'Biên đối tượng');
}

function render(step) {
  $('results').hidden = false;
  renderStitch();
  if (step === 'restore') renderRestore();
  if (step === 'depth') renderDepth();
  const available = { 'tab-stitch': 'stitch', 'tab-restore': 'restore', 'tab-depth': 'depth' };
  document.querySelectorAll('[role=tab]').forEach(tab => {
    tab.disabled = !state.done.includes(available[tab.dataset.tab]);
  });
  if (step !== 'index') openTab(`tab-${step}`);
  $('exportLink').href = `/api/export/${state.session}`;
  if (step === 'index') {
    const idx = state.search_index || {};
    setMessage('libraryMessage', idx.error
      ? `Chưa thêm được ảnh vào thư viện: ${idx.error.message}`
      : idx.message || `Đã thêm ${(idx.added || []).length} ảnh vào thư viện tìm kiếm.`, idx.error ? 'error' : '');
  }
}

/* ---------------- kết quả: tab, so sánh, hiệu ứng, phóng to ---------------- */
function openTab(id) {
  document.querySelectorAll('[role=tab]').forEach(tab => {
    tab.classList.toggle('active', tab.dataset.tab === id);
    tab.setAttribute('aria-selected', tab.dataset.tab === id);
  });
  document.querySelectorAll('.tab').forEach(panel => panel.classList.toggle('active', panel.id === id));
}
document.querySelectorAll('[role=tab]').forEach(tab => tab.addEventListener('click', () => openTab(tab.dataset.tab)));

function setSplit(value) {
  $('compareRange').value = value;
  $('beforeImage').style.clipPath = `inset(0 ${100 - value}% 0 0)`;
  $('divider').style.left = `${value}%`;
}
$('compareRange').addEventListener('input', event => setSplit(Number(event.target.value)));

/* Thanh trượt: mỗi lúc chỉ một yêu cầu, chỉ hiện kết quả của giá trị mới nhất
   (trước đây kết quả mức cao về muộn đè lên mức 0%). */
let effectPending = null;
let effectBusy = false;

async function applyIntensity() {
  if (effectBusy) return;
  effectBusy = true;
  try {
    while (effectPending !== null) {
      const value = effectPending;
      effectPending = null;
      $('effectStatus').textContent = 'Đang cập nhật…';
      const data = await fetchJson('/api/effect', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ session: state.session, intensity: value }),
      });
      if (effectPending === null && Number($('intensity').value) === value) {
        $('effectImage').src = value === 0 ? state.images.restored : `${data.effect}?v=${Date.now()}`;
      }
    }
  } catch (error) {
    setMessage('pipelineMessage', error.message, 'error');
  } finally {
    effectBusy = false;
    $('effectStatus').textContent = '';
  }
}

$('intensity').addEventListener('input', event => {
  $('intensityValue').textContent = `${event.target.value}%`;
  // 0% = không hiệu ứng: hiện ngay ảnh đã phục hồi, không cần chờ máy chủ
  if (event.target.value === '0' && state?.images.restored) $('effectImage').src = state.images.restored;
});
$('intensity').addEventListener('change', event => {
  if (!state?.done.includes('depth')) return;
  effectPending = Number(event.target.value);
  applyIntensity();
});

const lightbox = $('lightbox');
document.addEventListener('click', event => {
  const image = event.target.closest('.gallery img, .hero img, .search-card img');
  if (!image) return;
  lightbox.querySelector('img').src = image.src;
  lightbox.querySelector('p').textContent = `${image.alt} — bấm để đóng`;
  lightbox.showModal();
});
lightbox.addEventListener('click', () => lightbox.close());

/* ---------------- tìm kiếm & thư viện ---------------- */
async function runSearch() {
  const query = $('query').value.trim();
  const button = $('searchButton');
  if (button.disabled) return;
  button.disabled = true;
  setMessage('searchMessage', 'Đang tìm… (lần đầu cần nạp mô hình, có thể mất vài chục giây)');
  try {
    const data = await fetchJson('/api/search', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ query, top_k: Number($('topK').value) }),
    });
    setMessage('searchMessage', data.results.length
      ? 'Điểm càng cao thì ảnh càng khớp với câu mô tả.' : 'Thư viện chưa có ảnh nào.');
    $('searchResults').innerHTML = data.results.map((item, rank) => {
      const title = item.origin === 'library'
        ? `Ảnh ${item.kind === 'effect' ? 'hiệu ứng' : 'đã phục hồi'} của bạn`
        : (item.caption_vi || item.file);
      return `<article class="search-card">
        <img src="${item.url}" alt="${esc(title)}">
        <div><b>#${rank + 1} · ${esc(title)}</b>
        <span>điểm ${Number(item.score).toFixed(3)} · ${esc(item.file)}</span></div>
      </article>`;
    }).join('');
    loadStatus();
  } catch (error) {
    $('searchResults').innerHTML = '';
    setMessage('searchMessage', error.message, 'error');
  } finally {
    button.disabled = false;
  }
}
$('searchButton').addEventListener('click', runSearch);
$('query').addEventListener('keydown', event => { if (event.key === 'Enter') runSearch(); });

$('importLibrary').addEventListener('change', async event => {
  const file = event.target.files[0];
  if (!file) return;
  const form = new FormData();
  form.append('archive', file);
  setMessage('libraryMessage', 'Đang nhập thư viện…');
  try {
    const data = await fetchJson('/api/library/import', { method: 'POST', body: form });
    setMessage('libraryMessage', `Đã nhập ${data.added_images} ảnh; chỉ mục có ${data.indexed}/${data.images} ảnh.`, 'ok');
    loadStatus();
  } catch (error) {
    setMessage('libraryMessage', error.message, 'error');
  }
  event.target.value = '';
});

showSelection();
loadStatus();
