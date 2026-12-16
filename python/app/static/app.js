let currentSession = null;

async function loadStatus() {
  try {
    const response = await fetch('/api/status');
    const data = await response.json();
    document.getElementById('appStatus').textContent =
      `Stitch ✓ · Restore ✓ · Depth: ${data.depth} · Search: ${data.search}`;
    const idx = data.search_index || {};
    document.getElementById('searchInfo').textContent =
      `Mô hình: ${idx.model || data.search} · Ngôn ngữ truy vấn: ${data.supported_languages.join(', ')} · ` +
      `Chỉ mục: ${idx.indexed ?? 0}/${idx.images ?? 0} ảnh (${idx.library_images ?? 0} ảnh từ pipeline)` +
      (idx.loaded ? ` · ${idx.precision} trên ${idx.device}` : ' · mô hình nạp ở lần tìm đầu tiên');
  } catch (_) {
    document.getElementById('appStatus').textContent = 'Server offline';
  }
}

function card(url, label, extraClass = '') {
  return `<div class="image-card ${extraClass}"><img src="${url}" alt="${label}"><span>${label}</span></div>`;
}

document.getElementById('runPipeline').addEventListener('click', async () => {
  const files = document.getElementById('images').files;
  if (!files.length) {
    document.getElementById('pipelineMessage').textContent = 'Hãy chọn ít nhất một ảnh.';
    return;
  }
  if (files.length > 3) {
    document.getElementById('pipelineMessage').textContent = 'Chỉ hỗ trợ từ 1 đến 3 ảnh.';
    return;
  }

  const form = new FormData();
  [...files].forEach(file => form.append('images', file));
  form.append('reference', document.getElementById('reference').value);
  form.append('intensity', document.getElementById('intensity').value);
  form.append('index_effect', document.getElementById('indexEffect').checked ? '1' : '0');
  const clean = document.getElementById('clean').files[0];
  if (clean) form.append('clean', clean);

  document.getElementById('pipelineMessage').textContent = 'Đang xử lý pipeline...';
  const response = await fetch('/api/pipeline', { method:'POST', body:form });
  const data = await response.json();
  if (!response.ok) {
    document.getElementById('pipelineMessage').textContent =
      `Lỗi [${data.error.code}]: ${data.error.message}`;
    document.getElementById('stitchBadge').textContent = 'Lỗi';
    return;
  }

  currentSession = data.session;
  document.getElementById('stitchBadge').textContent = data.stitch_status;
  document.getElementById('pipelineMessage').textContent = data.stitch_message;
  document.getElementById('stitchImages').innerHTML =
    card(data.images.panorama, 'Panorama') +
    card(data.images.warp_overlay, 'Warp overlay') +
    card(data.images.valid_mask, 'Valid mask');
  document.getElementById('restorationImages').innerHTML =
    card(data.images.restored_baseline, 'Baseline') +
    card(data.images.restored, `Enhanced · ${String(data.restoration.enhanced).split(' (')[0]}`);

  const box = data.restoration.crop_box || [];
  document.getElementById('compareImages').innerHTML =
    card(data.images.compare_crops,
         `Cùng một vùng ${box[2] || ''}×${box[2] || ''} px phóng to: ảnh hỏng · baseline · enhanced` +
         (data.images.diff_restored ? ' · ảnh sạch' : ''), 'wide') +
    (data.images.diff_baseline ? card(data.images.diff_baseline, 'Sai khác so với ảnh sạch: baseline (tối = tốt)') : '') +
    (data.images.diff_restored ? card(data.images.diff_restored, 'Sai khác so với ảnh sạch: enhanced (tối = tốt)') : '');
  document.getElementById('compareNote').textContent = data.restoration.clean_note || '';

  const metric = data.restoration.metrics;
  document.getElementById('metrics').textContent =
    metric.error ? `Không đo được: ${metric.error}` :
    Object.keys(metric).length ? JSON.stringify(metric, null, 2) :
    'Chưa có ảnh sạch; tải ảnh sạch để tính PSNR/SSIM.';

  document.getElementById('depthImages').innerHTML =
    card(data.images.depth_map, 'Depth map') +
    card(data.images.effect, 'Depth effect') +
    card(data.images.foreground_mask, 'Soft foreground') +
    card(data.images.object_edges, 'Object edges');

  document.getElementById('exportLink').href = `/api/export/${currentSession}`;
  document.getElementById('exportLink').textContent = 'Tải ZIP kết quả';

  const idx = data.search_index || {};
  document.getElementById('libraryMessage').textContent = idx.error
    ? `Chưa thêm được vào chỉ mục [${idx.error.code}]: ${idx.error.message}`
    : idx.message || `Đã thêm ${(idx.added || []).length} ảnh của phiên vào chỉ mục tìm kiếm.`;
  loadStatus();
});

document.getElementById('intensity').addEventListener('input', event => {
  document.getElementById('intensityValue').textContent = `${event.target.value}%`;
});

document.getElementById('intensity').addEventListener('change', async event => {
  if (!currentSession) return;
  const response = await fetch('/api/effect', {
    method:'POST',
    headers:{'Content-Type':'application/json'},
    body:JSON.stringify({session:currentSession, intensity:Number(event.target.value)})
  });
  if (!response.ok) return;
  const data = await response.json();
  document.getElementById('depthImages').innerHTML =
    card(document.querySelector('#depthImages img')?.src || '', 'Depth map') +
    card(`${data.effect}?v=${Date.now()}`, 'Depth effect') +
    card(document.querySelectorAll('#depthImages img')[2]?.src || '', 'Soft foreground') +
    card(document.querySelectorAll('#depthImages img')[3]?.src || '', 'Object edges');
});

async function runSearch() {
  const query = document.getElementById('query').value.trim();
  document.getElementById('searchMessage').textContent = 'Đang tìm (lần đầu cần nạp mô hình, có thể mất vài chục giây)...';
  const response = await fetch('/api/search', {
    method:'POST',
    headers:{'Content-Type':'application/json'},
    body:JSON.stringify({query, top_k:Number(document.getElementById('topK').value)})
  });
  const data = await response.json();
  if (!response.ok) {
    document.getElementById('searchMessage').textContent =
      `Lỗi [${data.error.code}]: ${data.error.message}`;
    document.getElementById('searchResults').innerHTML = '';
    return;
  }
  document.getElementById('searchMessage').textContent =
    data.results.length ? `${data.method} · điểm = độ tương đồng cosine giữa ảnh và câu mô tả`
                        : 'Chỉ mục chưa có ảnh nào.';
  document.getElementById('searchResults').innerHTML = data.results.map((item, rank) => {
    const title = item.origin === 'library'
      ? `Ảnh ${item.kind === 'effect' ? 'hiệu ứng' : 'đã phục hồi'} · phiên ${String(item.session || '').slice(0, 8)}`
      : (item.caption_vi || item.file);
    return `<article class="search-card">
      <img src="${item.url}" alt="${title}">
      <b>#${rank + 1} · ${title}</b>
      <span>điểm ${Number(item.score).toFixed(3)}</span>
      <span class="origin">${item.origin === 'library' ? 'từ pipeline' : 'bộ sưu tập'} · ${item.file}</span>
    </article>`;
  }).join('');
  loadStatus();
}

document.getElementById('searchButton').addEventListener('click', runSearch);

document.getElementById('importLibrary').addEventListener('change', async event => {
  const file = event.target.files[0];
  if (!file) return;
  const form = new FormData();
  form.append('archive', file);
  document.getElementById('libraryMessage').textContent = 'Đang nhập bộ sưu tập...';
  const response = await fetch('/api/library/import', { method:'POST', body:form });
  const data = await response.json();
  document.getElementById('libraryMessage').textContent = response.ok
    ? `Đã nhập ${data.added_images} ảnh; chỉ mục có ${data.indexed}/${data.images} ảnh.`
    : `Lỗi [${data.error.code}]: ${data.error.message}`;
  event.target.value = '';
  loadStatus();
});
document.getElementById('query').addEventListener('keydown', event => {
  if (event.key === 'Enter') runSearch();
});

loadStatus();
