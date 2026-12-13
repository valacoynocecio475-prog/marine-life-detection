/* 海洋生物智能检测 - 前端推理逻辑 */
(() => {

  const IMG_SIZE = 416;
  const IOU_THRESH = 0.45;
  // 推理后端全部走本地文件，不访问任何 CDN
  const LIB_DIR = new URL('lib/', location.href).href;

  // 类别名会自动匹配模型实际类别数
  const OCEAN_NAMES = [
    '鱼', '水母', '海龟', '海星', '鲨鱼', '魔鬼鱼',
    '螃蟹', '龙虾', '海马', '章鱼', '海豚', '鲸鱼',
    '珊瑚', '海胆', '贝类', '海葵', '海鳗', '鳐鱼'
  ];
  const FISH_NAMES = [
    '蓝唐王鱼', '单角鲀', '灰礁鲨', '大白鲨', '黄鳍石斑', '棘刺豚',
    '帝王神仙鱼', '黄尾神仙鱼', '狮子鱼', '鲸鲨', '波纹鳞鲀', '眼斑鳞鲀',
    '铜带蝴蝶鱼', '金带蝴蝶鱼', '红石斑', '波纹唇鱼', '长嘴蝴蝶鱼', '刺豚', '黄嘴蝴蝶鱼'
  ];
  const COCO_NAMES = [
    '人', '自行车', '汽车', '摩托车', '飞机', '公交车', '火车', '卡车', '船', '红绿灯',
    '消防栓', '停车标志', '停车计时器', '长椅', '鸟', '猫', '狗', '马', '羊', '牛',
    '大象', '熊', '斑马', '长颈鹿', '背包', '雨伞', '手提包', '领带', '行李箱', '飞盘',
    '滑雪板', '雪板', '运动球', '风筝', '棒球棒', '棒球手套', '滑板', '冲浪板', '网球拍', '瓶子',
    '酒杯', '杯子', '叉子', '刀', '勺子', '碗', '香蕉', '苹果', '三明治', '橙子',
    '西兰花', '胡萝卜', '热狗', '披萨', '甜甜圈', '蛋糕', '椅子', '沙发', '盆栽', '床',
    '餐桌', '马桶', '电视', '笔记本电脑', '鼠标', '遥控器', '键盘', '手机', '微波炉', '烤箱',
    '烤面包机', '水槽', '冰箱', '书', '钟', '花瓶', '剪刀', '泰迪熊', '吹风机', '牙刷'
  ];
  let CLASS_NAMES = OCEAN_NAMES.slice();
  let selectedClasses = new Set();
  let session = null;
  let modelClassCount = 0;
  let currentImage = null;

  const $ = (id) => document.getElementById(id);
  const statusDot = $('statusDot');
  const statusText = $('statusText');
  const fileInput = $('fileInput');
  const dropzone = $('dropzone');
  const previewWrap = $('previewWrap');
  const previewImg = $('previewImg');
  const clearBtn = $('clearBtn');
  const classChips = $('classChips');
  const confSlider = $('confSlider');
  const confVal = $('confVal');
  const detectBtn = $('detectBtn');
  const canvas = $('resultCanvas');
  const ctx = canvas.getContext('2d');
  const emptyState = $('emptyState');
  const loadingOverlay = $('loadingOverlay');
  const resultList = $('resultList');
  const resultMeta = $('resultMeta');

  function setStatus(text, cls = '') {
    statusText.textContent = text;
    statusDot.className = 'dot ' + cls;
  }

  // ---------- 启动错误提示 ----------
  function showBootError(msg) {
    const box = $('bootError');
    const txt = $('bootErrorMsg');
    if (txt) txt.textContent = msg;
    if (box) box.hidden = false;
    setStatus('启动失败', 'error');
  }

  const payloads = {"wasm":{"parts":[{"url":"assets/wasm-34e8c5f019-00.bin","bytes":393216},{"url":"assets/wasm-34e8c5f019-01.bin","bytes":393216},{"url":"assets/wasm-34e8c5f019-02.bin","bytes":393216},{"url":"assets/wasm-34e8c5f019-03.bin","bytes":393216},{"url":"assets/wasm-34e8c5f019-04.bin","bytes":393216},{"url":"assets/wasm-34e8c5f019-05.bin","bytes":393216},{"url":"assets/wasm-34e8c5f019-06.bin","bytes":393216},{"url":"assets/wasm-34e8c5f019-07.bin","bytes":162819}],"gzip":true,"bytes":2915331},"model":{"parts":[{"url":"assets/model-22e9566bf3-00.bin","bytes":393216},{"url":"assets/model-22e9566bf3-01.bin","bytes":393216},{"url":"assets/model-22e9566bf3-02.bin","bytes":393216},{"url":"assets/model-22e9566bf3-03.bin","bytes":393216},{"url":"assets/model-22e9566bf3-04.bin","bytes":393216},{"url":"assets/model-22e9566bf3-05.bin","bytes":393216},{"url":"assets/model-22e9566bf3-06.bin","bytes":393216},{"url":"assets/model-22e9566bf3-07.bin","bytes":393216},{"url":"assets/model-22e9566bf3-08.bin","bytes":393216},{"url":"assets/model-22e9566bf3-09.bin","bytes":393216},{"url":"assets/model-22e9566bf3-10.bin","bytes":393216},{"url":"assets/model-22e9566bf3-11.bin","bytes":393216},{"url":"assets/model-22e9566bf3-12.bin","bytes":393216},{"url":"assets/model-22e9566bf3-13.bin","bytes":393216},{"url":"assets/model-22e9566bf3-14.bin","bytes":393216},{"url":"assets/model-22e9566bf3-15.bin","bytes":393216},{"url":"assets/model-22e9566bf3-16.bin","bytes":393216},{"url":"assets/model-22e9566bf3-17.bin","bytes":393216},{"url":"assets/model-22e9566bf3-18.bin","bytes":393216},{"url":"assets/model-22e9566bf3-19.bin","bytes":393216},{"url":"assets/model-22e9566bf3-20.bin","bytes":393216},{"url":"assets/model-22e9566bf3-21.bin","bytes":393216},{"url":"assets/model-22e9566bf3-22.bin","bytes":393216},{"url":"assets/model-22e9566bf3-23.bin","bytes":393216},{"url":"assets/model-22e9566bf3-24.bin","bytes":393216},{"url":"assets/model-22e9566bf3-25.bin","bytes":393216},{"url":"assets/model-22e9566bf3-26.bin","bytes":360726}],"gzip":false,"bytes":10584342}};
  async function fetchPart(part) {
    for (let attempt = 0; attempt < 3; attempt++) {
      try {
        const response = await fetch(part.url, {signal: AbortSignal.timeout(65000)});
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        const data = new Uint8Array(await response.arrayBuffer());
        if (data.length !== part.bytes) throw new Error('文件下载不完整');
        return data;
      } catch (error) {
        if (attempt === 2) throw error;
      }
    }
  }

  async function downloadRuntime() {
    const group = Object.values(payloads);
    const entries = group.flatMap(asset => asset.parts);
    const total = group.reduce((sum, asset) => sum + asset.bytes, 0);
    let downloaded = 0;
    let next = 0;
    const results = [];
    async function worker() {
      while (next < entries.length) {
        const i = next++;
        const bytes = await fetchPart(entries[i]);
        results[i] = bytes;
        downloaded += bytes.length;
        setStatus(`模型加载中… ${Math.floor(downloaded / total * 100)}%`);
      }
    }
    await Promise.all(Array.from({length: 10}, () => worker()));
    const wasmParts = results.slice(0, payloads.wasm.parts.length);
    const modelParts = results.slice(payloads.wasm.parts.length);
    const wasmStream = new Blob(wasmParts).stream().pipeThrough(new DecompressionStream('gzip'));
    return {
      wasm: new Uint8Array(await new Response(wasmStream).arrayBuffer()),
      model: new Uint8Array(await new Blob(modelParts).arrayBuffer())
    };
  }

  // ---------- 模型加载 ----------
  async function loadModel() {
    try {
      setStatus('模型加载中…');
      if (typeof ort === 'undefined') {
        throw new Error('推理引擎未加载成功，请刷新页面重试');
      }
      ort.env.wasm.wasmPaths = LIB_DIR;
      ort.env.wasm.numThreads = 1;      // 单线程，避免 SharedArrayBuffer 限制
      ort.env.wasm.proxy = false;       // 不开 worker 代理，减少出错环节
      const runtime = await downloadRuntime();
      ort.env.wasm.wasmBinary = runtime.wasm;
      session = await ort.InferenceSession.create(runtime.model, {
        executionProviders: ['wasm'],
        graphOptimizationLevel: 'all'
      });
      // 注意：1.19 里 session.outputs 是对象而非数组，必须从 outputNames 取
      const outName = session.outputNames[0];
      const outMeta = session.outputs && session.outputs[outName];
      let dims = outMeta && outMeta.dims ? outMeta.dims : null;
      if (!dims) {
        // 兜底：跑一次全零输入，从实际输出形状推断
        const zeros = new ort.Tensor('float32', new Float32Array(3 * IMG_SIZE * IMG_SIZE), [1, 3, IMG_SIZE, IMG_SIZE]);
        const probe = await session.run({ [session.inputNames[0]]: zeros });
        dims = probe[outName].dims;
      }
      if (!dims || !dims.length) throw new Error('无法读取模型输出维度');
      console.log('model outputs:', JSON.stringify(dims));
      // YOLO 输出通常为 [1, 4+nc, N] 或 [1, N, 4+nc]
      // 4+nc 远小于 N（探索锚点数），所以取更小的那个维度
      modelClassCount = Math.min(dims[1], dims[2]) - 4;
      if (modelClassCount === 19) CLASS_NAMES = FISH_NAMES.slice();
      else if (modelClassCount === 80) CLASS_NAMES = COCO_NAMES.slice();
      else CLASS_NAMES = OCEAN_NAMES.slice(0, modelClassCount);
      buildChips();
      setStatus(`模型就绪 · 支持 ${modelClassCount} 类`, 'ready');
      console.log('Model loaded:', dims, 'classes:', modelClassCount);
    } catch (e) {
      console.error(e);
      resultMeta.textContent = '模型加载失败';
      showBootError('模型加载失败：' + (e && e.message ? e.message : e) +
        '。请检查网络连接，然后点击下方按钮重试。');
    }
  }

  function buildChips() {
    classChips.innerHTML = '';
    CLASS_NAMES.forEach((name) => {
      const el = document.createElement('div');
      el.className = 'chip';
      el.textContent = name;
      el.addEventListener('click', () => {
        if (selectedClasses.has(name)) selectedClasses.delete(name);
        else selectedClasses.add(name);
        el.classList.toggle('on');
      });
      classChips.appendChild(el);
    });
  }

  // ---------- 文件选择 ----------
  dropzone.addEventListener('click', () => fileInput.click());
  dropzone.addEventListener('dragover', (e) => { e.preventDefault(); dropzone.classList.add('dragover'); });
  dropzone.addEventListener('dragleave', () => dropzone.classList.remove('dragover'));
  dropzone.addEventListener('drop', (e) => {
    e.preventDefault();
    dropzone.classList.remove('dragover');
    if (e.dataTransfer.files[0]) handleFile(e.dataTransfer.files[0]);
  });
  fileInput.addEventListener('change', (e) => { if (e.target.files[0]) handleFile(e.target.files[0]); });

  function handleFile(file) {
    if (!file.type.startsWith('image/')) { alert('请选择图片文件'); return; }
    const reader = new FileReader();
    reader.onload = (ev) => {
      currentImage = new Image();
      currentImage.onload = () => {
        previewImg.src = currentImage.src;
        dropzone.hidden = true;
        previewWrap.hidden = false;
        detectBtn.disabled = false;
        resultMeta.textContent = '就绪';
        emptyState.style.display = '';
        resultList.innerHTML = '';
      };
      currentImage.src = ev.target.result;
    };
    reader.readAsDataURL(file);
  }

  clearBtn.addEventListener('click', () => {
    fileInput.value = '';
    currentImage = null;
    previewWrap.hidden = true;
    dropzone.hidden = false;
    detectBtn.disabled = true;
    resultList.innerHTML = '';
    resultMeta.textContent = '等待检测';
    emptyState.style.display = '';
  });

  confSlider.addEventListener('input', () => { confVal.textContent = confSlider.value; });

  // 示例图快速加载
  const SAMPLES = ['samples/fish1.jpg', 'samples/fish2.jpg', 'samples/shark.jpg', 'samples/fish3.jpg'];
  const thumbsBox = $('sampleThumbs');
  SAMPLES.forEach((src) => {
    const img = document.createElement('img');
    img.src = src;
    img.title = '点击加载示例图';
    img.addEventListener('click', () => {
      currentImage = new Image();
      currentImage.onload = () => {
        previewImg.src = currentImage.src;
        dropzone.hidden = true;
        previewWrap.hidden = false;
        detectBtn.disabled = false;
        resultMeta.textContent = '示例图已加载';
        emptyState.style.display = '';
        resultList.innerHTML = '';
      };
      currentImage.src = src;
    });
    thumbsBox.appendChild(img);
  });

  // ---------- 预处理：letterbox ----------
  function letterbox(img, size = IMG_SIZE) {
    const w = img.width, h = img.height;
    const scale = Math.min(size / w, size / h);
    const nw = Math.round(w * scale), nh = Math.round(h * scale);
    const cvs = document.createElement('canvas');
    cvs.width = size; cvs.height = size;
    const c = cvs.getContext('2d');
    c.fillStyle = '#000';
    c.fillRect(0, 0, size, size);
    c.drawImage(img, (size - nw) / 2, (size - nh) / 2, nw, nh);
    const data = c.getImageData(0, 0, size, size).data;
    const chw = new Float32Array(3 * size * size);
    for (let i = 0; i < size * size; i++) {
      chw[i] = data[i * 4] / 255;
      chw[size * size + i] = data[i * 4 + 1] / 255;
      chw[2 * size * size + i] = data[i * 4 + 2] / 255;
    }
    return { data: chw, scale, padX: (size - nw) / 2, padY: (size - nh) / 2, origW: w, origH: h };
  }

  // ---------- NMS ----------
  function iou(a, b) {
    const x1 = Math.max(a[0], b[0]), y1 = Math.max(a[1], b[1]);
    const x2 = Math.min(a[2], b[2]), y2 = Math.min(a[3], b[3]);
    const iw = Math.max(0, x2 - x1), ih = Math.max(0, y2 - y1);
    const inter = iw * ih;
    const areaA = (a[2] - a[0]) * (a[3] - a[1]);
    const areaB = (b[2] - b[0]) * (b[3] - b[1]);
    return inter / (areaA + areaB - inter + 1e-6);
  }
  function nms(dets, thresh) {
    dets.sort((a, b) => b.score - a.score);
    const keep = [];
    for (const d of dets) {
      if (keep.every(k => iou(d.box, dets[k].box) < thresh)) keep.push(dets.indexOf(d));
    }
    return keep.map(i => dets[i]);
  }

  // ---------- 检测 ----------
  detectBtn.addEventListener('click', async () => {
    if (!session || !currentImage) return;
    loadingOverlay.hidden = false;
    emptyState.style.display = 'none';
    resultList.innerHTML = '';
    const t0 = performance.now();

    try {
      const { data, scale, padX, padY, origW, origH } = letterbox(currentImage);
      const input = new ort.Tensor('float32', data, [1, 3, IMG_SIZE, IMG_SIZE]);
      const outputs = await session.run({ images: input });
      const out = Object.values(outputs)[0];
      const dims = out.dims;
      const arr = out.data;
      let raw;
      if (dims[1] === modelClassCount + 4) {
        // [1, 4+nc, N] -> 转置
        const N = dims[2], C = dims[1];
        raw = new Float32Array(N * C);
        for (let c = 0; c < C; c++) for (let n = 0; n < N; n++) raw[n * C + c] = arr[c * N + n];
      } else {
        raw = arr;
      }
      const C = modelClassCount + 4;
      const N = Math.floor(raw.length / C);
      const conf = parseFloat(confSlider.value);
      const dets = [];

      for (let i = 0; i < N; i++) {
        const base = i * C;
        let bestCls = -1, bestScore = 0;
        for (let c = 0; c < modelClassCount; c++) {
          const s = raw[base + 4 + c];
          if (s > bestScore) { bestScore = s; bestCls = c; }
        }
        if (bestScore < conf) continue;
        const cx = raw[base], cy = raw[base + 1], bw = raw[base + 2], bh = raw[base + 3];
        const x1 = (cx - bw / 2 - padX) / scale;
        const y1 = (cy - bh / 2 - padY) / scale;
        const x2 = (cx + bw / 2 - padX) / scale;
        const y2 = (cy + bh / 2 - padY) / scale;
        dets.push({ box: [x1, y1, x2, y2], score: bestScore, cls: bestCls });
      }

      let final = nms(dets, IOU_THRESH);
      // 按用户勾选的类别过滤
      if (selectedClasses.size > 0) {
        final = final.filter(d => selectedClasses.has(CLASS_NAMES[d.cls]));
      }
      const cost = Math.round(performance.now() - t0);
      drawResult(final, origW, origH, cost);
    } catch (e) {
      console.error(e);
      resultMeta.textContent = '检测出错：' + e.message;
    } finally {
      loadingOverlay.hidden = true;
      emptyState.style.display = 'none';
    }
  });

  function drawResult(dets, origW, origH, cost) {
    canvas.width = origW;
    canvas.height = origH;
    ctx.clearRect(0, 0, origW, origH);
    ctx.drawImage(currentImage, 0, 0);
    const colors = ['#35d0e0', '#ff6b8a', '#4ade80', '#fbbf24', '#a78bfa', '#f472b6',
                    '#38bdf8', '#f97316', '#22d3ee', '#facc15', '#818cf8', '#34d399'];
    dets.forEach((d, i) => {
      const [x1, y1, x2, y2] = d.box;
      const color = colors[d.cls % colors.length];
      ctx.strokeStyle = color;
      ctx.lineWidth = Math.max(2, origW / 400);
      ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
      const label = `${CLASS_NAMES[d.cls]} ${(d.score * 100).toFixed(0)}%`;
      ctx.font = `bold ${Math.max(13, Math.round(origW / 45))}px sans-serif`;
      const tw = ctx.measureText(label).width;
      const lh = Math.max(22, Math.round(origW / 32));
      ctx.fillStyle = color;
      ctx.fillRect(x1, y1 - lh, tw + 12, lh);
      ctx.fillStyle = '#061224';
      ctx.fillText(label, x1 + 6, y1 - 6);
    });

    resultMeta.textContent = `${dets.length} 个目标 · ${cost} ms`;
    if (dets.length === 0) {
      resultList.innerHTML = '<div class="no-result">未检测到目标，试试降低置信度或换一张图片</div>';
      return;
    }
    resultList.innerHTML = '';
    dets.forEach((d, i) => {
      const el = document.createElement('div');
      el.className = 'result-item';
      el.innerHTML = `
        <span class="rank">${i + 1}</span>
        <span class="name">${CLASS_NAMES[d.cls]}</span>
        <span class="box">[${d.box.map(v => Math.round(v)).join(', ')}]</span>
        <span class="score">${(d.score * 100).toFixed(1)}%</span>`;
      resultList.appendChild(el);
    });
  }

  // 重试按钮
  const bootRetry = $('bootRetryBtn');
  if (bootRetry) bootRetry.addEventListener('click', () => location.reload());

  loadModel();
})();
