
// Import ONNX Runtime Web (if using ESM modules, otherwise rely on CDN global 'ort')
// import * as ort from 'https://cdn.jsdelivr.net/npm/onnxruntime-web/dist/esm/ort.min.js';

const CIFAR100_CLASSES = [
    "apple", "aquarium_fish", "baby", "bear", "beaver",
    "bed", "bee", "beetle", "bicycle", "bottle",
    "bowl", "boy", "bridge", "bus", "butterfly",
    "camel", "can", "castle", "caterpillar", "cattle",
    "chair", "chimpanzee", "clock", "cloud", "cockroach",
    "couch", "crab", "crocodile", "cup", "dinosaur",
    "dolphin", "elephant", "flatfish", "forest", "fox",
    "girl", "hamster", "house", "kangaroo", "keyboard",
    "lamp", "lawn_mower", "leopard", "lion", "lizard",
    "lobster", "man", "maple_tree", "motorcycle", "mountain",
    "mouse", "mushroom", "oak_tree", "orange", "orchid",
    "otter", "palm_tree", "pear", "pickup_truck", "pine_tree",
    "plain", "plate", "poppy", "porcupine", "possum",
    "rabbit", "raccoon", "ray", "road", "rocket",
    "rose", "sea", "seal", "shark", "shrew",
    "skunk", "skyscraper", "snail", "snake", "spider",
    "squirrel", "streetcar", "sunflower", "sweet_pepper",
    "table", "tank", "telephone", "television", "tiger",
    "tractor", "train", "trout", "tulip", "turtle",
    "wardrobe", "whale", "willow_tree", "wolf", "woman", "worm"
];

const NULL_ID = 100n; // NULL_ID for CFG unconditional pass
let session = null;

// 1. Simple seeded Pseudo-Random Number Generator (Box-Muller transform for Gaussian Noise)
class SeededRandom {
    constructor(seed) {
        this.seed = seed;
    }
    next() {
        let x = Math.sin(this.seed++) * 10000;
        return x - Math.floor(x);
    }
    nextGaussian() {
        let u = 0, v = 0;
        while(u === 0) u = this.next(); 
        while(v === 0) v = this.next();
        return Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);
    }
}

// 2. Initialize ONNX runtime session (with download progress)
const MODEL_URL = './models/pixel_flow_transformer.onnx';
const DATA_URL = './models/pixel_flow_transformer.onnx.data';
const MODEL_LOCATION = 'pixel_flow_transformer.onnx.data';

const loadState = {
    start: 0,
    lastRender: 0,
    files: {
        model: { received: 0, total: 0 },
        data: { received: 0, total: 0 }
    }
};

async function getFileSize(url, fallback = 0) {
    try {
        const res = await fetch(url, { method: 'HEAD', cache: 'no-store' });
        const len = parseInt(res.headers.get('Content-Length') || '0', 10);
        return len > 0 ? len : fallback;
    } catch {
        return fallback;
    }
}

async function fetchWithProgress(url, key, onProgress) {
    const res = await fetch(url);
    if (!res.ok) throw new Error(`Failed to fetch ${url}: ${res.status} ${res.statusText}`);

    const declared = parseInt(res.headers.get('Content-Length') || '0', 10);
    if (declared > 0) loadState.files[key].total = declared;

    const chunks = [];
    let received = 0;

    if (!res.body) {
        const buf = new Uint8Array(await res.arrayBuffer());
        received = buf.length;
        loadState.files[key].received = received;
        if (loadState.files[key].total < received) loadState.files[key].total = received;
        onProgress();
        return buf;
    }

    const reader = res.body.getReader();
    for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        chunks.push(value);
        received += value.length;
        loadState.files[key].received = received;
        onProgress();
    }

    const out = new Uint8Array(received);
    let offset = 0;
    for (const chunk of chunks) {
        out.set(chunk, offset);
        offset += chunk.length;
    }
    return out;
}

function renderLoad(status) {
    const bar = document.getElementById('model-load-bar');
    const statusEl = document.getElementById('model-load-status');
    const pctEl = document.getElementById('model-load-pct');
    const bytesEl = document.getElementById('model-load-bytes');
    const timeEl = document.getElementById('model-load-time');
    if (!bar) return;

    const total = loadState.files.model.total + loadState.files.data.total;
    const received = loadState.files.model.received + loadState.files.data.received;
    const pct = total > 0 ? Math.min(100, (received / total) * 100) : 0;

    bar.style.width = pct.toFixed(1) + '%';
    if (pctEl) pctEl.textContent = pct.toFixed(0) + '%';
    if (bytesEl) bytesEl.textContent =
        `${(received / 1048576).toFixed(1)} / ${(total / 1048576).toFixed(1)} MB`;
    if (timeEl) timeEl.textContent = ((performance.now() - loadState.start) / 1000).toFixed(1) + 's';
    if (status && statusEl) statusEl.textContent = status;
}

function onProgress() {
    const now = performance.now();
    if (now - loadState.lastRender < 60) return;
    loadState.lastRender = now;
    renderLoad();
}

async function initModel() {
    loadState.start = performance.now();
    const timer = setInterval(() => renderLoad(), 100);
    renderLoad('Preparing download...');

    try {
        const [modelSize, dataSize] = await Promise.all([
            getFileSize(MODEL_URL, 685798),
            getFileSize(DATA_URL, 99949824)
        ]);
        loadState.files.model.total = modelSize;
        loadState.files.data.total = dataSize;
        renderLoad('Downloading weights...');

        const [modelBytes, dataBytes] = await Promise.all([
            fetchWithProgress(MODEL_URL, 'model', onProgress),
            fetchWithProgress(DATA_URL, 'data', onProgress)
        ]);
        renderLoad('Initializing session...');

        session = await ort.InferenceSession.create(modelBytes, {
            executionProviders: ['webgpu', 'wasm'],
            logSeverityLevel: 3,
            // The weights live in an external data file. In the browser this must be
            // declared explicitly; `path` must match the location stored in the model.
            externalData: [
                { path: MODEL_LOCATION, data: dataBytes }
            ]
        });

        clearInterval(timer);
        const seconds = (performance.now() - loadState.start) / 1000;
        loadState.files.model.received = loadState.files.model.total;
        loadState.files.data.received = loadState.files.data.total;
        renderLoad(`Model ready in ${seconds.toFixed(1)}s`);
        const bar = document.getElementById('model-load-bar');
        if (bar) bar.classList.replace('bg-indigo-500', 'bg-emerald-500');
        console.log(`Model loaded successfully in ${seconds.toFixed(2)}s`);
    } catch (error) {
        clearInterval(timer);
        renderLoad('Model load failed');
        const bar = document.getElementById('model-load-bar');
        if (bar) bar.classList.replace('bg-indigo-500', 'bg-rose-500');
        console.error('Error loading ONNX model:', error);
    }
}

// 3. Generate Image Function
async function generateImage(className, steps = 50, guidance = 2.0, seed = 42, canvasId) {
    if (!session) {
        alert("Model is still loading. Please wait!");
        return;
    }

    const classId = BigInt(CIFAR100_CLASSES.indexOf(className));
    if (classId < 0) {
        console.error("Invalid class name");
        return;
    }

    const rand = new SeededRandom(seed);
    const totalPixels = 3 * 32 * 32;
    
    // Create initial noise array (shape: [1, 3, 32, 32])
    let xData = new Float32Array(totalPixels);
    for (let i = 0; i < totalPixels; i++) {
        xData[i] = rand.nextGaussian();
    }

    const h = 1.0 / steps;

    // Status heading above the canvas
    const genStatus = document.getElementById('gen-status');
    const genStart = performance.now();
    const updateStatus = (k) => {
        if (!genStatus) return;
        const secs = ((performance.now() - genStart) / 1000).toFixed(1);
        genStatus.textContent = `Step ${k}/${steps} · ${secs}s`;
    };
    updateStatus(0);

    // Show the starting random noise before integrating
    renderToCanvas(xData, canvasId);
    await new Promise(requestAnimationFrame);

    // Helper function to call the ONNX model
    async function runModelForward(currentX, tValue, classLabelBigInt) {
        const inputTensor = new ort.Tensor('float32', currentX, [1, 3, 32, 32]);
        const timeTensor = new ort.Tensor('float32', new Float32Array([tValue]), [1]);
        const labelTensor = new ort.Tensor('int64', new BigInt64Array([classLabelBigInt]), [1]);

        const feeds = {
            input_images: inputTensor,
            time_steps: timeTensor,
            class_labels: labelTensor
        };

        const results = await session.run(feeds);
        return results.predicted_velocities.data;
    }

    // Euler integration loop
    for (let k = 0; k < steps; k++) {
        const t = k * h;

        // 1. Conditional prediction
        const vCond = await runModelForward(xData, t, classId);

        let vFinal = vCond;

        if (guidance !== 1.0) {
            // 2. Unconditional prediction
            const vUncond = await runModelForward(xData, t, NULL_ID);

            // 3. Apply Classifier-Free Guidance: v_uncond + guidance * (v_cond - v_uncond)
            vFinal = new Float32Array(totalPixels);
            for (let i = 0; i < totalPixels; i++) {
                vFinal[i] = vUncond[i] + guidance * (vCond[i] - vUncond[i]);
            }
        }

        // Move forward using Euler step integration
        for (let i = 0; i < totalPixels; i++) {
            xData[i] = xData[i] + h * vFinal[i];
        }

        // Render the current frame so the noise visibly flows toward the image
        renderToCanvas(xData, canvasId);
        updateStatus(k + 1);

        // Only yield to the browser occasionally to keep generation fast
        if (k % 10 === 9 || k === steps - 1) {
            await new Promise(requestAnimationFrame);
        }
    }

    // Final render (guarantees the last step is shown)
    renderToCanvas(xData, canvasId);
    if (genStatus) {
        const total = ((performance.now() - genStart) / 1000).toFixed(1);
        genStatus.textContent = `Done · ${steps} steps · ${total}s`;
    }
}

// 4. Render CHW Normalized Image Data to RGBA Canvas
function renderToCanvas(tensorData, canvasId) {
    const canvas = document.getElementById(canvasId);
    const ctx = canvas.getContext('2d');
    const imgData = ctx.createImageData(32, 32);

    // Map image tensor from [-1, 1] to [0, 255]
    for (let y = 0; y < 32; y++) {
        for (let x = 0; x < 32; x++) {
            const idxCHW_R = 0 * 1024 + y * 32 + x;
            const idxCHW_G = 1 * 1024 + y * 32 + x;
            const idxCHW_B = 2 * 1024 + y * 32 + x;

            let r = ((tensorData[idxCHW_R] + 1) / 2.0) * 255;
            let g = ((tensorData[idxCHW_G] + 1) / 2.0) * 255;
            let b = ((tensorData[idxCHW_B] + 1) / 2.0) * 255;

            // Clamp limits
            r = Math.min(Math.max(r, 0), 255);
            g = Math.min(Math.max(g, 0), 255);
            b = Math.min(Math.max(b, 0), 255);

            const pixelIdx = (y * 32 + x) * 4;
            imgData.data[pixelIdx] = r;
            imgData.data[pixelIdx + 1] = g;
            imgData.data[pixelIdx + 2] = b;
            imgData.data[pixelIdx + 3] = 255; // Alpha
        }
    }
    ctx.putImageData(imgData, 0, 0);
}

// Initialize the model on script load
initModel();
