/**
 * NeuroFusion-SZ — Interactive Dashboard Controller
 * Day 1: Scaffolded. Model predictions will be wired in after training.
 */

// ─── State ───
let currentSlice = 68;
const totalSlices = 136;

// ─── DOM Elements ───
const prevBtn = document.getElementById('prev-slice');
const nextBtn = document.getElementById('next-slice');
const sliceInfo = document.getElementById('slice-info');
const predictionCards = document.getElementById('prediction-cards');

// ─── Event Listeners ───
prevBtn.addEventListener('click', () => {
    if (currentSlice > 1) {
        currentSlice--;
        updateSliceDisplay();
    }
});

nextBtn.addEventListener('click', () => {
    if (currentSlice < totalSlices) {
        currentSlice++;
        updateSliceDisplay();
    }
});

function updateSliceDisplay() {
    sliceInfo.textContent = `Slice ${currentSlice} / ${totalSlices}`;
    // TODO: Load actual slice images from data.json or preloaded array
}

// ─── Load Predictions (placeholder for Day 2+) ───
async function loadPredictions() {
    try {
        const response = await fetch('data.json');
        const data = await response.json();
        renderPredictions(data.predictions || []);
    } catch (err) {
        console.log('Predictions not yet available:', err.message);
    }
}

function renderPredictions(predictions) {
    if (!predictions.length) return;

    predictionCards.innerHTML = predictions.map(p => `
        <div class="prediction-card">
            <div class="subject-id">${p.subject_id}</div>
            <div class="diagnosis" style="color: ${p.prediction === 'SZ' ? 'var(--accent-red)' : 'var(--accent-green)'}">
                ${p.prediction === 'SZ' ? '🔴 Schizophrenia' : '🟢 Control'}
            </div>
            <div class="confidence">Confidence: ${(p.confidence * 100).toFixed(1)}%</div>
        </div>
    `).join('');
}

// ─── Initialize ───
updateSliceDisplay();
loadPredictions();

console.log('🧠 NeuroFusion-SZ Dashboard loaded. Day 1 scaffold active.');
