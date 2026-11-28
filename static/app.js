/* ═══════════════════════════════════════════════
   NSE Stock Predictor — Dashboard JavaScript
   ═══════════════════════════════════════════════ */

const API = '';  // Same origin

// ─── Navigation ─────────────────────────────────

function navigate(page) {
    document.querySelectorAll('.page').forEach(p => p.classList.remove('active'));
    document.querySelectorAll('.nav-btn').forEach(b => b.classList.remove('active'));
    document.getElementById(`page-${page}`).classList.add('active');
    document.getElementById(`nav-${page}`).classList.add('active');
}

document.querySelectorAll('.nav-btn').forEach(btn => {
    btn.addEventListener('click', () => navigate(btn.dataset.page));
});

// ─── Clock ──────────────────────────────────────

function updateClock() {
    const now = new Date();
    const opts = { hour: '2-digit', minute: '2-digit', second: '2-digit', hour12: false };
    document.getElementById('clock').textContent = now.toLocaleTimeString('en-IN', opts) + ' IST';
}
setInterval(updateClock, 1000);
updateClock();

// ─── API Health ─────────────────────────────────

async function checkHealth() {
    try {
        const res = await fetch(`${API}/health`);
        const data = await res.json();
        const badge = document.getElementById('api-status');
        const statModels = document.getElementById('stat-models');
        const statApi = document.getElementById('stat-api');

        if (data.status === 'healthy') {
            badge.className = 'status-badge online';
            badge.querySelector('span:last-child').textContent = 'System Online';
            statApi.textContent = 'Online';
            statApi.style.color = '#10b981';
            const trainedStocks = data.trained_stocks ?? (data.models_loaded ? 1 : 0);
            const totalStocks = data.total_stocks ?? trainedStocks;
            statModels.textContent = `${trainedStocks}/${totalStocks}`;
            statModels.style.color = trainedStocks > 0 ? '#10b981' : '#f59e0b';
        }
    } catch {
        const badge = document.getElementById('api-status');
        badge.className = 'status-badge offline';
        badge.querySelector('span:last-child').textContent = 'API Offline';
        document.getElementById('stat-api').textContent = 'Offline';
    }
}
checkHealth();
setInterval(checkHealth, 15000);

// ─── Predict Stock ──────────────────────────────

async function predictStock(symbol) {
    symbol = symbol.toUpperCase().replace('.NS', '');
    navigate('predict');
    document.getElementById('predict-input').value = symbol;

    const loading = document.getElementById('predict-loading');
    const result = document.getElementById('predict-result');
    loading.classList.remove('hidden');
    result.classList.add('hidden');

    try {
        const res = await fetch(`${API}/predict/${symbol}`);
        if (!res.ok) throw new Error(await res.text());
        const data = await res.json();
        loading.classList.add('hidden');
        result.classList.remove('hidden');
        result.innerHTML = renderPrediction(data);
    } catch (err) {
        loading.classList.add('hidden');
        result.classList.remove('hidden');
        result.innerHTML = `<div class="error-msg">❌ ${err.message || 'Failed to get prediction'}</div>`;
    }
}

function renderPrediction(d) {
    const dirClass = `pred-direction-${d.prediction.toLowerCase()}`;
    const actionClass = `action-${d.suggested_action.toLowerCase()}`;
    const riskColor = { LOW: '#10b981', MEDIUM: '#f59e0b', HIGH: '#f43f5e' }[d.risk] || '#94a3b8';
    const confColor = d.confidence >= 65 ? '#10b981' : d.confidence >= 45 ? '#f59e0b' : '#f43f5e';

    return `
    <div class="prediction-card">
        <div class="pred-header">
            <div>
                <span class="pred-stock-name">${d.stock}</span>
                <span style="margin-left:12px;font-size:13px;color:var(--text-muted)">.NS</span>
            </div>
            <span class="pred-price">₹${d.current_price || '—'}</span>
        </div>

        <div class="pred-main">
            <div class="pred-metric">
                <span class="pred-metric-label">Direction</span>
                <span class="pred-metric-value ${dirClass}">
                    ${d.prediction === 'UP' ? '▲' : d.prediction === 'DOWN' ? '▼' : '◆'} ${d.prediction}
                </span>
            </div>
            <div class="pred-metric">
                <span class="pred-metric-label">Confidence</span>
                <span class="pred-metric-value" style="color:${confColor}">${d.confidence}%</span>
            </div>
            <div class="pred-metric">
                <span class="pred-metric-label">Risk Level</span>
                <span class="pred-metric-value" style="color:${riskColor}">${d.risk}</span>
            </div>
            <div class="pred-metric">
                <span class="pred-metric-label">Action</span>
                <span class="pred-metric-value"><span class="wl-action ${actionClass}">${d.suggested_action}</span></span>
            </div>
        </div>

        <div class="pred-probabilities">
            <div class="prob-bar-container">
                <div class="prob-bar-label"><span>▲ UP</span><span>${((d.probabilities?.UP || 0) * 100).toFixed(1)}%</span></div>
                <div class="prob-bar"><div class="prob-bar-fill up" style="width:${(d.probabilities?.UP || 0) * 100}%"></div></div>
            </div>
            <div class="prob-bar-container">
                <div class="prob-bar-label"><span>◆ SIDEWAYS</span><span>${((d.probabilities?.SIDEWAYS || 0) * 100).toFixed(1)}%</span></div>
                <div class="prob-bar"><div class="prob-bar-fill sideways" style="width:${(d.probabilities?.SIDEWAYS || 0) * 100}%"></div></div>
            </div>
            <div class="prob-bar-container">
                <div class="prob-bar-label"><span>▼ DOWN</span><span>${((d.probabilities?.DOWN || 0) * 100).toFixed(1)}%</span></div>
                <div class="prob-bar"><div class="prob-bar-fill down" style="width:${(d.probabilities?.DOWN || 0) * 100}%"></div></div>
            </div>
        </div>

        ${d.stop_loss || d.target_price || d.risk_score !== null ? `
        <div class="pred-risk-row">
            ${d.stop_loss ? `<div class="risk-item"><span class="label">Stop Loss</span><span class="value" style="color:#f43f5e">₹${d.stop_loss}</span></div>` : ''}
            ${d.target_price ? `<div class="risk-item"><span class="label">Target</span><span class="value" style="color:#10b981">₹${d.target_price}</span></div>` : ''}
            ${d.risk_score !== null && d.risk_score !== undefined ? `<div class="risk-item"><span class="label">Risk Score</span><span class="value">${d.risk_score}/100</span></div>` : ''}
        </div>` : ''}

        <p style="margin-top:20px;font-size:12px;color:var(--text-muted);text-align:center">
            ⏰ Prediction valid for next 10-15 min · ⚠️ Not financial advice
        </p>
    </div>`;
}

// ─── Quick Predict (Dashboard) ──────────────────

document.getElementById('quick-predict-btn').addEventListener('click', async () => {
    const symbol = document.getElementById('quick-predict-input').value.trim();
    if (!symbol) return;

    const resultDiv = document.getElementById('quick-predict-result');
    resultDiv.classList.remove('hidden');
    resultDiv.innerHTML = '<div class="loading-container"><div class="spinner"></div><p>Analyzing...</p></div>';

    try {
        const res = await fetch(`${API}/predict/${symbol}`);
        if (!res.ok) throw new Error(await res.text());
        const data = await res.json();
        resultDiv.innerHTML = renderPrediction(data);
    } catch (err) {
        resultDiv.innerHTML = `<div class="error-msg">❌ ${err.message}</div>`;
    }
});

document.getElementById('quick-predict-input').addEventListener('keydown', e => {
    if (e.key === 'Enter') document.getElementById('quick-predict-btn').click();
});

// ─── Predict Page ───────────────────────────────

document.getElementById('predict-btn').addEventListener('click', () => {
    const symbol = document.getElementById('predict-input').value.trim();
    if (symbol) predictStock(symbol);
});

document.getElementById('predict-input').addEventListener('keydown', e => {
    if (e.key === 'Enter') document.getElementById('predict-btn').click();
});

// ─── Global Search ──────────────────────────────

document.getElementById('global-search').addEventListener('keydown', e => {
    if (e.key === 'Enter') {
        const symbol = e.target.value.trim();
        if (symbol) { predictStock(symbol); e.target.value = ''; }
    }
});

// ─── Scanner ────────────────────────────────────

document.getElementById('scan-btn').addEventListener('click', async () => {
    const btn = document.getElementById('scan-btn');
    const loading = document.getElementById('scan-loading');
    const results = document.getElementById('scan-results');

    btn.disabled = true;
    loading.classList.remove('hidden');
    results.classList.add('hidden');

    try {
        const res = await fetch(`${API}/scan`);
        if (!res.ok) throw new Error(await res.text());
        const data = await res.json();
        loading.classList.add('hidden');
        results.classList.remove('hidden');
        results.innerHTML = renderScanResults(data);
    } catch (err) {
        loading.classList.add('hidden');
        results.classList.remove('hidden');
        results.innerHTML = `<div class="error-msg">❌ ${err.message}</div>`;
    } finally {
        btn.disabled = false;
    }
});

function renderScanResults(data) {
    if (!data.length) return '<div class="card"><p style="color:var(--text-secondary)">No opportunities found at this time.</p></div>';

    let rows = data.map(d => {
        const sym = d.symbol.replace('.NS', '');
        const scoreClass = d.score >= 60 ? 'score-high' : d.score >= 30 ? 'score-mid' : 'score-low';
        const signals = d.signals.map(s => `<span class="signal-tag">${s}</span>`).join('');

        return `<tr>
            <td><span class="stock-link" onclick="predictStock('${sym}')">${sym}</span></td>
            <td><span class="score-badge ${scoreClass}">${d.score}</span></td>
            <td>₹${d.current_price.toLocaleString()}</td>
            <td>${d.rsi.toFixed(1)}</td>
            <td>${d.volume_ratio.toFixed(1)}×</td>
            <td>${signals}</td>
        </tr>`;
    }).join('');

    return `
    <table class="scan-table">
        <thead><tr>
            <th>Symbol</th><th>Score</th><th>Price</th><th>RSI</th><th>Volume</th><th>Signals</th>
        </tr></thead>
        <tbody>${rows}</tbody>
    </table>`;
}

// ─── Backtest ───────────────────────────────────

document.getElementById('backtest-btn').addEventListener('click', async () => {
    const symbol = document.getElementById('backtest-input').value.trim().toUpperCase();
    if (!symbol) return;

    const btn = document.getElementById('backtest-btn');
    const loading = document.getElementById('backtest-loading');
    const results = document.getElementById('backtest-results');

    btn.disabled = true;
    loading.classList.remove('hidden');
    results.classList.add('hidden');

    try {
        const res = await fetch(`${API}/backtest/${symbol}`, { method: 'POST' });
        if (!res.ok) throw new Error(await res.text());
        const data = await res.json();
        loading.classList.add('hidden');
        results.classList.remove('hidden');
        results.innerHTML = renderBacktest(data);
    } catch (err) {
        loading.classList.add('hidden');
        results.classList.remove('hidden');
        results.innerHTML = `<div class="error-msg">❌ ${err.message}</div>`;
    } finally {
        btn.disabled = false;
    }
});

document.getElementById('backtest-input').addEventListener('keydown', e => {
    if (e.key === 'Enter') document.getElementById('backtest-btn').click();
});

function renderBacktest(d) {
    const metrics = [
        { label: 'Total Return', value: `${d.total_return_pct?.toFixed(2) || 0}%`, cls: d.total_return_pct > 0 ? 'metric-positive' : 'metric-negative' },
        { label: 'Final Equity', value: `₹${(d.final_equity || 0).toLocaleString('en-IN', { maximumFractionDigits: 0 })}`, cls: 'metric-neutral' },
        { label: 'Total Trades', value: d.total_trades || 0, cls: 'metric-neutral' },
        { label: 'Accuracy', value: `${((d.accuracy || 0) * 100).toFixed(1)}%`, cls: 'metric-neutral' },
        { label: 'Win Rate', value: `${((d.win_rate || 0) * 100).toFixed(1)}%`, cls: d.win_rate > 0.5 ? 'metric-positive' : 'metric-negative' },
        { label: 'Sharpe Ratio', value: (d.sharpe_ratio || 0).toFixed(2), cls: d.sharpe_ratio > 1 ? 'metric-positive' : 'metric-neutral' },
        { label: 'Sortino Ratio', value: (d.sortino_ratio || 0).toFixed(2), cls: 'metric-neutral' },
        { label: 'Max Drawdown', value: `${((d.max_drawdown || 0) * 100).toFixed(1)}%`, cls: 'metric-negative' },
        { label: 'Profit Factor', value: (d.profit_factor || 0).toFixed(2), cls: d.profit_factor > 1 ? 'metric-positive' : 'metric-negative' },
    ];

    const cards = metrics.map(m => `
        <div class="backtest-metric-card">
            <span class="label">${m.label}</span>
            <span class="value ${m.cls}">${m.value}</span>
        </div>
    `).join('');

    return `<div class="backtest-grid">${cards}</div>`;
}

// ─── Watchlist ───────────────────────────────────

document.getElementById('watchlist-btn').addEventListener('click', async () => {
    const btn = document.getElementById('watchlist-btn');
    const loading = document.getElementById('watchlist-loading');
    const results = document.getElementById('watchlist-results');

    btn.disabled = true;
    loading.classList.remove('hidden');
    results.classList.add('hidden');

    try {
        const res = await fetch(`${API}/watchlist`);
        if (!res.ok) throw new Error(await res.text());
        const data = await res.json();
        loading.classList.add('hidden');
        results.classList.remove('hidden');
        results.innerHTML = renderWatchlist(data);
    } catch (err) {
        loading.classList.add('hidden');
        results.classList.remove('hidden');
        results.innerHTML = `<div class="error-msg">❌ ${err.message}</div>`;
    } finally {
        btn.disabled = false;
    }
});

function renderWatchlist(data) {
    if (!data.length) return '<div class="card"><p style="color:var(--text-secondary)">No predictions available.</p></div>';

    const cards = data.map(d => {
        const dirEmoji = { UP: '🟢', DOWN: '🔴', SIDEWAYS: '🟡' }[d.prediction] || '⚪';
        const actionClass = `action-${d.suggested_action.toLowerCase()}`;

        return `
        <div class="watchlist-card" onclick="predictStock('${d.stock}')">
            <div class="wl-header">
                <span class="wl-symbol">${dirEmoji} ${d.stock}</span>
                <span class="wl-action ${actionClass}">${d.suggested_action}</span>
            </div>
            <div class="wl-details">
                <span>${d.prediction} · ${d.confidence}%</span>
                <span>Risk: ${d.risk}</span>
            </div>
            ${d.current_price ? `<div style="margin-top:8px;font-size:14px;font-weight:600;color:var(--text-secondary)">₹${d.current_price}</div>` : ''}
        </div>`;
    }).join('');

    return `<div class="watchlist-grid">${cards}</div>`;
}

// ─── Recommendations ────────────────────────────

async function loadRecommendations() {
    const btn = document.getElementById('recommendations-btn');
    const loading = document.getElementById('recommendations-loading');
    const results = document.getElementById('recommendations-results');

    btn.disabled = true;
    loading.classList.remove('hidden');
    results.classList.add('hidden');

    try {
        const res = await fetch(`${API}/recommendations`);
        if (!res.ok) throw new Error(await res.text());
        const data = await res.json();
        loading.classList.add('hidden');
        results.classList.remove('hidden');
        results.innerHTML = renderRecommendations(data);
    } catch (err) {
        loading.classList.add('hidden');
        results.classList.remove('hidden');
        results.innerHTML = `<div class="error-msg">❌ ${err.message}</div>`;
    } finally {
        btn.disabled = false;
    }
}

document.getElementById('recommendations-btn').addEventListener('click', loadRecommendations);

function renderRecommendations(data) {
    if (!data.length) return '<div class="card"><p style="color:var(--text-secondary)">No recommendations found at this time.</p></div>';

    // Summary banner
    const buyCount = data.filter(d => d.suggested_action === 'BUY').length;
    const sellCount = data.filter(d => d.suggested_action === 'SELL').length;
    const holdCount = data.filter(d => ['HOLD', 'AVOID'].includes(d.suggested_action)).length;

    let html = `
    <div class="reco-summary">
        <div class="reco-summary-item"><span class="reco-count" style="color:#10b981">${buyCount}</span><span class="reco-label">Buy Signals</span></div>
        <div class="reco-summary-item"><span class="reco-count" style="color:#f43f5e">${sellCount}</span><span class="reco-label">Sell Signals</span></div>
        <div class="reco-summary-item"><span class="reco-count" style="color:#f59e0b">${holdCount}</span><span class="reco-label">Hold / Avoid</span></div>
        <div class="reco-summary-item"><span class="reco-count" style="color:#6366f1">${data.length}</span><span class="reco-label">Total Analyzed</span></div>
    </div>`;

    html += '<div class="reco-grid">';

    data.forEach((d, i) => {
        const dirEmoji = { UP: '🟢', DOWN: '🔴', SIDEWAYS: '🟡' }[d.prediction] || '⚪';
        const actionClass = `action-${d.suggested_action.toLowerCase()}`;
        const scoreBarWidth = Math.min(d.composite_score, 100);
        const scoreColor = d.composite_score >= 60 ? '#10b981' : d.composite_score >= 40 ? '#f59e0b' : '#64748b';
        const signals = (d.signals || []).map(s => `<span class="signal-tag">${s}</span>`).join('');

        const rankBadge = i < 3
            ? `<span class="rank-badge rank-top">${['🥇','🥈','🥉'][i]}</span>`
            : `<span class="rank-badge">#${i + 1}</span>`;

        html += `
        <div class="reco-card" onclick="predictStock('${d.stock}')">
            <div class="reco-card-header">
                <div class="reco-left">
                    ${rankBadge}
                    <span class="reco-stock">${d.stock}</span>
                    <span class="reco-category">${d.category || ''}</span>
                </div>
                <span class="wl-action ${actionClass}">${d.suggested_action}</span>
            </div>

            <div class="reco-card-body">
                <div class="reco-metrics">
                    <div class="reco-m">
                        <span class="reco-m-label">Price</span>
                        <span class="reco-m-value">₹${d.current_price || '—'}</span>
                    </div>
                    <div class="reco-m">
                        <span class="reco-m-label">Direction</span>
                        <span class="reco-m-value">${dirEmoji} ${d.prediction}</span>
                    </div>
                    <div class="reco-m">
                        <span class="reco-m-label">Confidence</span>
                        <span class="reco-m-value" style="color:${d.confidence >= 65 ? '#10b981' : d.confidence >= 45 ? '#f59e0b' : '#f43f5e'}">${d.confidence}%</span>
                    </div>
                    <div class="reco-m">
                        <span class="reco-m-label">RSI</span>
                        <span class="reco-m-value" style="color:${d.rsi < 30 ? '#10b981' : d.rsi > 70 ? '#f43f5e' : '#94a3b8'}">${d.rsi.toFixed(1)}</span>
                    </div>
                </div>

                <div class="reco-score-section">
                    <div class="reco-score-label">
                        <span>Composite Score</span>
                        <span style="font-weight:700;color:${scoreColor}">${d.composite_score}</span>
                    </div>
                    <div class="prob-bar"><div class="prob-bar-fill" style="width:${scoreBarWidth}%;background:${scoreColor}"></div></div>
                </div>

                <div class="reco-signals">${signals}</div>

                ${d.stop_loss ? `<div class="reco-risk-row"><span>🛡 SL: ₹${d.stop_loss}</span>${d.target_price ? `<span>🎯 Target: ₹${d.target_price}</span>` : ''}</div>` : ''}
            </div>
        </div>`;
    });

    html += '</div>';
    return html;
}
