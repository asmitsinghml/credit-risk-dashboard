const el = id => document.getElementById(id);
const API_BASE_URL = String(window.CREDIT_RISK_API_BASE || '').replace(/\/$/, '');
const MAX_UPLOAD_BYTES = 100 * 1024 * 1024;
const fmtInt = value => new Intl.NumberFormat('en-US', { maximumFractionDigits: 0 }).format(Number(value) || 0);
const fmtNum = value => Number.isFinite(Number(value))
  ? new Intl.NumberFormat('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 }).format(Number(value))
  : '—';
const fmtPct = value => Number.isFinite(Number(value)) ? `${(Number(value) * 100).toFixed(2)}%` : '—';

let selectedFile = null;
let lastResults = [];
let latestAnalysis = null;

const mappings = [
  { key: 'target_column', label: 'Historical default outcome', hint: 'Required. 0/1, good/bad or performing/defaulted labels.', required: true, detected: 'target' },
  { key: 'id_column', label: 'Loan or account ID', hint: 'Optional. Used only to label account outputs.', detected: 'id' },
  { key: 'date_column', label: 'Observation date', hint: 'Optional. Enables an out-of-time validation split.', detected: 'date' },
  { key: 'dpd_column', label: 'Current days past due', hint: '30+ DPD triggers Stage 2; 90+ DPD triggers Stage 3.', detected: 'dpd' },
  { key: 'current_default_column', label: 'Current default / credit-impaired flag', hint: 'Optional. A current default flag triggers Stage 3.', detected: 'current_default' },
  { key: 'ead_column', label: 'EAD or current loan balance', hint: 'Optional, but needed for currency-valued ECL and capital.', detected: 'ead' },
  { key: 'limit_column', label: 'Credit limit (revolving loans)', hint: 'Optional. Combine with drawn balance and a CCF for revolving EAD.', detected: 'limit' },
  { key: 'ccf_column', label: 'Credit conversion factor (CCF)', hint: 'Optional. Used with a credit limit to estimate undrawn exposure.', detected: 'ccf' },
  { key: 'lgd_column', label: 'LGD estimate', hint: 'Optional. If missing, a configured assumption or LTV proxy is used.', detected: 'lgd' },
  { key: 'recovery_pv_column', label: 'Present-value recoveries', hint: 'Optional. With EAD at default, derives LGD = 1 − PV recoveries / default EAD.', detected: 'recovery_pv' },
  { key: 'ead_at_default_column', label: 'EAD at default', hint: 'Optional. Used with present-value recoveries to derive realised LGD.', detected: 'ead_at_default' },
  { key: 'initial_pd_column', label: 'Initial lifetime PD at origination', hint: 'Optional. Required to calculate the workbook’s 3.5× relative SICR trigger.', detected: 'initial_pd' },
  { key: 'eir_column', label: 'Effective interest rate (EIR)', hint: 'Optional. Used to discount expected losses.', detected: 'eir' },
  { key: 'maturity_column', label: 'Remaining term in months', hint: 'Optional. Missing values use the maturity assumption below.', detected: 'maturity' },
  { key: 'smm_column', label: 'Monthly prepayment rate (SMM)', hint: 'Optional. Used to reduce projected EAD for mortgage prepayments.', detected: 'smm' },
  { key: 'low_credit_risk_column', label: 'Low credit-risk flag', hint: 'Optional. Suppresses PD/rating SICR where marked low risk.', detected: 'low_credit_risk' },
  { key: 'restructured_column', label: 'Restructured / forborne flag', hint: 'Optional. Mapped restructured loans trigger Stage 2.', detected: 'restructured' },
  { key: 'initial_rating_column', label: 'Rating at origination', hint: 'Optional. Used with current rating for a 2-notch downgrade trigger.', detected: 'initial_rating' },
  { key: 'current_rating_column', label: 'Current rating', hint: 'Optional. Numeric ratings or A–G grades are supported.', detected: 'current_rating' },
  { key: 'ltv_column', label: 'Loan-to-value (LTV)', hint: 'Used as a mortgage LGD proxy only when LGD is not mapped.', detected: 'ltv' },
];

function setStatus(message, kind = '') {
  const node = el('dataStatus');
  node.textContent = message;
  node.className = `data-status ${kind}`.trim();
}

function safeMessage(body, fallback) {
  if (typeof body?.detail === 'string') return body.detail;
  if (Array.isArray(body?.detail)) return body.detail.map(item => item.msg || JSON.stringify(item)).join('; ');
  return fallback;
}

function readableRequestError(error) {
  if (error instanceof TypeError && /fetch|network/i.test(error.message)) {
    return 'Could not reach the modelling API, so this file was not inspected. Refresh the page and retry. If it continues, the API connection is unavailable; this is not a column-mapping result.';
  }
  return error?.message || 'The request could not be completed. Retry or check the CSV format.';
}

async function postFile(path, file, config = null) {
  if (!API_BASE_URL) throw new Error('The modelling API address is not configured.');
  const form = new FormData();
  form.append('file', file);
  if (config) form.append('config', JSON.stringify(config));
  const response = await fetch(`${API_BASE_URL}${path}`, { method: 'POST', body: form });
  const body = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(safeMessage(body, `The API returned ${response.status}.`));
  return body;
}

function singlePercentInput(id) {
  const raw = el(id).value.trim();
  return raw === '' ? null : Number(raw) / 100;
}

el('singleAccountForm').addEventListener('submit', async event => {
  event.preventDefault();
  const button = el('singleCalculateButton');
  const resultHost = el('singleAccountResult');
  button.disabled = true;
  button.textContent = 'Scoring with project data…';
  resultHost.hidden = false;
  resultHost.className = 'single-result loading';
  resultHost.textContent = 'Fitting the PD scorecard on the project training portfolio, then scoring this account and calculating its stage, ECL and capital…';
  const payload = {
    account_label: el('singleLabel').value.trim(),
    origination_time: Number(el('singleOriginationTime').value),
    current_time: Number(el('singleCurrentTime').value),
    maturity_time: Number(el('singleMaturityTime').value),
    original_balance: Number(el('singleOriginalBalance').value),
    current_balance: Number(el('singleCurrentBalance').value),
    fico: Number(el('singleFico').value),
    original_ltv: Number(el('singleOriginalLtv').value),
    current_ltv: Number(el('singleCurrentLtv').value),
    state: el('singleState').value.trim().toUpperCase(),
    original_interest_rate: Number(el('singleOriginalRate').value),
    current_interest_rate: Number(el('singleCurrentRate').value),
    dpd: Number(el('singleDpd').value),
    initial_lifetime_pd_percent: el('singleInitialPd').value.trim() === '' ? null : Number(el('singleInitialPd').value),
    current_default: el('singleCurrentDefault').checked,
    restructured: el('singleRestructured').checked,
  };
  try {
    if (!API_BASE_URL) throw new Error('The modelling API address is not configured.');
    const response = await fetch(`${API_BASE_URL}/api/v1/ifrs9/project-data/score-account`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    const body = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(safeMessage(body, `The API returned ${response.status}.`));
    latestAnalysis = body;
    lastResults = body.results || [];
    renderResults(body);
    renderModelAccount(body);
    el('runState').textContent = 'PROJECT MODEL SCORED';
    el('resultSubtitle').textContent = `${fmtInt(body.training_source.historical_rows)} historical rows + ${payload.account_label}`;
  } catch (error) {
    resultHost.className = 'single-result error';
    resultHost.textContent = error.message;
  } finally {
    button.disabled = false;
    button.innerHTML = 'Score account &amp; calculate ECL <span>→</span>';
  }
});

function renderModelAccount(result) {
  const account = result.new_account;
  const host = el('singleAccountResult');
  host.hidden = false;
  host.className = 'single-result';
  host.replaceChildren();
  const heading = document.createElement('div');
  heading.className = 'single-result-heading';
  const title = document.createElement('h3');
  title.textContent = `${account.Account_ID} · ${account.Stage}`;
  const note = document.createElement('p');
  note.textContent = `Scored from ${fmtInt(result.training_source.historical_rows)} historical rows; the new account outcome was blank and excluded from model fitting. ${result.status}`;
  heading.append(title, note);
  const grid = document.createElement('div');
  grid.className = 'single-result-grid';
  const values = [
    ['12-month PD', fmtPct(account.PD_12M)],
    ['Lifetime PD', fmtPct(account.Lifetime_PD)],
    ['EAD', fmtNum(account.EAD)],
    ['LGD', fmtPct(account.LGD)],
    ['Stage', account.Stage],
    ['ECL', fmtNum(account.ECL)],
    ['Risk weight', fmtPct(account.Risk_Weight)],
    ['Capital requirement', fmtNum(account.Capital_Requirement)],
  ];
  values.forEach(([label, value]) => {
    const item = document.createElement('div');
    const caption = document.createElement('span'); caption.textContent = label;
    const metric = document.createElement('strong'); metric.textContent = value;
    item.append(caption, metric); grid.append(item);
  });
  host.append(heading, grid);
}

async function loadProjectTrainingData() {
  const badge = el('trainingDataBadge');
  try {
    if (!API_BASE_URL) throw new Error('API address is not configured');
    const response = await fetch(`${API_BASE_URL}/api/v1/ifrs9/project-data/preview`);
    const preview = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(safeMessage(preview, `The API returned ${response.status}.`));
    showMapping(preview);
    el('fileName').textContent = `${fmtInt(preview.rows)} historical training records loaded`;
    el('fileDetails').textContent = 'The one-account form above scores against this project dataset. Upload a CSV only to replace the built-in portfolio.';
    el('dataStatus').textContent = 'Original project training dataset is ready; one new account will be scored against it.';
    el('dataStatus').className = 'data-status success';
    badge.textContent = `${fmtInt(preview.rows)} rows ready`;

    el('runState').textContent = 'PROJECT MODEL RUNNING';
    el('resultSubtitle').textContent = 'Training and calculating from the original project portfolio…';
    const analysisResponse = await fetch(`${API_BASE_URL}/api/v1/ifrs9/project-data/analyse`);
    const analysis = await analysisResponse.json().catch(() => ({}));
    if (!analysisResponse.ok) throw new Error(safeMessage(analysis, `The project model returned ${analysisResponse.status}.`));
    latestAnalysis = analysis;
    lastResults = [];
    renderResults(analysis);
    el('runState').textContent = 'PROJECT DATA LIVE';
    el('resultSubtitle').textContent = `Original project portfolio · ${fmtInt(analysis.portfolio.accounts)} accounts modelled`;
    el('dataStatus').textContent = 'Original project dataset modelled; all portfolio outputs below are populated. Upload and analyse a CSV to replace this view.';
  } catch (error) {
    badge.textContent = 'Project data unavailable';
    badge.classList.remove('privacy-badge');
    el('dataStatus').textContent = `Could not load the original training portfolio: ${error.message}`;
    el('dataStatus').className = 'data-status error';
  }
}

loadProjectTrainingData();

function chooseFile(file) {
  if (!file) return;
  if (file.size > MAX_UPLOAD_BYTES) {
    selectedFile = null;
    el('csvFile').value = '';
    el('fileName').textContent = 'Drop your CSV here or browse files';
    el('fileDetails').textContent = 'CSV files up to 100 MB are supported.';
    el('previewButton').disabled = true;
    el('configPanel').hidden = true;
    setStatus('This CSV is larger than 100 MB. Choose a smaller file.', 'error');
    return;
  }
  selectedFile = file;
  latestAnalysis = null;
  lastResults = [];
  el('fileName').textContent = file.name;
  el('fileDetails').textContent = `${fmtNum(file.size / 1024 / 1024)} MB · CSV is inspected first, then sent to the model only when you run the analysis.`;
  el('previewButton').disabled = false;
  el('configPanel').hidden = true;
  el('downloadButton').disabled = true;
  setStatus('CSV selected. The project results stay visible until this CSV is inspected and modelled.', 'success');
  el('runState').textContent = 'FILE SELECTED';
}

el('csvFile').addEventListener('change', event => chooseFile(event.target.files?.[0]));

const dropZone = el('dropZone');
['dragenter', 'dragover'].forEach(type => dropZone.addEventListener(type, event => {
  event.preventDefault();
  dropZone.classList.add('dragging');
}));
['dragleave', 'drop'].forEach(type => dropZone.addEventListener(type, event => {
  event.preventDefault();
  dropZone.classList.remove('dragging');
}));
dropZone.addEventListener('drop', event => chooseFile(event.dataTransfer.files?.[0]));

function buildSelect({ id, label, hint, columns, selected = '', required = false, allowNone = true }) {
  const wrapper = document.createElement('label');
  wrapper.className = 'mapping-field';
  const heading = document.createElement('span');
  heading.textContent = required ? `${label} *` : label;
  const select = document.createElement('select');
  select.id = id;
  select.setAttribute('aria-label', label);
  if (allowNone) {
    const none = document.createElement('option');
    none.value = '';
    none.textContent = required ? 'Select outcome column…' : 'Not mapped';
    select.append(none);
  }
  columns.forEach(column => {
    const option = document.createElement('option');
    option.value = column.name;
    option.textContent = `${column.name} · ${column.kind}`;
    select.append(option);
  });
  select.value = selected || '';
  const detail = document.createElement('small');
  detail.textContent = hint;
  wrapper.append(heading, select, detail);
  return wrapper;
}

function showMapping(preview) {
  const grid = el('mappingGrid');
  grid.replaceChildren();
  const columns = preview.columns || [];
  const byName = new Map(columns.map(column => [column.name, column]));
  mappings.forEach(mapping => {
    const selected = byName.has(preview.detected?.[mapping.detected]) ? preview.detected[mapping.detected] : '';
    grid.append(buildSelect({
      id: `map-${mapping.key}`,
      label: mapping.label,
      hint: mapping.hint,
      columns,
      selected,
      required: Boolean(mapping.required),
    }));
  });
  const featureWrap = document.createElement('label');
  featureWrap.className = 'mapping-field feature-field';
  const featureLabel = document.createElement('span');
  featureLabel.textContent = 'Model features (auto-selected; adjust if needed)';
  const featureSelect = document.createElement('select');
  featureSelect.id = 'map-features';
  featureSelect.multiple = true;
  featureSelect.size = Math.min(7, Math.max(4, preview.suggested_features?.length || 4));
  (preview.suggested_features || []).forEach(name => {
    const column = byName.get(name);
    const option = document.createElement('option');
    option.value = name;
    option.textContent = `${name} · ${column?.kind || 'feature'}`;
    option.selected = true;
    featureSelect.append(option);
  });
  const featureHint = document.createElement('small');
  featureHint.textContent = `Outcome, ID, date, PD, DPD, balance and loss fields are excluded automatically. Up to ${preview.feature_limit || 80} features.`;
  featureWrap.append(featureLabel, featureSelect, featureHint);
  grid.append(featureWrap);
  el('dataShape').textContent = `${fmtInt(preview.rows)} rows · ${fmtInt(columns.length)} columns`;
  el('configPanel').hidden = false;
  const target = el('map-target_column');
  if (target.value) {
    const notes = (preview.mapping_suggestions || []).map(item => item.message);
    const requiredFeatureNote = preview.suggested_features?.length
      ? `${fmtInt(preview.suggested_features.length)} eligible model feature(s) selected automatically.`
      : 'No eligible model feature was detected; choose a borrower or loan input below.';
    el('configStatus').textContent = [`Outcome detected: ${target.value}.`, requiredFeatureNote, ...notes].join(' ');
  } else {
    const targetHint = (preview.mapping_suggestions || []).find(item => item.field === 'Historical default outcome')?.message;
    el('configStatus').textContent = targetHint || 'No default outcome was recognised. Map a binary historical default/non-default label to train the PD scorecard.';
  }
  document.querySelectorAll('.mapping-field select').forEach(select => select.addEventListener('change', () => {
    el('configStatus').textContent = 'Mappings updated. Selected feature fields and assumptions will be used for this run.';
  }));
}

el('previewButton').addEventListener('click', async () => {
  if (!selectedFile) return;
  const button = el('previewButton');
  button.disabled = true;
  button.textContent = 'Inspecting…';
  setStatus('Checking CSV headers, row count and column types…');
  try {
    const preview = await postFile('/api/v1/ifrs9/preview', selectedFile);
    showMapping(preview);
    const prepNote = preview.preparation_notes?.length ? ` ${preview.preparation_notes.join(' ')}` : '';
    setStatus(`${fmtInt(preview.rows)} eligible rows inspected. Confirm the outcome mapping and run the model.${prepNote}`, 'success');
    el('configPanel').scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  } catch (error) {
    setStatus(readableRequestError(error), 'error');
  } finally {
    button.disabled = !selectedFile;
    button.innerHTML = 'Inspect dataset <span>→</span>';
  }
});

function selectedFeatures() {
  return [...(el('map-features')?.selectedOptions || [])].map(option => option.value);
}

function buildConfig() {
  const config = {};
  mappings.forEach(mapping => {
    const selected = el(`map-${mapping.key}`)?.value || '';
    if (selected) config[mapping.key] = selected;
  });
  config.feature_columns = selectedFeatures();
  config.default_lgd = Number(el('defaultLgd').value) / 100;
  config.default_eir = Number(el('defaultEir').value) / 100;
  config.default_maturity_months = Number(el('defaultMaturity').value);
  config.target_horizon_months = Number(el('targetHorizon').value);
  config.default_smm = Number(el('defaultSmm').value) / 100;
  config.relative_sicr_threshold = Number(el('sicrThreshold').value);
  config.capital_ratio = Number(el('capitalRatio').value) / 100;
  config.asset_correlation = Number(el('assetCorrelation').value);
  config.scenario_weights = {
    Upside: Number(el('weightUpside').value) / 100,
    Base: Number(el('weightBase').value) / 100,
    Downside: Number(el('weightDownside').value) / 100,
  };
  config.pd_scenario_multipliers = { Upside: 0.8, Base: 1.0, Downside: 1.3 };
  config.lgd_scenario_multipliers = { Upside: 0.9, Base: 1.0, Downside: 1.1 };
  return config;
}

el('runButton').addEventListener('click', async () => {
  if (!selectedFile) return;
  const config = buildConfig();
  if (!config.target_column) {
    el('configStatus').textContent = 'Choose the historical default outcome column first.';
    el('map-target_column').focus();
    return;
  }
  if (!config.feature_columns.length) {
    el('configStatus').textContent = 'Select at least one eligible borrower or loan attribute for the scorecard.';
    el('map-features').focus();
    return;
  }
  const button = el('runButton');
  button.disabled = true;
  button.textContent = 'Training and calculating…';
  el('runState').textContent = 'MODEL RUNNING';
  setStatus('Training the PD scorecard, checking validation metrics, assigning stages and calculating ECL…');
  try {
    const result = await postFile('/api/v1/ifrs9/analyse', selectedFile, config);
    latestAnalysis = result;
    lastResults = result.results || [];
    renderResults(result);
    setStatus(`Analysis complete: ${fmtInt(result.portfolio.accounts)} accounts scored. Outputs are ready for review.`, 'success');
    el('runState').textContent = 'MODEL TRAINED';
    el('resultSubtitle').textContent = `${result.file_name || 'Portfolio'} · ${fmtInt(result.portfolio.accounts)} accounts`;
    document.querySelector('.section-title').scrollIntoView({ behavior: 'smooth', block: 'start' });
  } catch (error) {
    setStatus(readableRequestError(error), 'error');
    el('runState').textContent = 'RUN NEEDS REVIEW';
  } finally {
    button.disabled = false;
    button.innerHTML = 'Train model &amp; calculate ECL <span>→</span>';
  }
});

function renderResults(result) {
  const portfolio = result.portfolio;
  const metrics = result.model.metrics;
  el('kpiAccounts').textContent = fmtInt(portfolio.accounts);
  el('kpiDefaultRate').textContent = `Observed default rate ${fmtPct(portfolio.default_rate)}`;
  el('kpiPd').textContent = fmtPct(portfolio.mean_pd_12m);
  el('kpiEcl').textContent = fmtNum(portfolio.total_ecl);
  el('kpiEclBasis').textContent = `EAD basis: ${portfolio.ead_basis}`;
  el('kpiCapital').textContent = fmtNum(portfolio.total_capital_requirement);
  el('capitalEad').textContent = fmtNum(portfolio.total_ead);
  el('capitalRwa').textContent = fmtNum(portfolio.total_rwa);
  el('capitalNeed').textContent = fmtNum(portfolio.total_capital_requirement);
  el('stageCountBadge').textContent = `${fmtInt(portfolio.accounts)} accounts`;
  el('aucBadge').textContent = `AUC ${metrics.roc_auc == null ? '—' : Number(metrics.roc_auc).toFixed(3)}`;
  el('modelStateBadge').textContent = result.model.name;
  el('outputCaption').textContent = `${result.model.feature_count} model features · ${metrics.validation_method} · only calculated output fields are shown.`;
  renderStageChart(result.stages);
  renderCalibration(result.validation_curve || []);
  renderStageBars(result.stages);
  renderScenarios(result.scenarios || []);
  renderGrades(result.grades || []);
  renderAccounts(lastResults.length ? lastResults : (result.top_accounts || []));
  renderWarnings(result);
  el('downloadButton').disabled = !lastResults.length;
}

function renderStageChart(stages) {
  const host = el('stageChart');
  host.className = 'stage-chart';
  const colors = ['#4c83ec', '#e6ad4a', '#e47370'];
  const circumference = 2 * Math.PI * 43;
  const total = Math.max(1, stages.reduce((sum, item) => sum + item.accounts, 0));
  let offset = 0;
  const circles = stages.map((stage, index) => {
    if (!stage.accounts) return '';
    const length = circumference * stage.accounts / total;
    const circle = `<circle class="stage${index + 1}-arc" cx="50" cy="50" r="43" stroke="${colors[index]}" stroke-dasharray="${length} ${circumference - length}" stroke-dashoffset="${-offset}" />`;
    offset += length;
    return circle;
  }).join('');
  host.innerHTML = `<svg class="stage-donut" viewBox="0 0 100 100" role="img" aria-label="Stage distribution"><circle class="donut-bg" cx="50" cy="50" r="43"/>${circles}<text class="donut-center" x="50" y="48">${fmtInt(total)}</text><text class="donut-caption" x="50" y="61">ACCOUNTS</text></svg>`;
  el('stageLegend').replaceChildren();
  stages.forEach((stage, index) => {
    const item = document.createElement('span');
    const dot = document.createElement('i');
    dot.className = `stage-dot s${index + 1}`;
    const label = document.createTextNode(`${stage.stage} · ${fmtInt(stage.accounts)} (${fmtPct(stage.share)})`);
    item.append(dot, label);
    el('stageLegend').append(item);
  });
  const sicr = latestAnalysis.sicr;
  const triggerText = Object.entries(sicr.trigger_counts || {}).map(([name, count]) => `${name}: ${fmtInt(count)}`).join(' · ');
  el('sicrSummary').textContent = `PD-based SICR: ${sicr.pd_based_sicr_available ? `${sicr.relative_lifetime_pd_threshold}× lifetime PD ratio active` : 'not available without initial lifetime PD'} · ${triggerText || 'no mapped triggers'}`;
}

function renderCalibration(points) {
  const host = el('calibrationChart');
  if (!points.length) {
    host.className = 'calibration-chart empty-chart';
    host.textContent = 'No validation groups available.';
    return;
  }
  host.className = 'calibration-chart';
  const w = 520, h = 150, left = 30, right = 10, top = 10, bottom = 24;
  const x = index => left + (points.length <= 1 ? 0 : index * (w - left - right) / (points.length - 1));
  // Scale to observed portfolio risk so the decile curves remain readable for low-default books.
  const peak = Math.max(...points.flatMap(point => [point.mean_pd, point.observed_default_rate]), 0.005);
  const yMax = Math.max(0.01, Math.ceil(peak * 1.15 * 200) / 200);
  const y = value => top + (1 - Math.max(0, Math.min(yMax, value)) / yMax) * (h - top - bottom);
  const smooth = coords => coords.map((point, index) => {
    if (!index) return `M ${point[0]} ${point[1]}`;
    const prev = coords[index - 1];
    const midX = (prev[0] + point[0]) / 2;
    return `Q ${midX} ${prev[1]} ${midX} ${(prev[1] + point[1]) / 2} T ${point[0]} ${point[1]}`;
  }).join(' ');
  const predCoords = points.map((point, index) => [x(index), y(point.mean_pd)]);
  const obsCoords = points.map((point, index) => [x(index), y(point.observed_default_rate)]);
  const predicted = smooth(predCoords);
  const observed = smooth(obsCoords);
  const predictedArea = `${predicted} L ${predCoords[predCoords.length - 1][0]} ${h - bottom} L ${predCoords[0][0]} ${h - bottom} Z`;
  const grid = [0, .25, .5, .75, 1].map(fraction => {
    const value = yMax * fraction;
    return `<line class="grid" x1="${left}" x2="${w - right}" y1="${y(value)}" y2="${y(value)}"/><text x="${left - 7}" y="${y(value) + 3}" text-anchor="end">${(value * 100).toFixed(1)}%</text>`;
  }).join('');
  const circles = points.map((point, index) => `<g class="chart-mark"><circle class="pred-point" cx="${x(index)}" cy="${y(point.mean_pd)}" r="3.2"><title>Risk band ${index + 1}: predicted ${(point.mean_pd * 100).toFixed(2)}%</title></circle><circle class="obs-point" cx="${x(index)}" cy="${y(point.observed_default_rate)}" r="3.2"><title>Risk band ${index + 1}: observed ${(point.observed_default_rate * 100).toFixed(2)}% · ${fmtInt(point.accounts)} loans</title></circle></g>`).join('');
  host.innerHTML = `<svg class="calibration-svg" viewBox="0 0 ${w} ${h}" role="img" aria-label="Live model validation chart: predicted and observed default rate by risk band, scaled to portfolio default rates"><defs><linearGradient id="predAreaFill" x1="0" x2="0" y1="0" y2="1"><stop offset="0%" stop-color="#5288f2" stop-opacity=".19"/><stop offset="100%" stop-color="#5288f2" stop-opacity="0"/></linearGradient></defs>${grid}<line class="axis" x1="${left}" x2="${w - right}" y1="${h - bottom}" y2="${h - bottom}"/><path class="pred-area" d="${predictedArea}"/><path class="pred-line" d="${predicted}"/><path class="obs-line" d="${observed}"/>${circles}<text x="${left}" y="${h - 6}">LOWER RISK</text><text x="${w - right}" y="${h - 6}" text-anchor="end">HIGHER RISK</text></svg>`;
}

function renderStageBars(stages) {
  const host = el('eclStageBars');
  host.className = 'horizontal-bars';
  host.replaceChildren();
  const max = Math.max(...stages.map(item => item.ecl), 1);
  stages.forEach(stage => {
    const row = document.createElement('div');
    row.className = 'bar-item';
    const label = document.createElement('span'); label.textContent = stage.stage;
    const track = document.createElement('div'); track.className = 'bar-track';
    const fill = document.createElement('div'); fill.className = 'bar-fill'; fill.style.width = `${Math.max(stage.ecl > 0 ? 1 : 0, stage.ecl / max * 100)}%`;
    track.append(fill);
    const value = document.createElement('b'); value.textContent = fmtNum(stage.ecl);
    row.append(label, track, value); host.append(row);
  });
}

function renderScenarios(scenarios) {
  const body = el('scenarioTable'); body.replaceChildren();
  scenarios.forEach(item => {
    const row = document.createElement('tr');
    [item.scenario, fmtPct(item.weight), `${Number(item.pd_multiplier).toFixed(2)}×`, `${Number(item.lgd_multiplier).toFixed(2)}×`, fmtNum(item.ecl)].forEach(value => {
      const cell = document.createElement('td'); cell.textContent = value; row.append(cell);
    });
    body.append(row);
  });
}

function renderGrades(grades) {
  const body = el('gradeTable'); body.replaceChildren();
  grades.forEach(item => {
    const row = document.createElement('tr');
    [item.grade, fmtInt(item.accounts), fmtPct(item.mean_pd), fmtNum(item.ead), fmtNum(item.ecl)].forEach(value => {
      const cell = document.createElement('td'); cell.textContent = value; row.append(cell);
    });
    body.append(row);
  });
}

function renderAccounts(rows) {
  const body = el('accountTable'); body.replaceChildren();
  [...rows].sort((a, b) => b.ECL - a.ECL).slice(0, 12).forEach(item => {
    const row = document.createElement('tr');
    [item.Account_ID, item.Risk_Grade, item.Stage, fmtPct(item.PD_12M), fmtPct(item.LGD), fmtNum(item.EAD), fmtNum(item.ECL), fmtNum(item.RWA)].forEach(value => {
      const cell = document.createElement('td'); cell.textContent = value; row.append(cell);
    });
    body.append(row);
  });
}

function renderWarnings(result) {
  const list = el('warningList'); list.replaceChildren();
  const notes = [
    `PD model: ${result.model.name} using ${result.model.feature_count} selected features. ${result.model.metrics.validation_method}; training rows do not include missing outcome labels.`,
    `Term structure: constant-hazard conversion from the modelled 12-month PD; straight-line principal amortisation is used when no future EAD schedule is supplied.`,
    `Portfolio basis: ${result.portfolio.ead_basis}; ${result.portfolio.maturity_basis}; ${result.portfolio.discount_basis}.`,
    `SICR: 30+ DPD, 90+ DPD, mapped restructuring/rating triggers, and the 3.5× lifetime PD ratio when initial lifetime PD is available.`,
    `Capital: residential mortgage IRB estimate with ρ = ${Number(result.portfolio.capital_correlation).toFixed(2)}, confidence ${fmtPct(result.portfolio.confidence_level)} and capital ratio ${fmtPct(result.portfolio.capital_ratio)}.`,
    ...(result.data_preparation || []),
    ...(result.warnings || []),
    result.status,
  ];
  [...new Set(notes)].forEach(note => {
    const item = document.createElement('li'); item.textContent = note; list.append(item);
  });
  const m = result.model.metrics;
  el('modelMetrics').replaceChildren();
  [['ROC AUC', m.roc_auc == null ? '—' : Number(m.roc_auc).toFixed(3)], ['KS', m.ks == null ? '—' : Number(m.ks).toFixed(3)], ['Brier', Number(m.brier_score).toFixed(4)]].forEach(([label, value]) => {
    const item = document.createElement('span'); item.textContent = `${label} `;
    const strong = document.createElement('b'); strong.textContent = value; item.append(strong); el('modelMetrics').append(item);
  });
}

function csvEscape(value) {
  const text = String(value ?? '');
  return /[",\r\n]/.test(text) ? `"${text.replace(/"/g, '""')}"` : text;
}

el('downloadButton').addEventListener('click', () => {
  if (!lastResults.length) return;
  const keys = ['Account_ID', 'Risk_Grade', 'Stage', 'PD_12M', 'Lifetime_PD', 'LGD', 'EAD', 'ECL_12M', 'ECL', 'Risk_Weight', 'RWA', 'Capital_Requirement'];
  const lines = [keys.join(','), ...lastResults.map(row => keys.map(key => csvEscape(row[key])).join(','))];
  const blob = new Blob([lines.join('\r\n')], { type: 'text/csv;charset=utf-8' });
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a'); link.href = url; link.download = 'ifrs9_portfolio_results.csv'; link.click();
  URL.revokeObjectURL(url);
});

const navLinks = [...document.querySelectorAll('.nav-link')];
navLinks.forEach(link => link.addEventListener('click', () => {
  navLinks.forEach(item => item.classList.remove('active'));
  link.classList.add('active');
  el('sidebar').classList.remove('open');
}));
el('menuButton').addEventListener('click', () => el('sidebar').classList.toggle('open'));

const profilePopover = el('profilePopover');
const profileTriggers = [el('sidebarProfileBtn'), el('topProfileBtn')].filter(Boolean);
let activeProfileTrigger = null;
function closeProfile() {
  profilePopover.hidden = true;
  profileTriggers.forEach(trigger => trigger.setAttribute('aria-expanded', 'false'));
  if (activeProfileTrigger) activeProfileTrigger.focus();
  activeProfileTrigger = null;
}
profileTriggers.forEach(trigger => trigger.addEventListener('click', () => {
  if (!profilePopover.hidden && activeProfileTrigger === trigger) { closeProfile(); return; }
  activeProfileTrigger = trigger;
  const rect = trigger.getBoundingClientRect();
  profilePopover.hidden = false;
  profileTriggers.forEach(item => item.setAttribute('aria-expanded', String(item === trigger)));
  profilePopover.style.top = trigger.id === 'topProfileBtn' ? `${rect.bottom + 9}px` : 'auto';
  profilePopover.style.bottom = trigger.id === 'sidebarProfileBtn' ? `${window.innerHeight - rect.top + 9}px` : 'auto';
  profilePopover.style.left = trigger.id === 'sidebarProfileBtn' ? `${rect.left}px` : 'auto';
  profilePopover.style.right = trigger.id === 'topProfileBtn' ? '24px' : 'auto';
  el('closeProfileBtn').focus();
}));
el('closeProfileBtn').addEventListener('click', closeProfile);
profilePopover.addEventListener('click', event => event.stopPropagation());
document.addEventListener('click', event => {
  if (!profilePopover.hidden && !profilePopover.contains(event.target) && !profileTriggers.some(trigger => trigger.contains(event.target))) {
    profilePopover.hidden = true;
    profileTriggers.forEach(trigger => trigger.setAttribute('aria-expanded', 'false'));
    activeProfileTrigger = null;
  }
});
document.addEventListener('keydown', event => { if (event.key === 'Escape' && !profilePopover.hidden) closeProfile(); });
