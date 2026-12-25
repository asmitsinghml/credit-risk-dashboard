const initialData = {
  observations: 65968,
  totalEad: 65968,
  meanPd: 0.014948797304766597,
  expectedLoss: 276.119832968236,
  averageRiskWeight: 0.7064453869694026,
  lgd: 0.28,
  grades: [
    { grade: 'A', count: 196, pd: 0.00007083349711679757, riskWeight: 0.02543760714832657 },
    { grade: 'B', count: 247, pd: 0.0006846366941015053, riskWeight: 0.11798859741565346 },
    { grade: 'C', count: 7011, pd: 0.0030561554369098777, riskWeight: 0.3034172590885147 },
    { grade: 'D', count: 42445, pd: 0.010651160672216674, riskWeight: 0.6277369655053404 },
    { grade: 'E', count: 16019, pd: 0.03166987475367003, riskWeight: 1.105372505468004 },
    { grade: 'F', count: 50, pd: 0.10248655585025512, riskWeight: 1.802885271982163 }
  ]
};

const SNAPSHOT_STATUS = 'Showing the project’s aggregate model snapshot. No account-level records are included.';
const fmtInt = n => new Intl.NumberFormat('en-US', { maximumFractionDigits: 0 }).format(n);
const fmtPct = n => Number.isFinite(n) ? `${(100 * n).toFixed(2)}%` : '—';
const fmtNum = n => Number.isFinite(n)
  ? new Intl.NumberFormat('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 }).format(n)
  : '—';
const el = id => document.getElementById(id);
const API_BASE_URL = String(window.CREDIT_RISK_API_BASE || '').replace(/\/$/, '');

function render(data, sourceLabel, isCustom = false) {
  el('observations').textContent = fmtInt(data.observations);
  el('meanPd').textContent = fmtPct(data.meanPd);
  el('expectedLoss').textContent = fmtNum(data.expectedLoss);
  el('riskWeight').textContent = fmtPct(data.averageRiskWeight);
  el('lgd').textContent = fmtPct(data.lgd);

  const status = el('dataStatus');
  status.textContent = sourceLabel;
  status.classList.remove('error');

  const resetBtn = el('resetSnapshot');
  if (resetBtn) resetBtn.hidden = !isCustom;

  const maxCount = Math.max(...data.grades.map(g => g.count), 1);
  const list = el('gradeList');
  const table = el('gradeTable');
  list.replaceChildren();
  table.replaceChildren();

  data.grades.forEach(item => {
    const row = document.createElement('div');
    row.className = 'grade-row';

    const badge = document.createElement('span');
    badge.className = `grade-letter grade-${item.grade.toLowerCase()}`;
    badge.textContent = item.grade;

    const track = document.createElement('div');
    track.className = 'bar-track';
    track.title = `${fmtInt(item.count)} observations`;

    const fill = document.createElement('div');
    fill.className = 'bar-fill';
    fill.style.width = `${Math.max(2, (item.count / maxCount) * 100)}%`;
    track.append(fill);

    const pdSpan = document.createElement('span');
    pdSpan.className = 'grade-pd';
    pdSpan.textContent = fmtPct(item.pd);

    row.append(badge, track, pdSpan);
    list.append(row);

    const tr = document.createElement('tr');
    const gradeTd = document.createElement('td');
    gradeTd.className = 'grade-cell';
    gradeTd.textContent = item.grade === 'NR' ? 'Unrated' : item.grade;

    const countTd = document.createElement('td');
    countTd.textContent = fmtInt(item.count);

    const pdTd = document.createElement('td');
    pdTd.textContent = fmtPct(item.pd);

    const rwTd = document.createElement('td');
    rwTd.textContent = fmtPct(item.riskWeight);

    tr.append(gradeTd, countTd, pdTd, rwTd);
    table.append(tr);
  });
}

function parseCsv(text) {
  const rows = [];
  let row = [];
  let field = '';
  let quoted = false;
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    if (quoted) {
      if (c === '"' && text[i + 1] === '"') {
        field += '"';
        i++;
      } else if (c === '"') {
        quoted = false;
      } else {
        field += c;
      }
    } else if (c === '"') {
      quoted = true;
    } else if (c === ',') {
      row.push(field);
      field = '';
    } else if (c === '\n') {
      row.push(field);
      rows.push(row);
      row = [];
      field = '';
    } else if (c !== '\r') {
      field += c;
    }
  }
  if (field.length || row.length) {
    row.push(field);
    rows.push(row);
  }
  if (rows.length < 2) {
    throw new Error('CSV must include a header row and at least one data row.');
  }
  const headers = rows.shift().map(h => h.trim().replace(/^\uFEFF/, ''));
  const dataRows = rows
    .filter(r => r.some(v => v.trim() !== ''))
    .map(values => Object.fromEntries(headers.map((h, i) => [h, (values[i] ?? '').trim()])));
  if (!dataRows.length) {
    throw new Error('CSV does not contain any non-empty data rows.');
  }
  return dataRows;
}

function number(row, key) {
  const raw = String(row[key] ?? '').trim().replace(/,/g, '');
  if (!raw) return NaN;
  const val = Number(raw);
  return Number.isFinite(val) ? val : NaN;
}

function summarize(rows) {
  const pdKey = ['MoC_Adjusted_PD', 'Final_PD', 'Logistic_PD'].find(k => k in rows[0]);
  if (!pdKey) {
    throw new Error('No PD column found. Expected MoC_Adjusted_PD, Final_PD, or Logistic_PD.');
  }
  const gradeKey = 'Rating_Grade' in rows[0] ? 'Rating_Grade' : null;
  const lgdKey = 'LGD' in rows[0] ? 'LGD' : null;
  const eadKey = 'EAD' in rows[0] ? 'EAD' : null;
  const rwKey = 'Risk_Weight' in rows[0] ? 'Risk_Weight' : null;
  const lossKey = 'Expected_Loss' in rows[0] ? 'Expected_Loss' : null;

  const valid = rows
    .map(r => ({ r, pd: number(r, pdKey) }))
    .filter(x => Number.isFinite(x.pd) && x.pd >= 0 && x.pd <= 1);
  if (!valid.length) {
    throw new Error('CSV contains no valid PD values between 0 and 1.');
  }

  let pdSum = 0;
  let lossSum = 0;
  let rwWeightedSum = 0;
  let rwEadSum = 0;
  let lgdSum = 0;
  let eadSum = 0;
  let unratedCount = 0;
  const groups = new Map();

  for (const { r, pd } of valid) {
    const rawLgd = lgdKey ? number(r, lgdKey) : initialData.lgd;
    const lgd = Number.isFinite(rawLgd) && rawLgd >= 0 ? rawLgd : initialData.lgd;

    const rawEad = eadKey ? number(r, eadKey) : 1;
    const ead = Number.isFinite(rawEad) && rawEad >= 0 ? rawEad : 1;

    const rw = rwKey ? number(r, rwKey) : NaN;
    const rawLoss = lossKey ? number(r, lossKey) : NaN;
    const loss = Number.isFinite(rawLoss) ? rawLoss : pd * lgd * ead;

    pdSum += pd;
    lossSum += Number.isFinite(loss) ? loss : 0;
    lgdSum += lgd;
    eadSum += ead;

    if (Number.isFinite(rw)) {
      rwWeightedSum += rw * ead;
      rwEadSum += ead;
    }

    const rawGrade = gradeKey ? r[gradeKey].trim().toUpperCase() : '';
    const grade = /^[A-G]$/.test(rawGrade) ? rawGrade : 'NR';
    if (grade === 'NR') unratedCount++;

    if (!groups.has(grade)) {
      groups.set(grade, { grade, count: 0, pd: 0, rwWeighted: 0, rwEad: 0 });
    }
    const g = groups.get(grade);
    g.count++;
    g.pd += pd;
    if (Number.isFinite(rw)) {
      g.rwWeighted += rw * ead;
      g.rwEad += ead;
    }
  }

  const gradeRank = grade => (grade === 'NR' ? 'Z' : grade);
  const grades = [...groups.values()]
    .sort((a, b) => gradeRank(a.grade).localeCompare(gradeRank(b.grade)))
    .map(g => ({
      grade: g.grade,
      count: g.count,
      pd: g.pd / g.count,
      riskWeight: g.rwEad > 0 ? g.rwWeighted / g.rwEad : null
    }));

  return {
    observations: valid.length,
    totalEad: eadSum,
    hasEad: Boolean(eadKey),
    unratedCount,
    meanPd: pdSum / valid.length,
    expectedLoss: lossSum,
    averageRiskWeight: rwEadSum > 0 ? rwWeightedSum / rwEadSum : null,
    lgd: lgdSum / valid.length,
    grades
  };
}

async function loadApiSummary() {
  if (!API_BASE_URL) return;
  try {
    const response = await fetch(`${API_BASE_URL}/api/v1/dashboard/summary`);
    if (!response.ok) throw new Error(`API returned ${response.status}`);
    const body = await response.json();
    const summary = body.summary;
    render({
      observations: summary.observations,
      totalEad: summary.total_ead_units,
      meanPd: summary.mean_moc_adjusted_pd,
      expectedLoss: summary.total_expected_loss_units,
      averageRiskWeight: summary.average_risk_weight,
      lgd: summary.working_lgd,
      grades: summary.grades.map(g => ({ grade:g.grade, count:g.observations, pd:g.moc_adjusted_pd, riskWeight:g.risk_weight }))
    }, 'Live aggregate summary loaded from the backend API. No account-level records are included.');
    el('calculatorResult').textContent = 'Backend connected. Enter PD, LGD and EAD to calculate the illustrative baseline.';
  } catch (error) {
    const status = el('dataStatus');
    status.textContent = `Backend not reachable (${error.message}); showing the bundled aggregate snapshot.`;
  }
}

el('csvFile').addEventListener('change', async event => {
  const file = event.target.files?.[0];
  if (!file) return;
  try {
    const data = summarize(parseCsv(await file.text()));
    const eadInfo = !data.hasEad
      ? 'EAD missing; using 1 model unit per row.'
      : `Total EAD ${fmtNum(data.totalEad)}.`;
    const gradeInfo = data.unratedCount
      ? ` ${fmtInt(data.unratedCount)} row(s) without A–G grade shown as Unrated.`
      : '';
    render(
      data,
      `${file.name} · ${fmtInt(data.observations)} valid rows · ${eadInfo}${gradeInfo} Parsed locally in this browser.`,
      true
    );
  } catch (error) {
    const status = el('dataStatus');
    status.textContent = error.message || 'Could not read CSV file.';
    status.classList.add('error');
  } finally {
    event.target.value = '';
  }
});

const uploadLabel = document.querySelector('label[for="csvFile"]');
if (uploadLabel) {
  uploadLabel.addEventListener('keydown', event => {
    if (event.key === 'Enter' || event.key === ' ') {
      event.preventDefault();
      el('csvFile').click();
    }
  });
}

el('resetSnapshot')?.addEventListener('click', () => {
  render(initialData, SNAPSHOT_STATUS, false);
});

el('dismissPrivacy').addEventListener('click', () => {
  el('privacyBanner').hidden = true;
});

el('menuButton').addEventListener('click', () => {
  el('sidebar').classList.toggle('open');
});

const navLinks = document.querySelectorAll('.nav-link');
navLinks.forEach(link => link.addEventListener('click', () => {
  navLinks.forEach(item => item.classList.remove('active'));
  link.classList.add('active');
  el('sidebar').classList.remove('open');
}));

render(initialData, SNAPSHOT_STATUS, false);
loadApiSummary();

el('baselineForm').addEventListener('submit', async event => {
  event.preventDefault();
  const result = el('calculatorResult');
  if (!API_BASE_URL) {
    result.textContent = 'The backend URL is not configured. Set it in api-config.js after deploying the Render service.';
    return;
  }
  const button = event.currentTarget.querySelector('button[type="submit"]');
  button.disabled = true;
  result.textContent = 'Calculating…';
  try {
    const response = await fetch(`${API_BASE_URL}/api/v1/ecl/baseline`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        pd: Number(el('inputPd').value) / 100,
        lgd: Number(el('inputLgd').value) / 100,
        ead: Number(el('inputEad').value),
        pd_horizon: 'unspecified'
      })
    });
    const body = await response.json();
    if (!response.ok) throw new Error(body.detail?.[0]?.msg || `API returned ${response.status}`);
    result.textContent = `Baseline expected loss: ${fmtNum(body.expected_loss)} (same unit as EAD). This is not a full IFRS 9 ECL result.`;
  } catch (error) {
    result.textContent = `Calculation failed: ${error.message}`;
  } finally {
    button.disabled = false;
  }
});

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
  if (!profilePopover.hidden && activeProfileTrigger === trigger) {
    closeProfile();
    return;
  }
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
document.addEventListener('keydown', event => {
  if (event.key === 'Escape' && !profilePopover.hidden) closeProfile();
});
