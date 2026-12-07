
import React, { useState, useEffect } from 'react';
import { createRoot } from 'react-dom/client';
import './style.css';

const names = {
  Radial_error_m: 'Radial error (m)',
  AlongTrack_error_m: 'Along-track error (m)',
  CrossTrack_error_m: 'Cross-track error (m)',
  Clock_error_ns: 'Clock error (ns)'
};

const horizons = ['15min', '30min', '1h', '2h', '6h', '12h', '24h'];

const fmt = v => v == null ? '-' :
  typeof v === 'number' ? v.toFixed(4) : String(v);

const utc = v => v?.slice(0, 16).replace('T', ' ');

const query = o => new URLSearchParams(o).toString();

async function api(path, options) {
  const r = await fetch(path, options);
  if (!r.ok) {
    const d = await r.json().catch(() => ({}));
    throw Error(typeof d.detail === 'string'
      ? d.detail : `HTTP ${r.status}`);
  }
  return r.json();
}

function useData(path) {
  const [state, set] = useState({
    data: null, error: '', loading: true, path
  });

  useEffect(() => {
    if (!path) return;

    const c = new AbortController();

    set({ data: null, error: '', loading: true, path });

    api(path, { signal: c.signal })
      .then(data => {
        if (!c.signal.aborted)
          set({ data, error: '', loading: false, path });
      })
      .catch(e => {
        if (!c.signal.aborted)
          set({
            data: null,
            error: e.message,
            loading: false,
            path
          });
      });

    return () => c.abort();
  }, [path]);

  return state.path === path
    ? state
    : { data: null, error: '', loading: true };
}

function Select({ label, value, onChange, options, disabled }) {
  return (
    <label>
      {label}
      <select
        value={value}
        disabled={disabled}
        onChange={e => onChange(e.target.value)}
      >
        {options.map(v => (
          <option key={v} value={v}>
            {names[v] || String(v).replace('T', ' ')}
          </option>
        ))}
      </select>
    </label>
  );
}


function displayHeader(k) {
  const labels = {
    RMSE_ns: 'RMSE (ns)',
    MAE_ns: 'MAE (ns)',
    RMSE_m: 'RMSE (m)',
    MAE_m: 'MAE (m)',
    Level: 'Nominal coverage',
    PICP: 'Observed coverage',
    MPIW: 'Mean interval width',
    CoverageError: 'Coverage error (pp)',
    IntervalScore: 'Interval score',
    Mean_ms: 'Mean latency (ms)',
    Timestamp_UTC: 'Timestamp (UTC)'
  };
  return labels[k] || k;
}

function displayCell(k,v) {
  if (v == null) return '-';
  if (typeof v !== 'number') return names[v] || String(v);
  if (['Windows','Points'].includes(k))
    return v.toLocaleString('en-US',{maximumFractionDigits:0});
  if (['Level','PICP','coverage_before','coverage_after'].includes(k))
    return (v*100).toFixed(2)+'%';
  if (k === 'CoverageError')
    return (v>0?'+':'')+(v*100).toFixed(2);
  if (k === 'Mean_ms') return v.toFixed(2);
  return fmt(v);
}

function benchmarkSummary(rows) {
  return rows.map(({SSE,SAE,...r})=>r);
}

function Table({ rows }) {
  if (!rows?.length) return <p>No records.</p>;

  const keys = Object.keys(rows[0]);

  return (
    <div className="scroll">
      <table>
        <thead>
          <tr>
            {keys.map(k => <th key={k}>{displayHeader(k)}</th>)}
          </tr>
        </thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={i}>
              {keys.map(k => <td key={k}>{displayCell(k,r[k])}</td>)}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function Metrics({ items }) {
  return (
    <div className="metrics">
      {items.map(([v, l]) => (
        <section key={l}>
          <strong>{v}</strong>
          <small>{l}</small>
        </section>
      ))}
    </div>
  );
}

function Graph({
  rows,
  level = '95',
  adaptive = false,
  historyCount = 0
}) {
  const lower = adaptive ? 'Lower' + level : 'Lower';
  const upper = adaptive ? 'Upper' + level : 'Upper';

  const keys = [
    'Actual',
    'Prediction',
    ...(level === 'off' ? [] : [lower, upper])
  ];

  const colors = [
    '#8ea9c5', '#4de1d2', '#ba9bfa', '#ba9bfa'
  ];

  const vals = rows
    .flatMap(r => keys.map(k => r[k]))
    .filter(Number.isFinite);

  if (!vals.length) return <p>No chart data.</p>;

  let lo = Math.min(...vals);
  let hi = Math.max(...vals);

  const pad = (hi - lo || Math.max(Math.abs(lo), 1)) * .08;

  lo -= pad;
  hi += pad;

  const x = i => 65 + i * 780 / Math.max(1, rows.length - 1);
  const y = v => 235 - (v - lo) / (hi - lo) * 205;

  const band = rows
    .map((r, i) => ({ r, i }))
    .filter(({ r }) =>
      Number.isFinite(r[lower]) &&
      Number.isFinite(r[upper])
    );

  return (
    <>
      <svg viewBox="0 0 880 280"
        role="img"
        aria-label="Satellite error time series">

        {Array.from({ length: 5 }, (_, i) => {
          const v = lo + (hi - lo) * i / 4;

          return (
            <g key={i}>
              <line
                x1="65" x2="845"
                y1={y(v)} y2={y(v)}
                stroke="#294052"
              />
              <text x="58" y={y(v) + 4}
                textAnchor="end">
                {fmt(v)}
              </text>
            </g>
          );
        })}

        {level !== 'off' && band.length > 1 && (
          <polygon
            fill="#a78bfa"
            opacity=".2"
            points={[
              ...band.map(({ r, i }) =>
                `${x(i)},${y(r[upper])}`),
              ...band.slice().reverse().map(({ r, i }) =>
                `${x(i)},${y(r[lower])}`)
            ].join(' ')}
          />
        )}

        {keys.map((k, j) => {
          let d = '';
          let started = false;
          const valid = [];

          rows.forEach((r, i) => {
            if (Number.isFinite(r[k])) {
              d += `${started ? 'L' : 'M'}${x(i)},${y(r[k])} `;
              started = true;
              valid.push(i);
            } else {
              started = false;
            }
          });

          return (
            <g key={k}>
              <path
                d={d}
                fill="none"
                stroke={colors[j]}
                strokeWidth={j < 2 ? 2 : 1}
                strokeDasharray={j > 1 ? '4 4' : undefined}
              />
              {valid.length === 1 && (
                <circle
                  cx={x(valid[0])}
                  cy={y(rows[valid[0]][k])}
                  r="4"
                  fill={colors[j]}
                />
              )}
            </g>
          );
        })}

        {historyCount > 0 && (
          <line
            x1={x(historyCount - 1)}
            x2={x(historyCount - 1)}
            y1="25" y2="245"
            stroke="#f5b96a"
            strokeDasharray="4 4"
          />
        )}

        <text x="65" y="265">
          {utc(rows[0]?.Timestamp_UTC)}
        </text>

        <text x="845" y="265" textAnchor="end">
          {utc(rows.at(-1)?.Timestamp_UTC)} UTC
        </text>
      </svg>

      <div className="legend">
        Actual <span>Prediction</span>
        {level !== 'off' && band.length > 0 && (
          <em>
            {adaptive
              ? `${level}% nominal empirical interval`
              : 'Uncalibrated band'}
          </em>
        )}
      </div>
    </>
  );
}

function Bars({ rows, metric, labelKey = 'Model' }) {
  const data = rows
    .filter(r => Number.isFinite(r[metric]))
    .slice()
    .sort((a, b) => a[metric] - b[metric]);

  const max = Math.max(...data.map(r => r[metric]), 1e-12);

  return (
    <div className="bars">
      {data.map((r, i) => (
        <div className="barrow" key={i}>
          <span>{r[labelKey]}</span>
          <div className="track">
            <div
              className={r.Model === 'Adaptive'
                ? 'fill adaptive' : 'fill'}
              style={{
                width: `${Math.max(0, r[metric] / max * 100)}%`
              }}
            />
          </div>
          <b>{fmt(r[metric])}</b>
        </div>
      ))}
    </div>
  );
}

function State({ state, children }) {
  return state.loading
    ? <p>Loading...</p>
    : state.error
      ? <div className="error">{state.error}</div>
      : children(state.data);
}

function App() {
  const meta = useData('/api/meta');
  const health = useData('/health');

  const [page, P] = useState('Overview');
  const [sat, S] = useState('R09');
  const [target, T] = useState('Clock_error_ns');
  const [model, K] = useState('Adaptive');
  const [horizon, H] = useState('24h');
  const [launch, L] = useState('');
  const [result, R] = useState(null);
  const [busy, B] = useState(false);
  const [error, F] = useState('');
  const [level, V] = useState('95');
  const [split, Q] = useState('test');
  const [metric, J] = useState('RMSE');
  const [latency, A] = useState(null);

  const selection = query({
    satellite: sat, target, model
  });

  const launches = useData('/api/launches?' + selection);
  const dates = launches.data || [];
  const chosen = dates.includes(launch)
    ? launch : dates[0] || '';

  const benchmark = useData(
    page === 'Model comparison' || page === 'Overview'
      ? '/api/benchmarks?' + query({
          target,
          split: page === 'Overview' ? 'test' : split
        })
      : null
  );

  const uncertainty = useData(
    page === 'Uncertainty'
      ? '/api/uncertainty?' + query({ target, split })
      : null
  );

  const legacy = useData(
    page === 'Evaluation' ? '/api/evaluation' : null
  );

  useEffect(() => {
    L('');
    R(null);
    F('');
  }, [sat, target, model, horizon]);

  async function predict() {
    B(true);
    F('');
    R(null);

    const start = performance.now();

    try {
      const data = await api('/api/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          satellite: sat,
          target,
          model,
          horizon,
          launch: chosen
        })
      });

      A(performance.now() - start);
      R(data);
    } catch (e) {
      F(e.message);
    } finally {
      B(false);
    }
  }

  function download() {
    const rows = result.points;
    const keys = Object.keys(rows[0]);

    const csv = [
      keys.join(','),
      ...rows.map(r => keys.map(k => r[k] ?? '').join(','))
    ].join('\n');

    const u = URL.createObjectURL(
      new Blob([csv], { type: 'text/csv' })
    );

    const a = document.createElement('a');

    a.href = u;
    a.download =
      `${result.config.satellite}_${result.config.model}_${result.config.target}.csv`;

    a.click();

    setTimeout(() => URL.revokeObjectURL(u), 1000);
  }

  const targetSelect = (
    <Select
      label="Error component"
      value={target}
      onChange={T}
      options={Object.keys(names)}
      disabled={busy}
    />
  );

  const splitSelect = (
    <Select
      label="Dataset split"
      value={split}
      onChange={Q}
      options={['test', 'validation']}
    />
  );

  const pages = [
    'Overview',
    'Prediction',
    'Model comparison',
    'Uncertainty',
    'Evaluation',
    'System performance'
  ];

  return (
    <div className="shell">
      <aside>
        <div className="logo">
          GNSS<span>INTELLIGENCE</span>
        </div>

        <small>RESEARCH CONSOLE</small>

        {pages.map(p => (
          <button
            key={p}
            disabled={busy}
            className={page === p ? 'active' : ''}
            onClick={() => P(p)}
          >
            {p}
          </button>
        ))}

        <footer>
          Historical data - UTC
          <br />
          Local CPU inference
        </footer>
      </aside>

      <main>
        <header>
          <div>
            <small>SATELLITE ERROR FORECASTING</small>
            <h1>{page}</h1>
          </div>

          <div className={`status ${health.data?.status === 'ok' ? 'online' : health.error ? 'offline' : 'connecting'}`}>
            {health.data?.status === 'ok'
              ? 'API online'
              : health.error
                ? 'API unavailable'
                : 'Connecting...'}
          </div>
        </header>

        {meta.error && (
          <div className="error">{meta.error}</div>
        )}

        {error && <div className="error">{error}</div>}

        {page === 'Overview' && (
          <>
            <p>
              Horizon-adaptive multi-model fusion for
              satellite clock and ephemeris error forecasting.
            </p>

            <Metrics items={[
              [meta.data?.satellites.length ?? '-', 'Dataset satellites'],
              [meta.data?.models.length ?? '-', 'Selectable models'],
              [13, 'Benchmark methods'],
              ['24 h', 'Maximum forecast'],
              ['15 min', 'Resolution']
            ]} />

            <section>
              <h2>Held-out test benchmark - 24 hours</h2>
              {targetSelect}

              <State state={benchmark}>
                {data => (
                  <Table rows={benchmarkSummary(data.filter(r =>
                    r.Horizon === '24h' &&
                    ['Adaptive', 'Persistence', 'V1', 'V2']
                      .includes(r.Model)
                  ))} />
                )}
              </State>

              <p className="note">
                Retrospective benchmark; not a guarantee
                of future accuracy.
              </p>
            </section>

            <button className="primary"
              onClick={() => P('Prediction')}>
              Start a forecast
            </button>
          </>
        )}

        {page === 'Prediction' && (
          <>
            <p>
              {model === 'Adaptive'
                ? 'Adaptive uses seven days (672 observations).'
                : 'Original models use 24 hours (96 observations).'}
              {' '}Select an eligible historical launch in UTC.
            </p>

            {meta.data && (
              <section className="form">
                <Select
                  label="Satellite"
                  value={sat}
                  onChange={S}
                  options={meta.data.satellites}
                  disabled={busy}
                />

                {targetSelect}

                <Select
                  label="Model"
                  value={model}
                  onChange={K}
                  options={meta.data.models}
                  disabled={busy}
                />

                <Select
                  label="Horizon"
                  value={horizon}
                  onChange={H}
                  options={meta.data.horizons}
                  disabled={busy}
                />

                <Select
                  label={launches.loading
                    ? 'Loading launches...'
                    : 'Launch time (UTC)'}
                  value={chosen}
                  onChange={v => {
                    L(v);
                    R(null);
                  }}
                  options={dates}
                  disabled={busy || launches.loading}
                />

                <button
                  className="primary"
                  disabled={busy || launches.loading || !chosen}
                  onClick={predict}
                >
                  {busy ? 'Running...' : 'Generate prediction'}
                </button>

                {launches.error && (
                  <p className="error">{launches.error}</p>
                )}

                {!launches.loading && !dates.length && (
                  <p>No eligible launches.</p>
                )}
              </section>
            )}

            {result && (
              <>
                <section>
                  <h2>
                    {result.config.model} - {result.config.satellite}
                    {' - '}{names[result.config.target]}
                  </h2>

                  <p>
                    {utc(result.config.launch)} UTC -
                    {' '}{result.config.horizon}
                  </p>

                  <Metrics items={[
                    [fmt(result.rmse), 'Launch RMSE'],
                    [fmt(result.mae), 'Launch MAE'],
                    [`${result.matched}/${result.points.length}`,
                      'Actuals available'],
                    [`${latency?.toFixed(1)} ms`,
                      'Browser request time']
                  ]} />

                  <h2>Forecast detail</h2>

                  {result.config.model === 'Adaptive' && (
                    <Select
                      label="Prediction interval (%)"
                      value={level}
                      onChange={V}
                      options={['90', '95', 'off']}
                    />
                  )}

                  <Graph
                    rows={result.points}
                    adaptive={result.config.model === 'Adaptive'}
                    level={result.config.model === 'Adaptive'
                      ? level : '95'}
                  />

                  <p className="note">
                    {result.uncertainty?.status ||
                      'GP/GAN bands are uncalibrated where available.'}
                    {' '}Actuals are used only for comparison;
                    missing observations are not scored.
                  </p>
                </section>

                <section>
                  <h2>
                    Historical context -
                    {' '}{result.history.length} observations
                  </h2>

                  <Graph
                    rows={[...result.history, ...result.points]}
                    historyCount={result.history.length}
                    adaptive={result.config.model === 'Adaptive'}
                    level={result.config.model === 'Adaptive'
                      ? level : '95'}
                  />
                </section>

                <section>
                  <div className="between">
                    <h2>Forecast values (UTC)</h2>

                    <button className="primary"
                      onClick={download}>
                      Download CSV
                    </button>
                  </div>

                  <Table rows={result.points} />
                </section>
              </>
            )}
          </>
        )}

        {page === 'Model comparison' && (
          <section>
            <h2>Unified benchmark</h2>

            <div className="form">
              {targetSelect}
              {splitSelect}

              <Select
                label="Cumulative horizon"
                value={horizon}
                onChange={H}
                options={horizons}
              />

              <Select
                label="Metric"
                value={metric}
                onChange={J}
                options={['RMSE', 'MAE']}
              />
            </div>

            <State state={benchmark}>
              {data => (
                <>
                  <Bars
                    rows={data.filter(r => r.Horizon === horizon)}
                    metric={`${metric}_${target === 'Clock_error_ns' ? 'ns' : 'm'}`}
                  />

                  <Table rows={data.filter(
                    r => r.Horizon === horizon
                  )} />
                </>
              )}
            </State>

            <p className="note">
              Lower error is better. Common eligible
              evaluation windows; overlapping launches.
            </p>
          </section>
        )}

        {page === 'Uncertainty' && (
          <section>
            <h2>Empirical interval evaluation</h2>

            <div className="form">
              {targetSelect}
              {splitSelect}
            </div>

            <State state={uncertainty}>
              {data => (
                <>
                  <p>{data.status}</p>

                  <Table rows={data.results} />
                </>
              )}
            </State>

            <p className="note">
              Nominal levels are not guaranteed coverage.
              Pointwise intervals, not simultaneous
              trajectory bounds. Validation was reused
              for fusion fitting.
            </p>
          </section>
        )}

        {page === 'Evaluation' && (
          <State state={legacy}>
            {data => (
              <>
                {Object.entries(data).map(([k, rows]) => (
                  <section key={k}>
                    <h2>Legacy {k}</h2>
<p className="note">Historical evaluation protocol; not directly comparable with the final unified Adaptive benchmark.</p>
                    <Table rows={rows} />
                  </section>
                ))}
              </>
            )}
          </State>
        )}

        {page === 'System performance' && (
          <section>
            <h2>Local API verification</h2>

            <Metrics items={[
              [56, 'Functional cases passed'],
              [480, 'Timed requests'],
              ['36.81 ms', 'Adaptive mean latency']
            ]} />

            <p>
              Recorded local warm sequential benchmark:
              R09, 24-hour horizon, 20 requests per
              model-target combination. Not a live measurement.
            </p>

            <Table rows={[
              { Model: 'Transformer', Mean_ms: 17.652 },
              { Model: 'LSTM', Mean_ms: 18.814 },
              { Model: 'GRU', Mean_ms: 20.803 },
              { Model: 'GAN', Mean_ms: 23.653 },
              { Model: 'GP', Mean_ms: 24.290 },
              { Model: 'Adaptive', Mean_ms: 36.813 }
            ]} />

            <p className="note">
              Cold start, concurrent load and production
              network performance not measured.
            </p>
          </section>
        )}
      </main>
    </div>
  );
}

createRoot(document.getElementById('root')).render(<App />);
