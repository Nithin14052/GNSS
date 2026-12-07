from pathlib import Path

root = Path.cwd() / "web" / "src"
p = root / "main.jsx"
c = root / "style.css"

s = p.read_text(encoding="utf-8-sig")
css = c.read_text(encoding="utf-8-sig")

assert (root / "main_verified.jsx").exists()
assert (root / "style_verified.css").exists()

if "function displayCell(" in s:
    raise SystemExit("Patch already applied.")

def replace(old, new):
    global s
    if s.count(old) != 1:
        raise SystemExit("Unexpected source: " + old[:80])
    s = s.replace(old, new, 1)

helper = """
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
"""

replace("function Table(", helper + "\nfunction Table(")

a = s.index("function Table(")
b = s.index("function Metrics(", a)
t = s[a:b]

if ">{k}</th>" not in t or "{fmt(r[k])}" not in t:
    raise SystemExit("Unexpected Table implementation. No files changed.")

t = t.replace(">{k}</th>", ">{displayHeader(k)}</th>")
t = t.replace("{fmt(r[k])}", "{displayCell(k,r[k])}")
s = s[:a] + t + s[b:]

replace(
    '<div className="status">',
    """<div className={`status ${health.data?.status === 'ok' ? 'online' : health.error ? 'offline' : 'connecting'}`}>"""
)

replace(
    "rows={data.filter(r =>\n                    r.Horizon",
    "rows={benchmarkSummary(data.filter(r =>\n                    r.Horizon"
)

replace(
    ".includes(r.Model)\n                  )} />",
    ".includes(r.Model)\n                  ))} />"
)

replace(
    "rows={data.results.map(r => ({\n                    ...r,\n                    PICP_percent: r.PICP * 100\n                  }))}",
    "rows={data.results}"
)

replace(
    "<h2>Legacy {k}</h2>",
    '<h2>Legacy {k}</h2>\n<p className="note">Historical evaluation protocol; not directly comparable with the final unified Adaptive benchmark.</p>'
)

css += """
.status.offline {
    background: #391d2a;
    border-color: #743849;
    color: #ffc2cc;
}
.status.connecting {
    background: #243246;
    border-color: #475569;
    color: #cbd5e1;
}
"""

p.write_text(s, encoding="utf-8")
c.write_text(css, encoding="utf-8")

print("Frontend polish applied successfully.")
