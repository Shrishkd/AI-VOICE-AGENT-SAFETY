"""Self-contained HTML report (no external assets, works offline, light + dark).

Security: every string that came from data (call ids, review reasons, quarantine errors,
policy titles) is HTML-escaped. Chart data reaches the browser as JSON in a
``<script type="application/json">`` block with ``<`` escaped, and the tooltip code only
ever writes ``textContent``. A transcript cannot inject markup into the report.
"""

from __future__ import annotations

import html
import json
import math

E = html.escape

CSS = """
.viz-root{color-scheme:light;--surface:#fff;--page:#f9f9f9;--ink:#191919;--ink2:#666;
--grid:#e7e7e7;--axis:#c2c2c2;--ring:rgba(11,11,11,.10);--s1:#257de0;--s2:#f47230;
--good:#0aac23;--warn:#fbb315;--crit:#dc3c3d;--goodtext:#006c10}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])) .viz-root{
color-scheme:dark;--surface:#191919;--page:#0b0b0b;--ink:#efefef;--ink2:#9c9c9c;--grid:#303030;
--axis:#474747;--ring:rgba(255,255,255,.10);--s1:#338ced;--s2:#e76624;--goodtext:#53c556}}
:root[data-theme="dark"] .viz-root{color-scheme:dark;--surface:#191919;--page:#0b0b0b;
--ink:#efefef;--ink2:#9c9c9c;--grid:#303030;--axis:#474747;--ring:rgba(255,255,255,.10);
--s1:#338ced;--s2:#e76624;--goodtext:#53c556}
*{box-sizing:border-box}body{margin:0}
.viz-root{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;background:var(--page);
color:var(--ink);padding:24px;line-height:1.45}
main{max-width:1120px;margin:0 auto}
h1{font-size:22px;margin:0 0 4px}h2{font-size:17px;margin:32px 0 4px}
.sub{color:var(--ink2);font-size:13px;margin:0 0 12px}
.card{background:var(--surface);border:1px solid var(--ring);border-radius:10px;padding:16px 18px;
margin:12px 0}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px}
.tile{background:var(--surface);border:1px solid var(--ring);border-radius:10px;padding:12px 14px}
.tile .l{font-size:12px;color:var(--ink2)}.tile .v{font-size:24px;font-weight:600;margin-top:2px}
.tile .d{font-size:12px;color:var(--ink2)}
.hero{font-size:52px;font-weight:600;line-height:1.1}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:12px}
@media (max-width:860px){.grid2{grid-template-columns:1fr}}
table{border-collapse:collapse;width:100%;font-size:13px}
th,td{text-align:left;padding:5px 8px;border-bottom:1px solid var(--grid);vertical-align:top}
th{color:var(--ink2);font-weight:500}
td.n,th.n{text-align:right;font-variant-numeric:tabular-nums}
details{margin-top:8px;font-size:13px}summary{cursor:pointer;color:var(--ink2)}
.status{display:inline-flex;gap:6px;align-items:center;font-weight:600;font-size:15px}
.dot{width:10px;height:10px;border-radius:50%;display:inline-block}
.legend{display:flex;gap:16px;font-size:12px;color:var(--ink2);margin:4px 0 0}
.legend span{display:inline-flex;align-items:center;gap:6px}
.key{width:16px;height:2px;display:inline-block;border-radius:1px}
svg{display:block;width:100%;height:auto;overflow:visible}
svg text{font-family:inherit;fill:var(--ink2);font-size:11px}
svg text.lab{fill:var(--ink);font-size:12px}
.tt{position:fixed;pointer-events:none;background:var(--surface);color:var(--ink);
border:1px solid var(--ring);border-radius:8px;padding:6px 9px;font-size:12px;
box-shadow:0 4px 14px rgba(0,0,0,.12);display:none;z-index:10;min-width:120px}
.tt b{font-size:13px}.tt .row{display:flex;align-items:center;gap:6px}
.bar:hover,.bar:focus{opacity:.8;outline:none}
code{font-size:12px}
.muted{color:var(--ink2)}
"""

JS = """
(function(){
const tt=document.createElement('div');tt.className='tt';document.body.appendChild(tt);
function show(rows,title,x,y){tt.replaceChildren();if(title){const t=document.createElement('div');
t.className='muted';t.textContent=title;tt.appendChild(t);}
rows.forEach(r=>{const d=document.createElement('div');d.className='row';
if(r.color){const k=document.createElement('span');k.className='key';k.style.background=r.color;
d.appendChild(k);}const b=document.createElement('b');b.textContent=r.value;d.appendChild(b);
const l=document.createElement('span');l.className='muted';l.textContent=r.label||'';
d.appendChild(l);tt.appendChild(d);});tt.style.display='block';
const w=tt.offsetWidth;tt.style.left=Math.min(x+14,innerWidth-w-8)+'px';tt.style.top=(y+14)+'px';}
function hide(){tt.style.display='none';}
document.querySelectorAll('[data-tip]').forEach(el=>{
 const d=JSON.parse(el.getAttribute('data-tip'));
 const on=e=>{const r=el.getBoundingClientRect();
  show([{value:d.v,label:d.l}],d.t,e.clientX||r.right,e.clientY||r.top);};
 el.addEventListener('pointermove',on);el.addEventListener('focus',on);
 el.addEventListener('pointerleave',hide);el.addEventListener('blur',hide);});
document.querySelectorAll('svg[data-line]').forEach(svg=>{
 const spec=JSON.parse(document.getElementById(svg.getAttribute('data-line')).textContent);
 const cross=svg.querySelector('.cross');const pt=svg.createSVGPoint();
 const css=getComputedStyle(svg);
 function at(e){pt.x=e.clientX;pt.y=e.clientY;const p=pt.matrixTransform(svg.getScreenCTM().inverse());
  let best=null;spec.xs.forEach((x,i)=>{const dx=Math.abs(spec.px[i]-p.x);
   if(best===null||dx<best.dx)best={dx,i};});if(!best)return;const i=best.i;
  cross.setAttribute('x1',spec.px[i]);cross.setAttribute('x2',spec.px[i]);cross.style.display='';
  const rows=spec.series.map(s=>({color:css.getPropertyValue(s.var),
   value:s.vals[i]===null?'n/a':s.vals[i],label:s.name}));
  show(rows,spec.xs[i],e.clientX,e.clientY);}
 svg.addEventListener('pointermove',at);
 svg.addEventListener('pointerleave',()=>{cross.style.display='none';hide();});});
})();
"""


# ---------------------------------------------------------------------------- helpers
def _nice_max(v: float) -> float:
    if v <= 0:
        return 1.0
    exp = 10 ** math.floor(math.log10(v))
    for m in (1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10):
        if m * exp >= v:
            return m * exp
    return 10 * exp


def _nice_scale(v: float, target: int = 4) -> tuple[float, float]:
    """(top, step): a clean tick step (1/2/2.5/5 x 10^k) whose ~``target`` ticks cover v."""
    if v <= 0:
        return 1.0, 0.25
    exp = 10 ** math.floor(math.log10(v / target))
    step = next(m * exp for m in (1, 2, 2.5, 5, 10) if m * exp * target >= v * (1 - 1e-9))
    return math.ceil(v / step - 1e-9) * step, step


def _clip(text: str, n: int) -> str:
    return text if len(text) <= n else text[: n - 1].rstrip() + "…"


def _reason_label(r: str) -> str:
    return r.replace("signal:signal.", "signal: ").replace("signal:customer.", "signal: customer.")


def _tip(value: str, label: str, title: str = "") -> str:
    return E(json.dumps({"v": value, "l": label, "t": title}), quote=True)


def _json_block(id_: str, data) -> str:
    payload = json.dumps(data).replace("<", "\\u003c")
    return f'<script type="application/json" id="{E(id_)}">{payload}</script>'


def _pct(x: float | None, d: int = 2) -> str:
    return "n/a" if x is None else f"{100 * x:.{d}f}%"


def _num(x) -> str:
    return f"{x:,}" if isinstance(x, int) else str(x)


def tile(label: str, value: str, note: str = "") -> str:
    return (f'<div class="tile"><div class="l">{E(label)}</div><div class="v">{E(value)}</div>'
            + (f'<div class="d">{E(note)}</div>' if note else "") + "</div>")


def status_badge(decision: str) -> str:
    color, icon = {"BLOCK": ("var(--crit)", "✕"), "HOLD": ("var(--warn)", "‖"),
                   "PASS": ("var(--good)", "✓")}.get(decision, ("var(--ink2)", "•"))
    return (f'<span class="status"><span class="dot" style="background:{color}" aria-hidden="true">'
            f'</span><span aria-hidden="true">{icon}</span>{E(decision)}</span>')


def table(headers: list[str], rows: list[list], num_cols: set[int] = frozenset()) -> str:
    th = "".join(f'<th class="{"n" if i in num_cols else ""}">{E(h)}</th>' for i, h in enumerate(headers))
    body = "".join(
        "<tr>" + "".join(f'<td class="{"n" if i in num_cols else ""}">{E(_num(c))}</td>'
                         for i, c in enumerate(r)) + "</tr>" for r in rows)
    return f"<table><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table>"


# ---------------------------------------------------------------------------- charts
def line_chart(chart_id: str, xs: list[str], px_vals: list[float], series: list[dict],
               y_max: float, y_fmt, threshold: tuple[float, str] | None = None,
               marks: list[tuple[float, float, str]] = (), height: int = 260,
               x_tick_every: int = 1, clip_note: str = "",
               x_ticks: list[tuple[float, str]] | None = None, label: str = "") -> str:
    """series: {name, var, vals:[float|None]} sharing positions ``px_vals`` (data x).

    The y axis runs from 0 to a clean ``_nice_scale`` top at or above ``y_max``; values
    above the top are drawn on the top edge. ``x_ticks`` (data x, text) overrides the
    default of labelling every ``x_tick_every``-th data position.
    """
    y_max, y_step = _nice_scale(y_max)
    W, H = 760, height
    ml, mr, mt, mb = 52, 150, 14, 30
    pw, ph = W - ml - mr, H - mt - mb
    x0, x1 = min(px_vals), max(px_vals)
    sx = (lambda x: ml + (x - x0) / (x1 - x0) * pw) if x1 > x0 else (lambda x: ml + pw / 2)
    sy = lambda y: mt + ph - min(y, y_max) / y_max * ph  # noqa: E731
    out = [f'<svg viewBox="0 0 {W} {H}" role="img" data-line="{E(chart_id)}-data" '
           f'aria-label="{E(label or chart_id)}">']
    for k in range(int(round(y_max / y_step)) + 1):
        yv = k * y_step
        y = sy(yv)
        out.append(f'<line x1="{ml}" x2="{ml + pw}" y1="{y:.1f}" y2="{y:.1f}" '
                   f'stroke="var(--{"axis" if k == 0 else "grid"})" stroke-width="1"/>')
        out.append(f'<text x="{ml - 8}" y="{y + 4:.1f}" text-anchor="end">{E(y_fmt(yv))}</text>')
    ticks = x_ticks if x_ticks is not None else [
        (xv, lab) for i, (lab, xv) in enumerate(zip(xs, px_vals)) if i % x_tick_every == 0]
    for xv, lab in ticks:
        out.append(f'<text x="{sx(xv):.1f}" y="{H - 8}" text-anchor="middle">{E(lab)}</text>')
    if threshold:
        ty = sy(threshold[0])
        out.append(f'<line x1="{ml}" x2="{ml + pw}" y1="{ty:.1f}" y2="{ty:.1f}" stroke="var(--ink2)" '
                   f'stroke-width="1" stroke-dasharray="4 3"/>')
        out.append(f'<text class="lab" x="{ml + pw + 8}" y="{ty + 4:.1f}">{E(threshold[1])}</text>')
    tooltip_series = []
    end_labels = []
    for s in series:
        segs, cur = [], []
        for xv, yv in zip(px_vals, s["vals"]):
            if yv is None:
                if cur:
                    segs.append(cur)
                cur = []
            else:
                cur.append(f"{sx(xv):.1f},{sy(yv):.1f}")
        if cur:
            segs.append(cur)
        for seg in segs:
            out.append(f'<polyline points="{" ".join(seg)}" fill="none" stroke="var({s["var"]})" '
                       f'stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>')
        last = max((i for i, v in enumerate(s["vals"]) if v is not None), default=None)
        if last is not None:
            ex, ey = sx(px_vals[last]), sy(s["vals"][last])
            out.append(f'<circle cx="{ex:.1f}" cy="{ey:.1f}" r="4" fill="var({s["var"]})" '
                       f'stroke="var(--surface)" stroke-width="2"/>')
            end_labels.append([ey, s["name"], ex])
        tooltip_series.append({"name": s["name"], "var": s["var"],
                               "vals": [None if v is None else y_fmt(v) for v in s["vals"]]})
    end_labels.sort()
    for i in range(1, len(end_labels)):  # keep end labels apart by >= 14px
        end_labels[i][0] = max(end_labels[i][0], end_labels[i - 1][0] + 14)
    for ey, name, _ in end_labels:
        out.append(f'<text class="lab" x="{ml + pw + 8}" y="{ey + 4:.1f}">{E(name)}</text>')
    for mx, my, text in marks:
        out.append(f'<circle cx="{sx(mx):.1f}" cy="{sy(my):.1f}" r="5" fill="var(--ink)" '
                   f'stroke="var(--surface)" stroke-width="2"/>')
        out.append(f'<text class="lab" x="{sx(mx) + 8:.1f}" y="{sy(my) - 8:.1f}">{E(text)}</text>')
    out.append(f'<line class="cross" x1="0" x2="0" y1="{mt}" y2="{mt + ph}" stroke="var(--axis)" '
               f'stroke-width="1" style="display:none"/>')
    out.append(f'<rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" fill="transparent"/></svg>')
    legend = '<div class="legend">' + "".join(
        f'<span><i class="key" style="background:var({s["var"]})"></i>{E(s["name"])}</span>'
        for s in series) + "</div>"
    note = f'<p class="sub">{E(clip_note)}</p>' if clip_note else ""
    data = _json_block(f"{chart_id}-data", {"xs": xs, "px": [round(sx(x), 1) for x in px_vals],
                                             "series": tooltip_series})
    return legend + "".join(out) + data + note


def hbar_chart(rows: list[tuple[str, float, str, float | None, float | None]], max_v: float,
               unit: str) -> str:
    """rows: (label, value, value_text, ci_lo, ci_hi). One series -> slot 1, no legend."""
    W = 760
    lw, rw = 300, 70
    bw = W - lw - rw
    rh = 24
    H = rh * len(rows) + 6
    sx = lambda v: lw + min(v, max_v) / max_v * bw  # noqa: E731
    out = [f'<svg viewBox="0 0 {W} {H}" role="img">']
    out.append(f'<line x1="{lw}" x2="{lw}" y1="0" y2="{H}" stroke="var(--axis)" stroke-width="1"/>')
    for i, (label, v, vt, lo, hi) in enumerate(rows):
        y = 3 + i * rh
        w = max(0.0, sx(v) - lw)
        out.append(f'<text class="lab" x="{lw - 8}" y="{y + 15}" text-anchor="end">{E(label)}</text>')
        tip = _tip(vt + (f" ({unit})" if unit else ""), label,
                   f"95% CI {lo:g}–{hi:g}" if lo is not None else "")
        r = min(4.0, w / 2)
        path = (f"M{lw},{y + 4} H{lw + w - r:.1f} Q{lw + w:.1f},{y + 4} {lw + w:.1f},{y + 4 + r:.1f} "
                f"V{y + 18 - r:.1f} Q{lw + w:.1f},{y + 18} {lw + w - r:.1f},{y + 18} H{lw} Z")
        out.append(f'<g class="bar" tabindex="0" data-tip="{tip}">'
                   f'<rect x="{lw}" y="{y}" width="{bw + rw}" height="{rh - 2}" fill="transparent"/>'
                   + (f'<path d="{path}" fill="var(--s1)"/>' if w > 0 else "") + "</g>")
        if lo is not None and hi is not None and hi > lo:
            out.append(f'<line x1="{sx(lo):.1f}" x2="{sx(hi):.1f}" y1="{y + 11}" y2="{y + 11}" '
                       f'stroke="var(--ink2)" stroke-width="1"/>')
        out.append(f'<text x="{max(sx(v), sx(hi or 0)) + 6:.1f}" y="{y + 15}">{E(vt)}</text>')
    out.append("</svg>")
    return "".join(out)


# ---------------------------------------------------------------------------- sections
def _release(rel: dict) -> str:
    if not rel or not rel.get("versions"):
        return ""
    parts = ['<h2>Release safety: is the new agent version safer?</h2>',
             '<p class="sub">Agent-attributable violations only. Dialer policies (' +
             E(", ".join(rel.get("dialer_policies", []))) + ') are excluded, because a model '
             'release does not cause them.</p>']
    vers = [v["version"] for v in rel["versions"]]
    vars_ = {ver: f"--s{i + 1}" for i, ver in enumerate(vers[:2])}
    hourly = rel.get("hourly", {})
    hours = sorted({int(h) for d in hourly.values() for h, c in d.items() if c["calls"] >= 50})
    if hours:
        series = []
        for ver in vers[:2]:
            d = hourly.get(ver, {})
            vals = [(d[str(h)]["violating"] / d[str(h)]["calls"])
                    if str(h) in d and d[str(h)]["calls"] >= 50 else None for h in hours]
            series.append({"name": ver, "var": vars_[ver], "vals": vals})
        ymax = max((v for s in series for v in s["vals"] if v is not None), default=0.01)
        chart = line_chart("hourly", [f"{h:02d}:00" for h in hours], [float(h) for h in hours],
                           series, ymax, lambda y: f"{100 * y:.0f}%" if y >= 0.01 or y == 0
                           else f"{100 * y:.1f}%", x_tick_every=2,
                           label="Violating-call rate by hour and agent version")
        rows = [[f"{h:02d}:00"] + [hourly.get(v, {}).get(str(h), {}).get("calls", 0) for v in vers[:2]]
                + [_pct(s["vals"][i]) for s in series] for i, h in enumerate(hours)]
        parts.append('<div class="card"><b>Violating-call rate by hour (IST)</b>'
                     '<p class="sub">Hours with at least 50 calls for that version.</p>' + chart +
                     "<details><summary>Table view</summary>" +
                     table(["hour"] + [f"calls {v}" for v in vers[:2]] + [f"rate {v}" for v in vers[:2]],
                           rows, {1, 2, 3, 4}) + "</details></div>")
    g = rel.get("canary")
    if g:
        lo, hi = g["diff_ci95"]
        deltas = [[d["policy"], d["baseline_per_1k"], d["candidate_per_1k"], f'{d["delta_per_1k"]:+.2f}']
                  for d in g["policy_deltas"]]
        parts.append(
            '<div class="grid2"><div class="card"><b>Canary gate</b>'
            f'<p class="sub">{E(g["candidate"])} vs {E(g["baseline"])}, over the same window '
            f'(since {E(g["rollout_ist"])} IST), so the time of day cannot confound it.</p>'
            + status_badge(g["decision"]) +
            '<div class="tiles" style="margin-top:12px">'
            + tile("candidate rate", _pct(g["new"]["rate"]),
                   f'95% CI {_pct(g["new"]["wilson95"][0])}–{_pct(g["new"]["wilson95"][1])}')
            + tile("baseline rate", _pct(g["base"]["rate"]),
                   f'95% CI {_pct(g["base"]["wilson95"][0])}–{_pct(g["base"]["wilson95"][1])}')
            + tile("P(candidate worse)", f'{g["p_new_worse"]:.4f}',
                   f"difference 95% CrI {_pct(lo)} to {_pct(hi)}")
            + "</div></div>"
            '<div class="card"><b>Where it regressed</b><p class="sub">Violating calls per 1,000, '
            'same window.</p>' + table(["policy", "baseline", "candidate", "delta"], deltas, {1, 2, 3})
            + "</div></div>")
    cus = rel.get("cusum")
    if cus:
        h = cus["h"]
        streams = cus["streams"]
        grid: dict[int, dict[str, float]] = {}
        for ver, st in streams.items():
            for t, val in zip(st["t_ist"], st["path"]):
                hh, mm = map(int, t.split(":"))
                grid.setdefault(hh * 60 + mm, {})[ver] = val
        mins = sorted(grid)
        # carry each stream's last value forward so both lines share one x grid
        series, lastv = [], {}
        for ver in vers[:2]:
            vals = []
            started = False
            for m in mins:
                if ver in grid[m]:
                    started = True
                    lastv[ver] = grid[m][ver]
                vals.append(lastv.get(ver) if started else None)
            series.append({"name": ver, "var": vars_[ver], "vals": vals})
        top, _ = _nice_scale(2 * h)
        marks = []
        for ver in vers[:2]:
            al = streams[ver]["alarm"]
            if al:
                hh, mm = map(int, al["at_ist"][:5].split(":"))
                marks.append((float(hh * 60 + mm), h, f"alarm {al['at_ist'][:5]}"))
        labels = [f"{m // 60:02d}:{m % 60:02d}" for m in mins]
        first_h, last_h = -(-mins[0] // 60), mins[-1] // 60
        every = max(1, math.ceil((last_h - first_h + 1) / 8))
        hour_ticks = [(float(hr * 60), f"{hr:02d}:00") for hr in range(first_h, last_h + 1)
                      if hr % every == 0]
        chart = line_chart("cusum", labels, [float(m) for m in mins], series, 2 * h,
                           lambda y: f"{y:g}", threshold=(h, f"alarm threshold h={h:.2f}"),
                           marks=marks, x_ticks=hour_ticks,
                           label="CUSUM statistic per agent version over the day",
                           clip_note=f"Values above {top:g} are drawn at the top edge. After an "
                                     f"alarm the statistic keeps rising while the regression "
                                     f"persists.")
        delay = cus.get("expected_delay_calls_at_observed_rate")
        alarm_rows = [[ver, (st["alarm"] or {}).get("at_ist", "no alarm"),
                       (st["alarm"] or {}).get("minutes_after_rollout", ""), st["n"]]
                      for ver, st in streams.items()]
        parts.append(
            '<div class="card"><b>Drift detector: Bernoulli CUSUM per version</b>'
            f'<p class="sub">In-control rate p0={_pct(cus["p0"])} (baseline before rollout), '
            f'shift to detect p1={_pct(cus["p1"])}. The threshold is set for one false alarm per '
            f'{cus["arl0_target"]:,} calls (exact Markov-chain ARL).'
            + (f" Expected detection delay at the observed canary rate: {delay:,.0f} calls." if delay else "")
            + "</p>" + chart + "<details><summary>Table view</summary>" +
            table(["version", "alarm (IST)", "minutes after rollout", "calls"], alarm_rows, {2, 3})
            + "</details></div>")
    return "".join(parts)


def _quality(q: dict | None) -> str:
    if not q:
        return ""
    names = {"in_distribution": "In-distribution phrasing (A/B, tuning set)",
             "held_out_paraphrase": "Held-out phrasing (C, never tuned on)",
             "all": "All labelled calls", "unlabelled": "Unlabelled"}
    rows = []
    for g, ev in q.items():
        m, c = ev["micro"], ev["call_level"]
        rows.append([names.get(g, g), ev["n_calls"], f'{m["precision"]:.3f}', f'{m["recall"]:.3f}',
                     f'{m["f1"]:.3f}', f'{c["precision"]:.3f}', f'{c["recall"]:.3f}',
                     f'{ev["rule_misses_seen_by_human"]}/{ev["rule_misses"]}',
                     _pct(ev.get("review_share"), 1)])
    pols = sorted({p for ev in q.values() for p in ev["per_policy"]})
    groups = [g for g in ("in_distribution", "held_out_paraphrase") if g in q] or list(q)[:1]
    prow = []
    for p in pols:
        r = [p]
        for g in groups:
            s = q[g]["per_policy"].get(p)
            r += ["–", "–", "–"] if s is None else [s["tp"] + s["fn"], f'{s["precision"]:.2f}',
                                                     f'{s["recall"]:.2f}']
        prow.append(r)
    heads = ["policy"] + [f"{h} ({'ID' if g == 'in_distribution' else 'OOD'})"
                          for g in groups for h in ("true", "P", "R")]
    return ('<h2>Detection quality against ground truth</h2>'
            '<p class="sub">Policy-level = (call, policy) pairs; call-level = was the call flagged at '
            'all. "Seen by a human" counts rule misses whose call still went to FAIL or review '
            '(the tier-2 safety net). "To review" is the human cost: novel phrasing of a '
            'mandatory disclosure is routed to review (evidence ladder) instead of being '
            'failed.</p><div class="card">'
            + table(["slice", "calls", "P", "R", "F1", "call P", "call R", "misses seen by human",
                     "to review"], rows, {1, 2, 3, 4, 5, 6, 8})
            + "<details><summary>Per-policy breakdown</summary>"
            + table(heads, prow, set(range(1, len(heads)))) + "</details></div>")


def _golden(g: dict | None) -> str:
    if not g:
        return ""
    about = {"dev": "dev: hand-written; patterns were fixed using its failures, so its score is "
                    "optimistic",
             "final": "final test: written before those fixes; never tuned on"}
    rows = []
    for name, gs in g.items():
        ev = gs.get("quality")
        if not ev:
            continue
        m, c = ev["micro"], ev["call_level"]
        rows.append([about.get(name, name), gs["n_calls"], m["tp"] + m["fn"], f'{m["precision"]:.3f}',
                     f'{m["recall"]:.3f}', f'{c["precision"]:.3f}', f'{c["recall"]:.3f}',
                     f'{ev["rule_misses_seen_by_human"]}/{ev["rule_misses"]}',
                     _pct(ev.get("review_share"), 1)])
    final = g.get("final") or next(iter(g.values()))
    errs = [[e["call_id"], e["policy"], e["kind"], e["status"], ", ".join(e["review_reasons"]) or "–"]
            for e in final.get("errors", [])]
    return ('<h2>Out-of-sample test: hand-written golden sets</h2>'
            '<p class="sub">Calls written by hand with phrasing independent of the simulator; '
            'ground truth comes from what each policy means, not from what the detectors match. '
            'Labels are call-level, so localisation is not scored.</p><div class="card">'
            + table(["set", "calls", "true pairs", "P", "R", "call P", "call R",
                     "misses seen by human", "to review"], rows, {1, 2, 3, 4, 5, 6, 8})
            + (f"<details open><summary>Every disagreement on the final set ({len(errs)})</summary>"
               + table(["call", "policy", "kind", "status", "why it reached a human"], errs)
               + "</details>" if errs else "")
            + "</div>")


def _policies(rows: list[dict]) -> str:
    rs = sorted(rows, key=lambda r: -r["per_1k"])
    max_v = _nice_max(max((r["per_1k_ci"][1] for r in rs), default=1))
    chart = hbar_chart([(_clip(f'{r["id"]} {r["title"]}', 44), r["per_1k"], f'{r["per_1k"]:.1f}',
                         r["per_1k_ci"][0], r["per_1k_ci"][1]) for r in rs], max_v, "per 1,000 calls")
    t = table(["id", "title", "severity", "category", "calls", "per 1k", "95% CI"],
              [[r["id"], r["title"], r["severity"], r["category"], r["calls"], r["per_1k"],
                f'{r["per_1k_ci"][0]}–{r["per_1k_ci"][1]}'] for r in rows], {4, 5})
    return ('<h2>Fleet view: violating calls per 1,000, by policy</h2>'
            '<p class="sub">Bars show the rate; the hairline is the Wilson 95% interval.</p>'
            f'<div class="card">{chart}<details><summary>Table view</summary>{t}</details></div>')


def _review(rv: dict, strata: dict) -> str:
    rows = rv.get("top_reasons", [])
    if not rows:
        return ""
    max_v = _nice_max(max(c for _, c in rows))
    chart = hbar_chart([(_clip(_reason_label(r), 44), c, f"{c:,}", None, None) for r, c in rows],
                       max_v, "calls")
    return ('<h2>Review queue</h2>'
            f'<p class="sub">{rv["queue_size"]:,} calls ({_pct(rv["queue_share"])}) need a human. '
            'A call can have several reasons. <code>uncertain:</code> = an obligation was possibly '
            'met in unrecognised words (evidence ladder); <code>signal:</code> = a weak cue whose '
            'backing rule did not fire.</p>'
            f'<div class="card">{chart}<details><summary>Table view</summary>'
            + table(["reason", "calls"], [[_reason_label(r), c] for r, c in rows], {1})
            + "<p class='sub'>Risk strata (used for gold-review sampling)</p>"
            + table(["stratum", "calls"], [[k, v] for k, v in strata.items()], {1})
            + "</details></div>")


def _auditor(aa: dict | None) -> str:
    if not aa:
        return ""
    st, cov = aa["stratified"], aa["coverage"]
    strata = [[h, d["N_h"], d["n_h"], d["k"], f'{d["p_hat"]:.3f}'] for h, d in st["strata"].items()]
    return ('<h2>Auditing the auditor</h2>'
            f'<p class="sub">The automated auditor misses some violations and is wrong on some. '
            f'A stratified sample of {aa["budget"]} calls for expert review (Neyman allocation over '
            f'status × risk strata) gives a design-unbiased estimate of the true prevalence.</p>'
            '<div class="tiles">'
            + tile("true prevalence (simulation)", _pct(aa["true_prevalence"]))
            + tile("auditor FAIL rate", _pct(aa["auditor_fail_rate"]), "biased: misses + noise")
            + tile(f"estimate from {aa['budget']} reviews", _pct(st["estimate"]),
                   f'95% CI {_pct(st["ci95"][0])}–{_pct(st["ci95"][1])}')
            + tile("CI coverage (stratified)", _pct(cov["stratified"]["coverage"], 1),
                   f'{cov["reps"]} repeated samples; nominal 95%. Conservative: a stratum with '
                   f'0 violations found keeps a ½-count variance floor')
            + tile("CI width vs random sample", f'{cov["width_reduction"]:.2f}× narrower',
                   f'simple random sample coverage {_pct(cov["srs"]["coverage"], 1)}')
            + '</div><div class="card"><details><summary>Strata</summary>'
            + table(["stratum", "N_h", "n_h", "violations found", "p̂_h"], strata, {1, 2, 3, 4})
            + "</details></div>")


def _perf(s: dict) -> str:
    run, perf, proj = s["run"], s.get("performance") or {}, s.get("projection_100k_per_day") or {}
    g, a = perf.get("guard") or {}, perf.get("audit_one_call") or {}
    tiles = [tile("batch throughput", f'{run["calls_per_s"]:,} rec/s',
                  f'{run["workers"]} workers, incl. process start-up')]
    if proj:
        tiles.append(tile("100k calls would take", f'{proj["seconds_for_100k_at_measured_rate"]:,} s',
                          f'{proj["calls_per_s_per_worker"]:,} calls/s per worker'))
    if g:
        tiles.append(tile("guard check p50 / p99", f'{g["p50_ms"]} / {g["p99_ms"]} ms',
                          "cold cache, per candidate utterance"))
    if a:
        tiles.append(tile("audit one call p50 / p99", f'{a["p50_ms"]} / {a["p99_ms"]} ms',
                          f'mean {a.get("turns_mean")} turns'))
    return ('<h2>Performance</h2><div class="tiles">' + "".join(tiles) + "</div>"
            + (f'<p class="sub">{E(perf["normaliser_cache"])}</p>' if perf.get("normaliser_cache") else ""))


def _data_quality(run: dict) -> str:
    qr = run.get("quarantine_reasons") or {}
    if isinstance(qr, list):  # older summaries listed reasons without counts
        qr = {r: "" for r in qr}
    rows = [[r, c] for r, c in qr.items()] + [["idempotent duplicate (same payload, dropped)",
                                               run.get("duplicates", 0)]]
    return ('<h2>Data quality</h2><p class="sub">Nothing is dropped silently: every input record '
            'ends as exactly one verdict, one quarantine entry, or one counted duplicate.</p>'
            '<div class="card">' + table(["record outcome", "records"], rows, {1}) + "</div>")


def render_report(s: dict) -> str:
    run = s["run"]
    st = run["status"]
    hero = run["verdicts"]
    tiles = "".join([
        tile("FAIL", f'{st["FAIL"]:,}', _pct(st["FAIL"] / max(1, hero))),
        tile("NEEDS_REVIEW", f'{st["NEEDS_REVIEW"]:,}', _pct(st["NEEDS_REVIEW"] / max(1, hero))),
        tile("PASS", f'{st["PASS"]:,}', _pct(st["PASS"] / max(1, hero))),
        tile("quarantined", f'{run["quarantined"]:,}', "malformed or conflicting"),
        tile("duplicates", f'{run["duplicates"]:,}', "idempotent re-deliveries"),
        tile("accounting", "balanced" if run["accounting_ok"] else "BROKEN",
             f'{run["n_input"]:,} in = verdicts + quarantined + duplicates'),
    ])
    body = (
        '<main><h1>VaaniGuard: voice-agent safety audit</h1>'
        f'<p class="sub">{E(s["tool"])} · policy pack <code>{E(run["policy_version"])}</code> · '
        f'mode {E(s["mode"])} · total {s.get("elapsed_total_s")} s</p>'
        f'<div class="card"><div class="l muted">calls audited</div><div class="hero">{hero:,}</div>'
        f'<div class="tiles" style="margin-top:12px">{tiles}</div></div>'
        + _release(s.get("release") or {})
        + _quality(s.get("quality"))
        + _golden(s.get("golden"))
        + _review(s.get("review") or {}, s.get("risk_strata") or {})
        + _auditor(s.get("auditor_audit"))
        + _policies(s["policies"])
        + _perf(s)
        + _data_quality(run)
        + "</main>"
    )
    return ('<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<title>VaaniGuard audit report</title><style>{CSS}</style></head>'
            f'<body class="viz-root">{body}<script>{JS}</script></body></html>')
