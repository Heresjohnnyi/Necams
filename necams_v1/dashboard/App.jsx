import { useState, useEffect, useRef, useCallback } from "react";

// ─── COLOR PALETTE & DESIGN TOKENS ───────────────────────────────────────────
const THEME = {
  bg:         "#070B14",
  bgPanel:    "#0D1525",
  bgCard:     "#111B2E",
  bgInput:    "#0A1020",
  border:     "#1E2D45",
  borderHigh: "#2A4070",
  teal:       "#00C9C8",
  tealDim:    "#007E7D",
  tealGlow:   "rgba(0,201,200,0.15)",
  amber:      "#F59E0B",
  amberGlow:  "rgba(245,158,11,0.15)",
  red:        "#EF4444",
  redGlow:    "rgba(239,68,68,0.15)",
  green:      "#22C55E",
  greenGlow:  "rgba(34,197,94,0.15)",
  textPrimary:"#E2EBF5",
  textSecond: "#6B8299",
  textDim:    "#3D5268",
  fontMono:   "'IBM Plex Mono', 'Courier New', monospace",
  fontSans:   "'DM Sans', 'Segoe UI', sans-serif",
};

// ─── DEMO DATA ────────────────────────────────────────────────────────────────
const DEMO_BIOMARKERS = {
  anti_dsdna: 142, complement_c3: 48, complement_c4: 9,
  crp: 38, esr: 72, platelet_count: 128, proteinuria: 1420,
};

const CAUSAL_NODES = [
  { id: "Anti_dsDNA",        x: 80,  y: 150, type: "biomarker",  value: "142 IU/mL",  status: "high"   },
  { id: "Complement_C3",     x: 280, y: 80,  type: "biomarker",  value: "48 mg/dL",   status: "low"    },
  { id: "Complement_C4",     x: 280, y: 220, type: "biomarker",  value: "9 mg/dL",    status: "low"    },
  { id: "Immune_Activation", x: 460, y: 150, type: "state",      value: "Active",     status: "high"   },
  { id: "CRP",               x: 620, y: 80,  type: "biomarker",  value: "38 mg/L",    status: "high"   },
  { id: "ESR",               x: 620, y: 150, type: "biomarker",  value: "72 mm/hr",   status: "high"   },
  { id: "Proteinuria",       x: 620, y: 220, type: "biomarker",  value: "1420 mg/24h",status: "high"   },
  { id: "SLE_Flare",         x: 800, y: 150, type: "outcome",    value: "82% Risk",   status: "flare"  },
];

const CAUSAL_EDGES = [
  { from: "Anti_dsDNA",        to: "Complement_C3",     mechanism: "Immune complex formation activates classical complement pathway, consuming C3." },
  { from: "Anti_dsDNA",        to: "Complement_C4",     mechanism: "Classical pathway activation consumes C4." },
  { from: "Complement_C3",     to: "Immune_Activation", mechanism: "Low C3 reflects ongoing complement consumption and amplifies inflammatory cascade." },
  { from: "Complement_C4",     to: "Immune_Activation", mechanism: "C4 depletion is a surrogate for immune-complex mediated inflammation." },
  { from: "Immune_Activation", to: "CRP",               mechanism: "Systemic inflammation elevates hepatic CRP synthesis." },
  { from: "Immune_Activation", to: "ESR",               mechanism: "Elevated fibrinogen from acute-phase response raises ESR." },
  { from: "Immune_Activation", to: "Proteinuria",       mechanism: "Immune complex deposition in glomeruli drives lupus nephritis." },
  { from: "Immune_Activation", to: "SLE_Flare",         mechanism: "Systemic immune dysregulation is the proximal cause of clinical SLE flare." },
  { from: "CRP",               to: "SLE_Flare",         mechanism: "CRP elevation is a biomarker of active inflammation." },
  { from: "Proteinuria",       to: "SLE_Flare",         mechanism: "Worsening proteinuria indicates renal involvement and active flare." },
  { from: "Anti_dsDNA",        to: "SLE_Flare",         mechanism: "Rising anti-dsDNA titre is strongly predictive of imminent flare." },
];

const SHAP_DATA = [
  { feature: "Anti-dsDNA",       value: 0.31, raw: "142 IU/mL" },
  { feature: "Proteinuria",       value: 0.22, raw: "1420 mg/24h" },
  { feature: "Complement C3",    value: -0.19, raw: "48 mg/dL" },
  { feature: "CRP",              value: 0.14, raw: "38 mg/L" },
  { feature: "ESR",              value: 0.09, raw: "72 mm/hr" },
  { feature: "Platelet Count",   value: -0.07, raw: "128 ×10⁹/L" },
  { feature: "Complement C4",    value: -0.06, raw: "9 mg/dL" },
];

const TRAJECTORY_DATA = [
  { visit: "V1 Jan", prob: 0.12, adsdna: 8,   c3: 118 },
  { visit: "V2 Feb", prob: 0.18, adsdna: 14,  c3: 105 },
  { visit: "V3 Mar", prob: 0.24, adsdna: 28,  c3: 91  },
  { visit: "V4 Apr", prob: 0.39, adsdna: 55,  c3: 76  },
  { visit: "V5 May", prob: 0.61, adsdna: 98,  c3: 61  },
  { visit: "V6 Jun", prob: 0.82, adsdna: 142, c3: 48  },
];

const CHAT_DEMO = [
  { role: "assistant", content: "NECAMS clinical assistant online. I can help you interpret biomarker data, explain causal pathways, or simulate treatment interventions. What would you like to know about this patient?" },
];

// ─── UTILITY COMPONENTS ──────────────────────────────────────────────────────

const css = Object.fromEntries(
  Object.entries({
    root: { fontFamily: THEME.fontSans, background: THEME.bg, minHeight: "100vh", color: THEME.textPrimary, overflow: "hidden" },
    scanline: { position: "fixed", inset: 0, backgroundImage: "repeating-linear-gradient(0deg, transparent, transparent 2px, rgba(0,201,200,0.015) 2px, rgba(0,201,200,0.015) 4px)", pointerEvents: "none", zIndex: 0 },
    layout: { display: "flex", height: "100vh", position: "relative", zIndex: 1 },
    sidebar: { width: 220, background: THEME.bgPanel, borderRight: `1px solid ${THEME.border}`, display: "flex", flexDirection: "column", padding: "20px 0", flexShrink: 0 },
    main: { flex: 1, overflow: "auto", padding: 24, display: "flex", flexDirection: "column", gap: 20 },
    header: { display: "flex", alignItems: "center", gap: 16, padding: "0 20px 20px", borderBottom: `1px solid ${THEME.border}` },
    logo: { display: "flex", flexDirection: "column" },
    logoName: { fontSize: 15, fontWeight: 700, letterSpacing: "0.15em", color: THEME.teal, fontFamily: THEME.fontMono },
    logoSub: { fontSize: 9, color: THEME.textSecond, letterSpacing: "0.08em", marginTop: 2 },
    navItem: { display: "flex", alignItems: "center", gap: 10, padding: "10px 20px", cursor: "pointer", fontSize: 12, letterSpacing: "0.05em", fontFamily: THEME.fontMono, transition: "all 0.15s", color: THEME.textSecond },
    navItemActive: { color: THEME.teal, background: THEME.tealGlow, borderLeft: `2px solid ${THEME.teal}` },
    pageTitle: { fontSize: 11, fontFamily: THEME.fontMono, letterSpacing: "0.12em", color: THEME.textSecond, textTransform: "uppercase", marginBottom: 16 },
    grid2: { display: "grid", gridTemplateColumns: "1fr 1fr", gap: 16 },
    grid3: { display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: 16 },
    card: { background: THEME.bgCard, border: `1px solid ${THEME.border}`, borderRadius: 8, padding: 20 },
    cardTitle: { fontSize: 10, fontFamily: THEME.fontMono, letterSpacing: "0.12em", color: THEME.textSecond, marginBottom: 14, textTransform: "uppercase" },
    statBig: { fontSize: 36, fontWeight: 700, fontFamily: THEME.fontMono, letterSpacing: "-0.02em" },
    badge: { display: "inline-flex", alignItems: "center", gap: 4, padding: "3px 8px", borderRadius: 4, fontSize: 10, fontFamily: THEME.fontMono, letterSpacing: "0.08em", fontWeight: 600 },
    input: { background: THEME.bgInput, border: `1px solid ${THEME.border}`, borderRadius: 6, padding: "8px 12px", color: THEME.textPrimary, fontSize: 12, fontFamily: THEME.fontMono, width: "100%", outline: "none", boxSizing: "border-box" },
    btn: { padding: "9px 18px", borderRadius: 6, fontSize: 11, fontFamily: THEME.fontMono, letterSpacing: "0.08em", cursor: "pointer", border: "none", fontWeight: 600, transition: "all 0.15s" },
    btnPrimary: { background: THEME.teal, color: "#000" },
    btnSecondary: { background: "transparent", color: THEME.teal, border: `1px solid ${THEME.tealDim}` },
    label: { fontSize: 10, color: THEME.textSecond, fontFamily: THEME.fontMono, letterSpacing: "0.08em", marginBottom: 4, textTransform: "uppercase", display: "block" },
    tag: { fontSize: 9, fontFamily: THEME.fontMono, letterSpacing: "0.1em", padding: "2px 6px", borderRadius: 3, background: THEME.border, color: THEME.textSecond },
    divider: { borderColor: THEME.border, borderTop: "none", margin: "16px 0" },
    chatMsg: { padding: "10px 14px", borderRadius: 8, fontSize: 12, lineHeight: 1.6, maxWidth: "85%" },
    riskGauge: { position: "relative", display: "flex", flexDirection: "column", alignItems: "center", justifyContent: "center", padding: 24 },
  }).map(([k,v]) => [k, v])
);

// ─── MINI COMPONENTS ─────────────────────────────────────────────────────────

const Dot = ({ color, pulse }) => (
  <div style={{ width: 8, height: 8, borderRadius: "50%", background: color,
    boxShadow: pulse ? `0 0 8px ${color}` : "none",
    animation: pulse ? "pulse 1.5s ease infinite" : "none" }} />
);

const StatCard = ({ title, value, unit, status, subtitle, icon }) => {
  const colors = { high: THEME.red, low: THEME.amber, normal: THEME.green, flare: THEME.red, info: THEME.teal };
  const c = colors[status] || THEME.textPrimary;
  return (
    <div style={{ ...css.card, position: "relative", overflow: "hidden" }}>
      <div style={{ position: "absolute", top: 0, left: 0, right: 0, height: 2, background: c, opacity: 0.6 }} />
      <div style={{ fontSize: 9, fontFamily: THEME.fontMono, color: THEME.textSecond, letterSpacing: "0.1em", textTransform: "uppercase", marginBottom: 8 }}>{title}</div>
      <div style={{ display: "flex", alignItems: "baseline", gap: 6 }}>
        <div style={{ fontSize: 28, fontWeight: 700, fontFamily: THEME.fontMono, color: c }}>{value}</div>
        {unit && <div style={{ fontSize: 11, color: THEME.textSecond, fontFamily: THEME.fontMono }}>{unit}</div>}
      </div>
      {subtitle && <div style={{ fontSize: 10, color: THEME.textSecond, marginTop: 4 }}>{subtitle}</div>}
    </div>
  );
};

// ─── RISK GAUGE ───────────────────────────────────────────────────────────────

const RiskGauge = ({ probability }) => {
  const pct = probability * 100;
  const angle = -140 + (pct / 100) * 280;
  const color = probability >= 0.65 ? THEME.red : probability >= 0.35 ? THEME.amber : THEME.green;
  const label = probability >= 0.65 ? "HIGH RISK" : probability >= 0.35 ? "MODERATE" : "LOW RISK";
  const r = 80, cx = 100, cy = 100;
  const toRad = (deg) => (deg * Math.PI) / 180;
  const arcPath = (startDeg, endDeg, r) => {
    const s = { x: cx + r * Math.cos(toRad(startDeg)), y: cy + r * Math.sin(toRad(startDeg)) };
    const e = { x: cx + r * Math.cos(toRad(endDeg)), y: cy + r * Math.sin(toRad(endDeg)) };
    const large = endDeg - startDeg > 180 ? 1 : 0;
    return `M ${s.x} ${s.y} A ${r} ${r} 0 ${large} 1 ${e.x} ${e.y}`;
  };
  const needleX = cx + (r - 10) * Math.cos(toRad(angle));
  const needleY = cy + (r - 10) * Math.sin(toRad(angle));

  return (
    <div style={{ display: "flex", flexDirection: "column", alignItems: "center", gap: 12 }}>
      <svg width="200" height="130" viewBox="0 0 200 130">
        {/* Track */}
        <path d={arcPath(-140, 140, r)} fill="none" stroke={THEME.border} strokeWidth="14" strokeLinecap="round" />
        {/* Green zone */}
        <path d={arcPath(-140, -140 + 0.35 * 280, r)} fill="none" stroke={THEME.green} strokeWidth="14" strokeLinecap="butt" opacity="0.4" />
        {/* Amber zone */}
        <path d={arcPath(-140 + 0.35 * 280, -140 + 0.65 * 280, r)} fill="none" stroke={THEME.amber} strokeWidth="14" strokeLinecap="butt" opacity="0.4" />
        {/* Red zone */}
        <path d={arcPath(-140 + 0.65 * 280, 140, r)} fill="none" stroke={THEME.red} strokeWidth="14" strokeLinecap="butt" opacity="0.4" />
        {/* Filled arc */}
        <path d={arcPath(-140, angle, r)} fill="none" stroke={color} strokeWidth="14" strokeLinecap="round"
          style={{ filter: `drop-shadow(0 0 6px ${color})` }} />
        {/* Needle */}
        <line x1={cx} y1={cy} x2={needleX} y2={needleY} stroke={color} strokeWidth="2" strokeLinecap="round" />
        <circle cx={cx} cy={cy} r="5" fill={color} />
        {/* Labels */}
        <text x="30" y="118" fill={THEME.textDim} fontSize="9" fontFamily={THEME.fontMono}>LOW</text>
        <text x="86" y="100" fill={THEME.textDim} fontSize="9" fontFamily={THEME.fontMono} textAnchor="middle">MED</text>
        <text x="158" y="118" fill={THEME.textDim} fontSize="9" fontFamily={THEME.fontMono}>HIGH</text>
      </svg>
      <div style={{ textAlign: "center" }}>
        <div style={{ fontSize: 40, fontWeight: 800, fontFamily: THEME.fontMono, color, lineHeight: 1, textShadow: `0 0 30px ${color}` }}>
          {pct.toFixed(0)}%
        </div>
        <div style={{ fontSize: 11, letterSpacing: "0.2em", color, fontFamily: THEME.fontMono, marginTop: 6 }}>{label}</div>
        <div style={{ fontSize: 10, color: THEME.textSecond, marginTop: 4 }}>95% CI: {((pct-8).toFixed(0))}–{((pct+8).toFixed(0))}%</div>
      </div>
    </div>
  );
};

// ─── SHAP PANEL ──────────────────────────────────────────────────────────────

const ShapPanel = ({ data }) => {
  const maxVal = Math.max(...data.map(d => Math.abs(d.value)));
  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
      {data.map((d, i) => {
        const isPos = d.value >= 0;
        const barW = Math.abs(d.value) / maxVal * 100;
        const color = isPos ? THEME.red : THEME.teal;
        return (
          <div key={i} style={{ display: "flex", alignItems: "center", gap: 10 }}>
            <div style={{ width: 110, fontSize: 10, color: THEME.textPrimary, fontFamily: THEME.fontMono, textAlign: "right", flexShrink: 0 }}>{d.feature}</div>
            <div style={{ flex: 1, height: 20, background: THEME.bgInput, borderRadius: 3, position: "relative", overflow: "hidden" }}>
              <div style={{
                position: "absolute", height: "100%", width: `${barW}%`,
                left: isPos ? "50%" : `${50 - barW}%`,
                background: color, opacity: 0.85,
                boxShadow: `0 0 8px ${color}`,
                transition: "width 0.5s ease",
              }} />
              <div style={{ position: "absolute", left: "50%", top: 0, bottom: 0, width: 1, background: THEME.border }} />
            </div>
            <div style={{ width: 55, fontSize: 10, fontFamily: THEME.fontMono, color, textAlign: "left", flexShrink: 0 }}>
              {isPos ? "+" : ""}{d.value.toFixed(2)}
            </div>
            <div style={{ width: 80, fontSize: 9, fontFamily: THEME.fontMono, color: THEME.textSecond, flexShrink: 0 }}>{d.raw}</div>
          </div>
        );
      })}
      <div style={{ display: "flex", gap: 16, marginTop: 8, fontSize: 9, fontFamily: THEME.fontMono }}>
        <div style={{ display: "flex", alignItems: "center", gap: 4 }}><div style={{ width: 10, height: 10, background: THEME.red, borderRadius: 2 }} />Increases Risk</div>
        <div style={{ display: "flex", alignItems: "center", gap: 4 }}><div style={{ width: 10, height: 10, background: THEME.teal, borderRadius: 2 }} />Decreases Risk</div>
      </div>
    </div>
  );
};

// ─── TRAJECTORY CHART ────────────────────────────────────────────────────────

const TrajectoryChart = ({ data }) => {
  const W = 520, H = 140, padL = 40, padR = 20, padT = 15, padB = 30;
  const xStep = (W - padL - padR) / (data.length - 1);

  const toY = (v, mn, mx) => padT + (1 - (v - mn) / (mx - mn)) * (H - padT - padB);

  const probPts = data.map((d, i) => [padL + i * xStep, toY(d.prob, 0, 1)]);
  const c3Pts   = data.map((d, i) => [padL + i * xStep, toY(d.c3, 0, 150)]);

  const linePath = (pts) => pts.map((p, i) => (i === 0 ? `M` : `L`) + `${p[0]},${p[1]}`).join(" ");
  const areaPath = (pts) => linePath(pts) + ` L${pts[pts.length-1][0]},${H - padB} L${pts[0][0]},${H - padB} Z`;

  return (
    <svg width="100%" viewBox={`0 0 ${W} ${H}`} style={{ overflow: "visible" }}>
      {/* Grid */}
      {[0, 0.25, 0.5, 0.65, 1].map((v, i) => (
        <line key={i} x1={padL} x2={W - padR} y1={toY(v, 0, 1)} y2={toY(v, 0, 1)}
          stroke={THEME.border} strokeWidth={v === 0.65 ? 1 : 0.5} strokeDasharray={v === 0.65 ? "4,3" : "none"} />
      ))}
      {/* Threshold label */}
      <text x={W - padR + 2} y={toY(0.65, 0, 1) + 4} fontSize="8" fill={THEME.amber} fontFamily={THEME.fontMono}>65%</text>

      {/* Area under prob curve */}
      <path d={areaPath(probPts)} fill={THEME.red} opacity="0.06" />
      {/* Anti-dsDNA line */}
      <path d={linePath(c3Pts)} fill="none" stroke={THEME.teal} strokeWidth="1.5" strokeDasharray="4,2" opacity="0.5" />
      {/* Prob line */}
      <path d={linePath(probPts)} fill="none" stroke={THEME.red} strokeWidth="2"
        style={{ filter: "drop-shadow(0 0 4px #EF4444)" }} />
      {/* Points */}
      {probPts.map((p, i) => (
        <circle key={i} cx={p[0]} cy={p[1]} r={i === data.length - 1 ? 5 : 3}
          fill={i === data.length - 1 ? THEME.red : THEME.bgCard}
          stroke={THEME.red} strokeWidth="1.5" />
      ))}
      {/* X labels */}
      {data.map((d, i) => (
        <text key={i} x={padL + i * xStep} y={H - 5} textAnchor="middle"
          fontSize="8" fill={THEME.textDim} fontFamily={THEME.fontMono}>{d.visit}</text>
      ))}
      {/* Y label */}
      <text x={padL - 4} y={toY(0.5, 0, 1) + 4} textAnchor="end" fontSize="8" fill={THEME.textDim} fontFamily={THEME.fontMono}>50%</text>
      <text x={padL - 4} y={toY(0, 0, 1) + 4} textAnchor="end" fontSize="8" fill={THEME.textDim} fontFamily={THEME.fontMono}>0%</text>
      <text x={padL - 4} y={toY(1, 0, 1) + 4} textAnchor="end" fontSize="8" fill={THEME.textDim} fontFamily={THEME.fontMono}>100%</text>
    </svg>
  );
};

// ─── CAUSAL GRAPH SVG ─────────────────────────────────────────────────────────

const CausalGraphView = ({ nodes, edges, onNodeClick, selectedNode }) => {
  const nodeById = Object.fromEntries(nodes.map(n => [n.id, n]));
  const nodeColors = {
    biomarker: { normal: THEME.teal,   high: THEME.red,   low: THEME.amber },
    state:     { high: THEME.red,      normal: THEME.amber },
    outcome:   { flare: THEME.red,     normal: THEME.green },
  };

  const getColor = (n) => {
    if (n.type === "outcome") return n.status === "flare" ? THEME.red : THEME.green;
    if (n.type === "state")   return n.status === "high" ? THEME.red : THEME.teal;
    return n.status === "high" ? THEME.red : n.status === "low" ? THEME.amber : THEME.teal;
  };

  return (
    <svg width="100%" viewBox="0 0 900 320" style={{ overflow: "visible" }}>
      <defs>
        {["teal", "red", "amber"].map(c => {
          const color = c === "teal" ? THEME.teal : c === "red" ? THEME.red : THEME.amber;
          return (
            <marker key={c} id={`arrow-${c}`} viewBox="0 0 10 10" refX="9" refY="5"
              markerWidth="6" markerHeight="6" orient="auto">
              <path d="M 0 0 L 10 5 L 0 10 z" fill={color} opacity="0.7" />
            </marker>
          );
        })}
      </defs>

      {/* Edges */}
      {edges.map((e, i) => {
        const src = nodeById[e.from];
        const tgt = nodeById[e.to];
        if (!src || !tgt) return null;
        const isHighlighted = selectedNode === e.from || selectedNode === e.to;
        const color = src.status === "high" ? THEME.red : src.status === "low" ? THEME.amber : THEME.tealDim;
        const dx = tgt.x - src.x, dy = tgt.y - src.y;
        const len = Math.sqrt(dx*dx + dy*dy);
        const nx = dx/len, ny = dy/len;
        const x1 = src.x + nx * 44, y1 = src.y + ny * 18;
        const x2 = tgt.x - nx * 44, y2 = tgt.y - ny * 18;
        const mx = (x1+x2)/2, my = (y1+y2)/2 - 20;

        return (
          <g key={i} opacity={isHighlighted ? 1 : 0.35}>
            <path d={`M ${x1} ${y1} Q ${mx} ${my} ${x2} ${y2}`}
              fill="none" stroke={color} strokeWidth={isHighlighted ? 2.5 : 1.5}
              markerEnd={`url(#arrow-${color === THEME.red ? "red" : color === THEME.amber ? "amber" : "teal"})`}
              style={isHighlighted ? { filter: `drop-shadow(0 0 4px ${color})` } : {}} />
          </g>
        );
      })}

      {/* Nodes */}
      {nodes.map((n) => {
        const color = getColor(n);
        const isSelected = selectedNode === n.id;
        const W = n.id === "Immune_Activation" ? 88 : n.id === "SLE_Flare" ? 72 : 68;
        return (
          <g key={n.id} onClick={() => onNodeClick(n.id)} style={{ cursor: "pointer" }}
            transform={`translate(${n.x - W/2}, ${n.y - 18})`}>
            <rect width={W} height={36} rx={6}
              fill={isSelected ? color : THEME.bgCard}
              stroke={color} strokeWidth={isSelected ? 2 : 1}
              style={{ filter: isSelected ? `drop-shadow(0 0 10px ${color})` : "none", transition: "all 0.2s" }} />
            <text x={W/2} y={13} textAnchor="middle" fontSize="8.5" fontFamily={THEME.fontMono}
              fill={isSelected ? "#000" : color} fontWeight="600">
              {n.id.replace(/_/g, " ")}
            </text>
            <text x={W/2} y={27} textAnchor="middle" fontSize="8" fontFamily={THEME.fontMono}
              fill={isSelected ? "rgba(0,0,0,0.7)" : THEME.textSecond}>
              {n.value}
            </text>
            {n.status !== "normal" && (
              <circle cx={W - 6} cy={6} r={4} fill={color}
                style={{ animation: "pulse 1.5s ease infinite" }} />
            )}
          </g>
        );
      })}
    </svg>
  );
};

// ─── COUNTERFACTUAL PANEL ────────────────────────────────────────────────────

const CounterfactualPanel = () => {
  const [variable, setVariable] = useState("Anti_dsDNA");
  const [reduction, setReduction] = useState(30);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);

  const simulate = () => {
    setLoading(true);
    setTimeout(() => {
      const scale = 1 - reduction / 100;
      const newAdsdna = DEMO_BIOMARKERS.anti_dsdna * scale;
      const c3Delta = (DEMO_BIOMARKERS.anti_dsdna - newAdsdna) * 0.6;
      const newC3 = DEMO_BIOMARKERS.complement_c3 + c3Delta;
      const origProb = 0.82;
      const newProb = Math.max(0.05, origProb * (0.4 + 0.6 * scale) * (newC3 > 70 ? 0.85 : 1));
      setResult({
        variable, reduction, origProb, newProb,
        changes: {
          [variable.replace("_", " ")]: [DEMO_BIOMARKERS.anti_dsdna, Math.round(newAdsdna)],
          "Complement C3":  [DEMO_BIOMARKERS.complement_c3, Math.round(newC3)],
          "Immune Activation": ["Active", newProb < 0.5 ? "Reducing" : "Active"],
        }
      });
      setLoading(false);
    }, 900);
  };

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 12 }}>
        <div>
          <label style={css.label}>Intervene On</label>
          <select value={variable} onChange={e => setVariable(e.target.value)}
            style={{ ...css.input, appearance: "none" }}>
            {["Anti_dsDNA","CRP","ESR","Proteinuria","Platelet_Count"].map(v => (
              <option key={v} value={v}>{v.replace(/_/g," ")}</option>
            ))}
          </select>
        </div>
        <div>
          <label style={css.label}>Reduction: {reduction}%</label>
          <input type="range" min={5} max={80} value={reduction} onChange={e => setReduction(+e.target.value)}
            style={{ width: "100%", accentColor: THEME.teal, marginTop: 8 }} />
        </div>
      </div>
      <button onClick={simulate} disabled={loading}
        style={{ ...css.btn, ...css.btnPrimary, opacity: loading ? 0.6 : 1 }}>
        {loading ? "SIMULATING..." : "▶  RUN COUNTERFACTUAL SIMULATION"}
      </button>

      {result && (
        <div style={{ background: THEME.bgInput, border: `1px solid ${THEME.border}`, borderRadius: 8, padding: 16 }}>
          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 12, marginBottom: 14 }}>
            <div style={{ textAlign: "center", padding: 12, border: `1px solid ${THEME.border}`, borderRadius: 6 }}>
              <div style={{ fontSize: 9, color: THEME.textSecond, fontFamily: THEME.fontMono, marginBottom: 6 }}>ORIGINAL RISK</div>
              <div style={{ fontSize: 28, fontFamily: THEME.fontMono, color: THEME.red, fontWeight: 700 }}>{(result.origProb * 100).toFixed(0)}%</div>
            </div>
            <div style={{ textAlign: "center", padding: 12, border: `1px solid ${THEME.tealDim}`, borderRadius: 6, background: THEME.tealGlow }}>
              <div style={{ fontSize: 9, color: THEME.teal, fontFamily: THEME.fontMono, marginBottom: 6 }}>SIMULATED RISK</div>
              <div style={{ fontSize: 28, fontFamily: THEME.fontMono, color: THEME.teal, fontWeight: 700 }}>{(result.newProb * 100).toFixed(0)}%</div>
            </div>
          </div>
          <div style={{ fontSize: 10, fontFamily: THEME.fontMono, color: THEME.textSecond, marginBottom: 8 }}>DOWNSTREAM EFFECTS</div>
          {Object.entries(result.changes).map(([k, [o, n]]) => (
            <div key={k} style={{ display: "flex", justifyContent: "space-between", padding: "5px 0", borderBottom: `1px solid ${THEME.border}`, fontSize: 11 }}>
              <span style={{ color: THEME.textSecond, fontFamily: THEME.fontMono }}>{k}</span>
              <span style={{ color: THEME.textPrimary, fontFamily: THEME.fontMono }}>{o} → <span style={{ color: THEME.teal }}>{n}</span></span>
            </div>
          ))}
          <div style={{ marginTop: 12, padding: 10, background: THEME.tealGlow, borderRadius: 6, fontSize: 11, color: THEME.teal, lineHeight: 1.6 }}>
            ✓ Reducing {result.variable.replace(/_/g," ")} by {result.reduction}% is projected to lower flare probability from {(result.origProb*100).toFixed(0)}% to {(result.newProb*100).toFixed(0)}% — a {((result.origProb - result.newProb)*100).toFixed(0)} percentage point reduction.
          </div>
        </div>
      )}
    </div>
  );
};

// ─── CHAT PANEL ──────────────────────────────────────────────────────────────

const ChatPanel = () => {
  const [messages, setMessages] = useState(CHAT_DEMO);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const scrollRef = useRef(null);

  const DEMO_RESPONSES = {
    "anti-dsdna": "Anti-dsDNA at 142 IU/mL is significantly elevated (normal <10 IU/mL). This is 14× above the upper limit of normal, placing the patient in a high-risk serological category. Rising anti-dsDNA is a strong predictor of imminent lupus flare, particularly renal flare. I recommend close nephrology co-management and consideration of hydroxychloroquine dose optimisation or prednisolone escalation.",
    "complement": "The complement profile shows C3 at 48 mg/dL (normal 90–180) and C4 at 9 mg/dL (normal 16–47). Both are significantly depleted, consistent with active classical pathway consumption driven by immune complex formation. This complement 'triad' (↑Anti-dsDNA + ↓C3 + ↓C4) has ~78% positive predictive value for clinical flare within 3 months.",
    "treatment": "Given the current serological profile — anti-dsDNA 142, C3 48, proteinuria 1420 mg/24h — I would recommend: (1) Urgent renal biopsy to classify lupus nephritis grade; (2) IV methylprednisolone 500mg × 3 days for induction; (3) Start mycophenolate mofetil 2g/day; (4) Continue hydroxychloroquine ≤5mg/kg/day; (5) Monthly monitoring of renal function and serologies.",
    default: "Based on the patient's current biomarker profile (Anti-dsDNA 142 IU/mL, C3 48 mg/dL, Proteinuria 1420 mg/24h), NECAMS calculates a flare probability of 82%. The primary causal driver is the immune complex cascade: elevated anti-dsDNA → complement consumption → systemic immune activation → renal involvement. I recommend urgent clinical review and consideration of induction immunosuppression.",
  };

  const send = () => {
    if (!input.trim()) return;
    const userMsg = { role: "user", content: input };
    setMessages(m => [...m, userMsg]);
    setInput("");
    setLoading(true);

    setTimeout(() => {
      const q = input.toLowerCase();
      const response = q.includes("anti") || q.includes("dsdna") ? DEMO_RESPONSES["anti-dsdna"] :
                       q.includes("complement") || q.includes("c3") || q.includes("c4") ? DEMO_RESPONSES["complement"] :
                       q.includes("treat") || q.includes("manage") || q.includes("steroi") ? DEMO_RESPONSES["treatment"] :
                       DEMO_RESPONSES["default"];
      setMessages(m => [...m, { role: "assistant", content: response }]);
      setLoading(false);
    }, 1200);
  };

  useEffect(() => {
    if (scrollRef.current) scrollRef.current.scrollTop = scrollRef.current.scrollHeight;
  }, [messages, loading]);

  return (
    <div style={{ display: "flex", flexDirection: "column", height: 380 }}>
      <div ref={scrollRef} style={{ flex: 1, overflowY: "auto", display: "flex", flexDirection: "column", gap: 10, paddingBottom: 8 }}>
        {messages.map((m, i) => (
          <div key={i} style={{ display: "flex", justifyContent: m.role === "user" ? "flex-end" : "flex-start" }}>
            <div style={{
              ...css.chatMsg,
              background: m.role === "user" ? THEME.tealGlow : THEME.bgInput,
              border: `1px solid ${m.role === "user" ? THEME.tealDim : THEME.border}`,
              color: m.role === "user" ? THEME.teal : THEME.textPrimary,
            }}>
              {m.role === "assistant" && (
                <div style={{ fontSize: 9, color: THEME.tealDim, fontFamily: THEME.fontMono, marginBottom: 4 }}>
                  ◆ NECAMS ASSISTANT
                </div>
              )}
              {m.content}
            </div>
          </div>
        ))}
        {loading && (
          <div style={{ display: "flex", gap: 4, padding: "10px 14px" }}>
            {[0,1,2].map(i => (
              <div key={i} style={{ width: 6, height: 6, borderRadius: "50%", background: THEME.teal,
                animation: `bounce 0.6s ${i * 0.15}s ease infinite alternate` }} />
            ))}
          </div>
        )}
      </div>
      <div style={{ display: "flex", gap: 8, paddingTop: 12, borderTop: `1px solid ${THEME.border}` }}>
        <input value={input} onChange={e => setInput(e.target.value)}
          onKeyDown={e => e.key === "Enter" && send()}
          placeholder="Ask about biomarkers, treatment, causal pathways..."
          style={{ ...css.input, flex: 1 }} />
        <button onClick={send} disabled={loading}
          style={{ ...css.btn, ...css.btnPrimary, whiteSpace: "nowrap", opacity: loading ? 0.6 : 1 }}>
          SEND
        </button>
      </div>
      <div style={{ display: "flex", gap: 8, marginTop: 8, flexWrap: "wrap" }}>
        {["Explain anti-dsDNA elevation", "What does low C3 mean?", "Recommend treatment"].map(q => (
          <button key={q} onClick={() => { setInput(q); }}
            style={{ ...css.btn, ...css.btnSecondary, fontSize: 9, padding: "4px 10px" }}>{q}</button>
        ))}
      </div>
    </div>
  );
};

// ─── BIOMARKER INPUT FORM ────────────────────────────────────────────────────

const BiomarkerForm = ({ values, onChange }) => {
  const fields = [
    { key: "anti_dsdna",      label: "Anti-dsDNA",     unit: "IU/mL",  normal: "<10",    status: values.anti_dsdna > 10 ? "high" : "normal" },
    { key: "complement_c3",   label: "Complement C3",  unit: "mg/dL",  normal: "90-180", status: values.complement_c3 < 90 ? "low" : "normal" },
    { key: "complement_c4",   label: "Complement C4",  unit: "mg/dL",  normal: "16-47",  status: values.complement_c4 < 16 ? "low" : "normal" },
    { key: "crp",             label: "CRP",            unit: "mg/L",   normal: "<10",    status: values.crp > 10 ? "high" : "normal" },
    { key: "esr",             label: "ESR",            unit: "mm/hr",  normal: "<20",    status: values.esr > 20 ? "high" : "normal" },
    { key: "platelet_count",  label: "Platelet Count", unit: "×10⁹/L", normal: "150-400",status: values.platelet_count < 150 ? "low" : "normal" },
    { key: "proteinuria",     label: "Proteinuria",    unit: "mg/24h", normal: "<150",   status: values.proteinuria > 300 ? "high" : "normal" },
  ];
  const statusColor = { high: THEME.red, low: THEME.amber, normal: THEME.teal };
  return (
    <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 10 }}>
      {fields.map(f => (
        <div key={f.key}>
          <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 4 }}>
            <label style={{ ...css.label, marginBottom: 0, color: statusColor[f.status] }}>{f.label}</label>
            <span style={{ fontSize: 9, fontFamily: THEME.fontMono, color: THEME.textDim }}>{f.normal}</span>
          </div>
          <div style={{ display: "flex", gap: 6, alignItems: "center" }}>
            <input type="number" value={values[f.key]}
              onChange={e => onChange({ ...values, [f.key]: +e.target.value })}
              style={{ ...css.input, borderColor: f.status !== "normal" ? statusColor[f.status] : THEME.border }} />
            <span style={{ fontSize: 9, color: THEME.textDim, fontFamily: THEME.fontMono, whiteSpace: "nowrap" }}>{f.unit}</span>
          </div>
        </div>
      ))}
    </div>
  );
};

// ─── MAIN APP ─────────────────────────────────────────────────────────────────

const NAV = [
  { id: "dashboard", label: "DASHBOARD",      icon: "⬡" },
  { id: "patient",   label: "PATIENT INPUT",  icon: "◉" },
  { id: "predict",   label: "PREDICTION",     icon: "◈" },
  { id: "causal",    label: "CAUSAL GRAPH",   icon: "◎" },
  { id: "explain",   label: "EXPLAINABILITY", icon: "◇" },
  { id: "counter",   label: "COUNTERFACTUAL", icon: "⌘" },
  { id: "chat",      label: "AI ASSISTANT",   icon: "◆" },
];

export default function App() {
  const [page, setPage] = useState("dashboard");
  const [biomarkers, setBiomarkers] = useState(DEMO_BIOMARKERS);
  const [selectedNode, setSelectedNode] = useState(null);
  const [showNodeInfo, setShowNodeInfo] = useState(null);
  const [probability] = useState(0.82);

  const handleNodeClick = (id) => {
    setSelectedNode(id === selectedNode ? null : id);
    setShowNodeInfo(id === selectedNode ? null : CAUSAL_NODES.find(n => n.id === id));
  };

  const nodeEdgeInfo = showNodeInfo && CAUSAL_EDGES.filter(
    e => e.from === showNodeInfo.id || e.to === showNodeInfo.id
  );

  return (
    <>
      <style>{`
        @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600;700&family=DM+Sans:wght@400;500;600;700&display=swap');
        * { box-sizing: border-box; margin: 0; padding: 0; }
        ::-webkit-scrollbar { width: 4px; }
        ::-webkit-scrollbar-track { background: ${THEME.bg}; }
        ::-webkit-scrollbar-thumb { background: ${THEME.border}; border-radius: 2px; }
        select option { background: ${THEME.bgCard}; color: ${THEME.textPrimary}; }
        @keyframes pulse { 0%,100% { opacity: 1; } 50% { opacity: 0.4; } }
        @keyframes bounce { from { transform: translateY(0); } to { transform: translateY(-5px); } }
        @keyframes fadeIn { from { opacity: 0; transform: translateY(8px); } to { opacity: 1; transform: translateY(0); } }
        .page-enter { animation: fadeIn 0.25s ease; }
      `}</style>

      <div style={css.root}>
        <div style={css.scanline} />
        <div style={css.layout}>

          {/* SIDEBAR */}
          <div style={css.sidebar}>
            <div style={css.header}>
              <div style={{ width: 32, height: 32, background: THEME.teal, borderRadius: 6, display: "flex", alignItems: "center", justifyContent: "center" }}>
                <div style={{ width: 16, height: 16, border: "2px solid #000", borderRadius: "50%", position: "relative" }}>
                  <div style={{ position: "absolute", inset: 2, background: "#000", borderRadius: "50%" }} />
                </div>
              </div>
              <div style={css.logo}>
                <div style={css.logoName}>NECAMS</div>
                <div style={css.logoSub}>SLE Flare Intelligence</div>
              </div>
            </div>

            <div style={{ display: "flex", alignItems: "center", gap: 8, padding: "12px 20px 20px", borderBottom: `1px solid ${THEME.border}` }}>
              <Dot color={THEME.red} pulse />
              <div style={{ fontSize: 10, fontFamily: THEME.fontMono, color: THEME.textSecond }}>
                Patient <span style={{ color: THEME.teal }}>SLE-7823</span>
              </div>
            </div>

            <div style={{ padding: "12px 0" }}>
              {NAV.map(n => (
                <div key={n.id} onClick={() => setPage(n.id)}
                  style={{ ...css.navItem, ...(page === n.id ? css.navItemActive : {}), borderLeft: page !== n.id ? "2px solid transparent" : undefined }}>
                  <span style={{ fontSize: 14, lineHeight: 1 }}>{n.icon}</span>
                  <span>{n.label}</span>
                </div>
              ))}
            </div>

            <div style={{ marginTop: "auto", padding: "16px 20px", borderTop: `1px solid ${THEME.border}` }}>
              <div style={{ display: "flex", alignItems: "center", gap: 8, marginBottom: 8 }}>
                <div style={{ width: 28, height: 28, borderRadius: "50%", background: THEME.tealGlow, border: `1px solid ${THEME.tealDim}`, display: "flex", alignItems: "center", justifyContent: "center", fontSize: 11 }}>DR</div>
                <div>
                  <div style={{ fontSize: 10, fontFamily: THEME.fontMono, color: THEME.textPrimary }}>Dr. Reyes</div>
                  <div style={{ fontSize: 9, color: THEME.textSecond }}>Rheumatology</div>
                </div>
              </div>
              <div style={{ display: "flex", gap: 6 }}>
                <div style={{ fontSize: 9, fontFamily: THEME.fontMono, padding: "2px 6px", background: THEME.tealGlow, color: THEME.teal, borderRadius: 3 }}>v1.0.0</div>
                <div style={{ fontSize: 9, fontFamily: THEME.fontMono, padding: "2px 6px", background: THEME.greenGlow, color: THEME.green, borderRadius: 3 }}>● LIVE</div>
              </div>
            </div>
          </div>

          {/* MAIN CONTENT */}
          <div style={css.main} className="page-enter">

            {/* ── DASHBOARD PAGE ── */}
            {page === "dashboard" && (
              <>
                <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between" }}>
                  <div>
                    <div style={{ ...css.pageTitle, marginBottom: 4 }}>Clinical Overview</div>
                    <div style={{ fontSize: 20, fontWeight: 700 }}>Patient SLE-7823 — Visit 6 <span style={{ fontSize: 13, color: THEME.textSecond, fontWeight: 400 }}>Jun 2024</span></div>
                  </div>
                  <div style={{ display: "flex", gap: 8 }}>
                    <div style={{ fontSize: 9, fontFamily: THEME.fontMono, padding: "4px 10px", background: THEME.redGlow, color: THEME.red, borderRadius: 4, border: `1px solid ${THEME.red}`, letterSpacing: "0.1em" }}>
                      ⚠ HIGH FLARE RISK
                    </div>
                  </div>
                </div>

                {/* KPI Row */}
                <div style={css.grid3}>
                  <StatCard title="Flare Probability" value="82%" status="high" subtitle="Threshold: 65%" />
                  <StatCard title="Anti-dsDNA" value="142" unit="IU/mL" status="high" subtitle="↑ +187% from baseline" />
                  <StatCard title="Complement C3" value="48" unit="mg/dL" status="low" subtitle="Normal: 90–180 mg/dL" />
                </div>
                <div style={css.grid3}>
                  <StatCard title="CRP" value="38" unit="mg/L" status="high" subtitle="Normal: <10 mg/L" />
                  <StatCard title="Proteinuria" value="1420" unit="mg/24h" status="high" subtitle="Renal involvement" />
                  <StatCard title="Platelet Count" value="128" unit="×10⁹/L" status="low" subtitle="Normal: 150–400" />
                </div>

                {/* Risk + Trajectory */}
                <div style={css.grid2}>
                  <div style={css.card}>
                    <div style={css.cardTitle}>Flare Risk Score</div>
                    <RiskGauge probability={probability} />
                  </div>
                  <div style={css.card}>
                    <div style={css.cardTitle}>Longitudinal Trajectory</div>
                    <div style={{ fontSize: 10, color: THEME.textSecond, marginBottom: 12, display: "flex", gap: 16 }}>
                      <span style={{ display: "flex", alignItems: "center", gap: 4 }}>
                        <svg width="20" height="4"><line x1="0" y1="2" x2="20" y2="2" stroke={THEME.red} strokeWidth="2" /></svg> Flare Risk
                      </span>
                      <span style={{ display: "flex", alignItems: "center", gap: 4 }}>
                        <svg width="20" height="4"><line x1="0" y1="2" x2="20" y2="2" stroke={THEME.teal} strokeWidth="1.5" strokeDasharray="4,2" /></svg> C3 Trend
                      </span>
                    </div>
                    <TrajectoryChart data={TRAJECTORY_DATA} />
                  </div>
                </div>

                <div style={css.card}>
                  <div style={css.cardTitle}>Primary Causal Chain — Highest Strength Path</div>
                  <div style={{ display: "flex", alignItems: "center", gap: 0, flexWrap: "wrap", rowGap: 8 }}>
                    {["Anti-dsDNA ↑ (142)", "Complement C3 ↓ (48)", "Immune Activation", "Renal Involvement", "SLE Flare (82%)"].map((n, i, arr) => (
                      <>
                        <div key={n} style={{ padding: "8px 14px", borderRadius: 6, background: i === arr.length-1 ? THEME.redGlow : THEME.bgInput, border: `1px solid ${i === arr.length-1 ? THEME.red : THEME.border}`, fontSize: 11, fontFamily: THEME.fontMono, color: i === arr.length-1 ? THEME.red : THEME.textPrimary, whiteSpace: "nowrap" }}>
                          {n}
                        </div>
                        {i < arr.length - 1 && <div style={{ color: THEME.textDim, padding: "0 6px", fontSize: 14 }}>→</div>}
                      </>
                    ))}
                  </div>
                  <div style={{ marginTop: 12, fontSize: 11, color: THEME.textSecond, lineHeight: 1.7, borderTop: `1px solid ${THEME.border}`, paddingTop: 12 }}>
                    Anti-dsDNA antibodies form immune complexes that activate the classical complement pathway, consuming C3 and C4. Sustained immune activation leads to glomerular immune complex deposition (proteinuria 1420 mg/24h), indicating active lupus nephritis and imminent clinical flare.
                  </div>
                </div>
              </>
            )}

            {/* ── PATIENT INPUT PAGE ── */}
            {page === "patient" && (
              <>
                <div style={css.pageTitle}>Patient Data Entry</div>
                <div style={css.grid2}>
                  <div style={css.card}>
                    <div style={css.cardTitle}>Biomarker Panel</div>
                    <BiomarkerForm values={biomarkers} onChange={setBiomarkers} />
                    <button style={{ ...css.btn, ...css.btnPrimary, marginTop: 16, width: "100%" }}>
                      SUBMIT & ANALYSE
                    </button>
                  </div>
                  <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
                    <div style={css.card}>
                      <div style={css.cardTitle}>Clinical Notes</div>
                      <textarea placeholder="Enter doctor notes, symptoms, patient history..."
                        style={{ ...css.input, height: 140, resize: "vertical", lineHeight: 1.6 }} />
                    </div>
                    <div style={css.card}>
                      <div style={css.cardTitle}>Medical Imaging</div>
                      <div style={{ border: `2px dashed ${THEME.border}`, borderRadius: 8, padding: "30px 20px", textAlign: "center", cursor: "pointer" }}
                        onMouseEnter={e => e.currentTarget.style.borderColor = THEME.tealDim}
                        onMouseLeave={e => e.currentTarget.style.borderColor = THEME.border}>
                        <div style={{ fontSize: 24, marginBottom: 8 }}>⊕</div>
                        <div style={{ fontSize: 11, color: THEME.textSecond, fontFamily: THEME.fontMono }}>DRAG & DROP OR CLICK TO UPLOAD</div>
                        <div style={{ fontSize: 9, color: THEME.textDim, marginTop: 6 }}>DICOM · PNG · JPEG</div>
                      </div>
                    </div>
                  </div>
                </div>
              </>
            )}

            {/* ── PREDICTION PAGE ── */}
            {page === "predict" && (
              <>
                <div style={css.pageTitle}>Flare Risk Prediction</div>
                <div style={css.grid2}>
                  <div style={{ ...css.card, display: "flex", flexDirection: "column", alignItems: "center" }}>
                    <div style={css.cardTitle}>Risk Score</div>
                    <RiskGauge probability={probability} />
                    <div style={{ marginTop: 16, padding: "12px 16px", background: THEME.redGlow, border: `1px solid ${THEME.red}40`, borderRadius: 8, width: "100%", textAlign: "center" }}>
                      <div style={{ fontSize: 10, fontFamily: THEME.fontMono, color: THEME.red, letterSpacing: "0.1em", marginBottom: 6 }}>CLINICAL ALERT</div>
                      <div style={{ fontSize: 11, color: THEME.textPrimary, lineHeight: 1.6 }}>
                        Risk exceeds 65% threshold. Urgent clinical review recommended. Consider immunosuppression escalation and nephrology consultation.
                      </div>
                    </div>
                  </div>
                  <div style={css.card}>
                    <div style={css.cardTitle}>Longitudinal Trajectory</div>
                    <TrajectoryChart data={TRAJECTORY_DATA} />
                    <div style={{ marginTop: 16 }}>
                      <div style={{ fontSize: 10, fontFamily: THEME.fontMono, color: THEME.textSecond, marginBottom: 10 }}>VISIT HISTORY</div>
                      {TRAJECTORY_DATA.map((d, i) => (
                        <div key={i} style={{ display: "flex", alignItems: "center", gap: 10, padding: "6px 0", borderBottom: `1px solid ${THEME.border}` }}>
                          <div style={{ width: 50, fontSize: 10, fontFamily: THEME.fontMono, color: THEME.textSecond }}>{d.visit}</div>
                          <div style={{ flex: 1, height: 6, background: THEME.bgInput, borderRadius: 3, overflow: "hidden" }}>
                            <div style={{ height: "100%", width: `${d.prob * 100}%`, background: d.prob >= 0.65 ? THEME.red : d.prob >= 0.35 ? THEME.amber : THEME.green, transition: "width 0.3s" }} />
                          </div>
                          <div style={{ width: 38, fontSize: 10, fontFamily: THEME.fontMono, color: d.prob >= 0.65 ? THEME.red : d.prob >= 0.35 ? THEME.amber : THEME.green, textAlign: "right" }}>
                            {(d.prob * 100).toFixed(0)}%
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>
                </div>
              </>
            )}

            {/* ── CAUSAL GRAPH PAGE ── */}
            {page === "causal" && (
              <>
                <div style={css.pageTitle}>Interactive Causal Graph</div>
                <div style={css.card}>
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 16 }}>
                    <div style={css.cardTitle}>Biomarker Causal Network</div>
                    <div style={{ display: "flex", gap: 10, fontSize: 9, fontFamily: THEME.fontMono }}>
                      {[["●", THEME.red, "Elevated/Active"], ["●", THEME.amber, "Depleted/Low"], ["●", THEME.teal, "Biomarker"], ["■", THEME.red, "Outcome"]].map(([s, c, l]) => (
                        <div key={l} style={{ display: "flex", alignItems: "center", gap: 4, color: THEME.textSecond }}>
                          <span style={{ color: c }}>{s}</span> {l}
                        </div>
                      ))}
                    </div>
                  </div>
                  <div style={{ background: THEME.bgInput, borderRadius: 8, padding: 16, overflowX: "auto" }}>
                    <CausalGraphView nodes={CAUSAL_NODES} edges={CAUSAL_EDGES}
                      onNodeClick={handleNodeClick} selectedNode={selectedNode} />
                  </div>
                  <div style={{ marginTop: 8, fontSize: 10, color: THEME.textDim, fontFamily: THEME.fontMono, textAlign: "center" }}>
                    Click any node to explore its causal connections and mechanism
                  </div>
                </div>

                {showNodeInfo && (
                  <div style={{ ...css.card, border: `1px solid ${THEME.tealDim}`, animation: "fadeIn 0.2s ease" }}>
                    <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start" }}>
                      <div>
                        <div style={{ fontSize: 16, fontWeight: 700, fontFamily: THEME.fontMono, color: THEME.teal, marginBottom: 6 }}>
                          {showNodeInfo.id.replace(/_/g, " ")}
                        </div>
                        <div style={{ fontSize: 12, color: THEME.textSecond, marginBottom: 12 }}>
                          Current value: <span style={{ color: showNodeInfo.status === "high" ? THEME.red : showNodeInfo.status === "low" ? THEME.amber : THEME.teal, fontFamily: THEME.fontMono }}>{showNodeInfo.value}</span>
                          {" · "}Type: <span style={{ color: THEME.textPrimary, textTransform: "capitalize" }}>{showNodeInfo.type}</span>
                        </div>
                      </div>
                      <button onClick={() => { setSelectedNode(null); setShowNodeInfo(null); }}
                        style={{ background: "none", border: "none", color: THEME.textSecond, cursor: "pointer", fontSize: 18 }}>×</button>
                    </div>
                    <div style={css.cardTitle}>Connected Causal Pathways</div>
                    {nodeEdgeInfo.map((e, i) => (
                      <div key={i} style={{ padding: "10px 14px", background: THEME.bgInput, borderRadius: 6, marginBottom: 8 }}>
                        <div style={{ fontFamily: THEME.fontMono, fontSize: 11, color: THEME.textPrimary, marginBottom: 4 }}>
                          <span style={{ color: THEME.teal }}>{e.from.replace(/_/g," ")}</span>
                          {" → "}
                          <span style={{ color: THEME.teal }}>{e.to.replace(/_/g," ")}</span>
                        </div>
                        <div style={{ fontSize: 11, color: THEME.textSecond, lineHeight: 1.6 }}>{e.mechanism}</div>
                      </div>
                    ))}
                  </div>
                )}
              </>
            )}

            {/* ── EXPLAINABILITY PAGE ── */}
            {page === "explain" && (
              <>
                <div style={css.pageTitle}>Explainable AI — Feature Attribution</div>
                <div style={css.grid2}>
                  <div style={css.card}>
                    <div style={css.cardTitle}>SHAP Feature Importance</div>
                    <div style={{ fontSize: 10, color: THEME.textSecond, marginBottom: 14, lineHeight: 1.6 }}>
                      SHAP values show each feature's contribution to the flare probability prediction of <span style={{ color: THEME.red, fontFamily: THEME.fontMono }}>82%</span>. Positive values push risk higher; negative values reduce it.
                    </div>
                    <ShapPanel data={SHAP_DATA} />
                  </div>
                  <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
                    <div style={css.card}>
                      <div style={css.cardTitle}>Causal Attribution</div>
                      {[
                        { chain: "Anti-dsDNA → C3 → Immune Activation → Flare", strength: 0.73, color: THEME.red },
                        { chain: "Anti-dsDNA → Proteinuria → Flare",             strength: 0.58, color: THEME.amber },
                        { chain: "Anti-dsDNA → CRP → Flare",                     strength: 0.41, color: THEME.teal },
                      ].map((c, i) => (
                        <div key={i} style={{ marginBottom: 12 }}>
                          <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 4 }}>
                            <div style={{ fontSize: 10, color: THEME.textPrimary, fontFamily: THEME.fontMono }}>{c.chain}</div>
                            <div style={{ fontSize: 10, color: c.color, fontFamily: THEME.fontMono, flexShrink: 0, marginLeft: 8 }}>{(c.strength * 100).toFixed(0)}%</div>
                          </div>
                          <div style={{ height: 6, background: THEME.bgInput, borderRadius: 3 }}>
                            <div style={{ height: "100%", width: `${c.strength * 100}%`, background: c.color, borderRadius: 3 }} />
                          </div>
                        </div>
                      ))}
                    </div>
                    <div style={css.card}>
                      <div style={css.cardTitle}>Model Confidence</div>
                      {[["Prediction Confidence", "91%", THEME.green], ["Calibration Score", "0.94", THEME.teal], ["Evidence Quality", "HIGH", THEME.green]].map(([l, v, c]) => (
                        <div key={l} style={{ display: "flex", justifyContent: "space-between", padding: "8px 0", borderBottom: `1px solid ${THEME.border}`, fontSize: 12 }}>
                          <span style={{ color: THEME.textSecond }}>{l}</span>
                          <span style={{ color: c, fontFamily: THEME.fontMono, fontWeight: 600 }}>{v}</span>
                        </div>
                      ))}
                    </div>
                  </div>
                </div>
              </>
            )}

            {/* ── COUNTERFACTUAL PAGE ── */}
            {page === "counter" && (
              <>
                <div style={css.pageTitle}>Counterfactual Simulation</div>
                <div style={css.grid2}>
                  <div style={css.card}>
                    <div style={css.cardTitle}>What-If Intervention</div>
                    <CounterfactualPanel />
                  </div>
                  <div style={css.card}>
                    <div style={css.cardTitle}>Simulation Guide</div>
                    <div style={{ fontSize: 11, color: THEME.textSecond, lineHeight: 1.8, marginBottom: 16 }}>
                      Counterfactual simulations propagate an intervention through the causal graph to estimate downstream biomarker changes and recalculate flare risk.
                    </div>
                    <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
                      {[
                        ["→", "Select a biomarker to intervene on"],
                        ["→", "Set the percentage reduction"],
                        ["→", "The system propagates effects through the causal graph"],
                        ["→", "New flare risk is calculated using the modified biomarker profile"],
                      ].map(([bullet, text], i) => (
                        <div key={i} style={{ display: "flex", gap: 10, fontSize: 11 }}>
                          <span style={{ color: THEME.teal, fontFamily: THEME.fontMono }}>{bullet}</span>
                          <span style={{ color: THEME.textSecond }}>{text}</span>
                        </div>
                      ))}
                    </div>
                    <div style={{ marginTop: 20, padding: 14, background: THEME.tealGlow, borderRadius: 8, border: `1px solid ${THEME.tealDim}` }}>
                      <div style={{ fontSize: 9, fontFamily: THEME.fontMono, color: THEME.teal, marginBottom: 6 }}>CLINICAL NOTE</div>
                      <div style={{ fontSize: 11, color: THEME.textSecond, lineHeight: 1.7 }}>
                        Counterfactual results represent model estimates only. Actual clinical outcomes depend on treatment adherence, comorbidities, and individual patient factors.
                      </div>
                    </div>
                  </div>
                </div>
              </>
            )}

            {/* ── CHAT PAGE ── */}
            {page === "chat" && (
              <>
                <div style={css.pageTitle}>Clinical AI Assistant</div>
                <div style={css.grid2}>
                  <div style={css.card}>
                    <div style={css.cardTitle}>NECAMS Assistant — RAG + LLM</div>
                    <ChatPanel />
                  </div>
                  <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
                    <div style={css.card}>
                      <div style={css.cardTitle}>Knowledge Sources</div>
                      {[
                        ["ACR/EULAR SLE Guidelines", "Indexed", THEME.green],
                        ["SLEDAI-2K Scoring",         "Indexed", THEME.green],
                        ["Lupus Nephritis Protocol",  "Indexed", THEME.green],
                        ["HCQ Monitoring Guidelines", "Indexed", THEME.green],
                        ["Biomarker Reference DB",    "Indexed", THEME.green],
                      ].map(([src, status, color]) => (
                        <div key={src} style={{ display: "flex", justifyContent: "space-between", padding: "7px 0", borderBottom: `1px solid ${THEME.border}`, fontSize: 11 }}>
                          <span style={{ color: THEME.textSecond }}>{src}</span>
                          <span style={{ color, fontFamily: THEME.fontMono, fontSize: 9 }}>● {status}</span>
                        </div>
                      ))}
                    </div>
                    <div style={css.card}>
                      <div style={css.cardTitle}>Current Patient Context</div>
                      {[
                        ["Patient ID",    "SLE-7823"],
                        ["Anti-dsDNA",    "142 IU/mL ↑"],
                        ["Complement C3", "48 mg/dL ↓"],
                        ["Flare Risk",    "82% HIGH"],
                      ].map(([k, v]) => (
                        <div key={k} style={{ display: "flex", justifyContent: "space-between", padding: "6px 0", borderBottom: `1px solid ${THEME.border}`, fontSize: 11 }}>
                          <span style={{ color: THEME.textSecond }}>{k}</span>
                          <span style={{ color: THEME.textPrimary, fontFamily: THEME.fontMono }}>{v}</span>
                        </div>
                      ))}
                    </div>
                  </div>
                </div>
              </>
            )}

          </div>
        </div>
      </div>
    </>
  );
}
