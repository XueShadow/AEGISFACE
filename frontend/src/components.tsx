import { useEffect, useRef } from "react";
import { ArrowDown, ArrowLeft, ArrowRight, ArrowUp, CheckCircle2, Circle, RotateCcw, Timer } from "lucide-react";
import type { Challenge, Result, Signals, VerifyResponse } from "./types";

const tone = (r: Result) => (r === "LIVE" ? "#3dd6a0" : r === "SPOOF" ? "#ff6b7a" : "#f5b94d");
const pct = (v: number) => `${Math.round(v * 100)}%`;

/** Face box + landmarks drawn over the (mirrored) video, using object-fit: cover geometry. */
export function FaceOverlay({ video, data }: { video: HTMLVideoElement | null; data: VerifyResponse | null }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const c = ref.current;
    if (!c) return;
    const dpr = window.devicePixelRatio || 1;
    const cw = c.clientWidth, ch = c.clientHeight;
    c.width = cw * dpr; c.height = ch * dpr;
    const g = c.getContext("2d");
    if (!g) return;
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, cw, ch);
    if (!video || !data?.face_box || !video.videoWidth) return;
    const [iw] = data.image_size;
    const k = video.videoWidth / iw;                                   // sent image -> video pixels
    const s = Math.max(cw / video.videoWidth, ch / video.videoHeight); // object-fit: cover
    const ox = (cw - video.videoWidth * s) / 2, oy = (ch - video.videoHeight * s) / 2;
    const P = (x: number, y: number): [number, number] => [x * k * s + ox, y * k * s + oy];
    const [x, y, w, h] = data.face_box;
    const [px, py] = P(x, y);
    const bw = w * k * s, bh = h * k * s, col = tone(data.result);
    g.strokeStyle = col; g.lineWidth = 2; g.shadowColor = col; g.shadowBlur = 10;
    const L = Math.min(bw, bh) * 0.22;                                 // corner brackets
    for (const [cx, cy, dx, dy] of [[px, py, 1, 1], [px + bw, py, -1, 1], [px, py + bh, 1, -1], [px + bw, py + bh, -1, -1]]) {
      g.beginPath(); g.moveTo(cx, cy + dy * L); g.lineTo(cx, cy); g.lineTo(cx + dx * L, cy); g.stroke();
    }
    g.shadowBlur = 0; g.fillStyle = "#5dd8e8";
    data.landmarks?.forEach(([lx, ly]) => { const [qx, qy] = P(lx, ly); g.beginPath(); g.arc(qx, qy, 3, 0, 7); g.fill(); });
  }, [video, data]);
  return <canvas ref={ref} className="face-overlay" />;
}

const ICON: Record<string, JSX.Element> = {
  TURN_LEFT: <ArrowLeft size={22} />, TURN_RIGHT: <ArrowRight size={22} />,
  LOOK_UP: <ArrowUp size={22} />, LOOK_DOWN: <ArrowDown size={22} />,
};

export function ChallengePanel({ ch, onRestart }: { ch: Challenge | null; onRestart: () => void }) {
  if (!ch || ch.status === "none") {
    return <div className="panel"><div className="panel-head"><div><span className="eyebrow">ACTIVE CHALLENGE</span><h2>Randomised prompt</h2></div></div>
      <p className="muted-p">Challenge is disabled on this server (REQUIRE_CHALLENGE=false).</p></div>;
  }
  const done = ch.status === "passed", expired = ch.status === "expired";
  return <div className="panel challenge">
    <div className="panel-head"><div><span className="eyebrow">ACTIVE CHALLENGE</span><h2>Randomised prompt</h2></div>
      <button className="icon-button" onClick={onRestart} title="New challenge"><RotateCcw size={16} /></button></div>
    <div className={`prompt ${done ? "ok" : expired ? "bad" : ""}`}>
      {done ? <><CheckCircle2 size={22} /><b>Challenge passed</b></>
        : expired ? <b>Challenge expired - press restart</b>
        : <>{ch.current && ICON[ch.current]}<b>{ch.instruction}</b></>}
    </div>
    <div className="steps">{ch.steps.map((s, i) => <span key={i} className={i < ch.index || done ? "done" : i === ch.index ? "now" : ""}>
      {i < ch.index || done ? <CheckCircle2 size={14} /> : <Circle size={14} />} Step {i + 1}</span>)}</div>
    {ch.status === "in_progress" && <div className="timer"><Timer size={13} /> {ch.remaining_s.toFixed(0)}s left
      {!ch.neutral_ok && <em> - face the camera first</em>}</div>}
  </div>;
}

function Bar({ label, value, warn }: { label: string; value: number; warn?: boolean }) {
  return <div className="sig"><span>{label}</span><div className="sigbar"><i className={warn ? "warn" : ""} style={{ width: pct(Math.min(1, value)) }} /></div><b>{pct(value)}</b></div>;
}

export function SignalsPanel({ s }: { s: Signals | null }) {
  const models = s ? Object.entries(s.models) : [];
  return <div className="panel">
    <div className="panel-head"><div><span className="eyebrow">SIGNAL BREAKDOWN</span><h2>Evidence</h2></div>
      <span className="tiny-tag">{s?.detector?.toUpperCase() || "-"}</span></div>
    {models.length === 0 && <p className="muted-p">Waiting for a scored frame.</p>}
    {models.map(([n, v]) => <Bar key={n} label={n} value={v} />)}
    {s?.passive && <>
      <Bar label="Moire / screen grid" value={s.passive.moire} warn />
      <Bar label="Glare / specular" value={s.passive.glare} warn />
    </>}
    {s && models.length > 1 && <Bar label="Model disagreement" value={s.disagreement} warn />}
    {s?.pose && <div className="pose">yaw {s.pose.yaw.toFixed(2)} · pitch {s.pose.pitch.toFixed(2)} · roll {s.pose.roll.toFixed(0)}°</div>}
    {s && s.quality_issues.length > 0 && <div className="chips">{s.quality_issues.map(i => <span key={i}>{i}</span>)}</div>}
  </div>;
}

export function Sparkline({ values, live, spoof }: { values: number[]; live: number; spoof: number }) {
  const W = 300, H = 70;
  const pts = values.map((v, i) => `${values.length < 2 ? 0 : (i / (values.length - 1)) * W},${H - v * H}`).join(" ");
  return <svg viewBox={`0 0 ${W} ${H}`} className="spark" preserveAspectRatio="none">
    <line x1="0" x2={W} y1={H - live * H} y2={H - live * H} className="t-live" />
    <line x1="0" x2={W} y1={H - spoof * H} y2={H - spoof * H} className="t-spoof" />
    {values.length > 1 && <polyline points={pts} fill="none" className="trace" />}
  </svg>;
}
