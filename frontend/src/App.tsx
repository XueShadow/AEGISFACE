import { useCallback, useEffect, useRef, useState } from "react";
import { Activity, Camera, ShieldCheck, ShieldAlert, ShieldQuestion, ScanFace, RefreshCw, Power, CircleDot, Clock3, Cpu, LockKeyhole } from "lucide-react";
import { createSession, getHealth, getHistory, getStats, restartSession, verifyFrame } from "./api";
import { ChallengePanel, FaceOverlay, SignalsPanel, Sparkline } from "./components";
import type { Challenge, Health, HistoryItem, Result, Stats, VerifyResponse } from "./types";

const badge = (result: Result) => result === "LIVE" ? "green" : result === "SPOOF" ? "red" : "amber";
function App() {
  const videoRef = useRef<HTMLVideoElement>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const timerRef = useRef<number | null>(null);
  const busyRef = useRef(false);
  const sessionRef = useRef<string | null>(null);
  const [challenge, setChallenge] = useState<Challenge | null>(null);
  const [running, setRunning] = useState(false);
  const [status, setStatus] = useState("Camera stopped");
  const [result, setResult] = useState<VerifyResponse | null>(null);
  const [health, setHealth] = useState<Health | null>(null);
  const [stats, setStats] = useState<Stats>({ total: 0, live: 0, spoof: 0, uncertain: 0 });
  const [history, setHistory] = useState<HistoryItem[]>([]);
  const [error, setError] = useState("");

  const refresh = useCallback(async () => {
    try {
      const [h, s, rows] = await Promise.all([getHealth(), getStats(), getHistory()]);
      setHealth(h); setStats(s); setHistory(rows);
    } catch { setError("Cannot connect to backend. Start the FastAPI server first."); }
  }, []);

  useEffect(() => { refresh(); const id = window.setInterval(refresh, 8000); return () => window.clearInterval(id); }, [refresh]);

  const stopCamera = useCallback(() => {
    if (timerRef.current) window.clearInterval(timerRef.current);
    timerRef.current = null;
    streamRef.current?.getTracks().forEach(t => t.stop());
    streamRef.current = null;
    if (videoRef.current) videoRef.current.srcObject = null;
    setRunning(false); setStatus("Camera stopped"); sessionRef.current = null;
  }, []);

  const analyze = useCallback(async () => {
    if (busyRef.current || !videoRef.current || videoRef.current.readyState < 2) return;
    busyRef.current = true;
    try {
      const video = videoRef.current;
      const canvas = document.createElement("canvas");
      const scale = Math.min(1, 960 / video.videoWidth);
      canvas.width = Math.round(video.videoWidth * scale);
      canvas.height = Math.round(video.videoHeight * scale);
      const ctx = canvas.getContext("2d");
      if (!ctx) return;
      ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
      const blob = await new Promise<Blob | null>(resolve => canvas.toBlob(resolve, "image/jpeg", 0.82));
      if (!blob) return;
      if (!sessionRef.current) { const sess = await createSession(); sessionRef.current = sess.session_id; setChallenge(sess.challenge); }
      let response: VerifyResponse;
      try { response = await verifyFrame(blob, sessionRef.current); }
      catch (e) {
        if (e instanceof Error && e.message === "SESSION_GONE") { sessionRef.current = null; return; }
        throw e;
      }
      setResult(response); setStatus(response.reason); setChallenge(response.challenge); setError("");
      const [s, rows] = await Promise.all([getStats(), getHistory()]);
      setStats(s); setHistory(rows);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Verification failed");
    } finally { busyRef.current = false; }
  }, []);

  const restart = useCallback(async () => {
    try {
      if (sessionRef.current) { const r = await restartSession(sessionRef.current); setChallenge(r.challenge); }
    } catch { sessionRef.current = null; }
    setResult(null);
  }, []);

  const startCamera = async () => {
    setError(""); setResult(null); sessionRef.current = null; setChallenge(null);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: false, video: { facingMode: "user", width: { ideal: 1280 }, height: { ideal: 720 } }
      });
      streamRef.current = stream;
      if (videoRef.current) { videoRef.current.srcObject = stream; await videoRef.current.play(); }
      setRunning(true); setStatus("Camera active — analyzing frames");
      timerRef.current = window.setInterval(analyze, 700);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Camera permission denied");
    }
  };

  useEffect(() => () => {
    if (timerRef.current) window.clearInterval(timerRef.current);
    streamRef.current?.getTracks().forEach(t => t.stop());
  }, []);

  const current = result?.result || "UNCERTAIN";
  const ResultIcon = current === "LIVE" ? ShieldCheck : current === "SPOOF" ? ShieldAlert : ShieldQuestion;

  return <main className="shell">
    <header className="topbar">
      <div className="brand"><div className="brandmark"><ScanFace size={23}/></div><div><b>AEGIS<span>FACE</span></b><small>BIOMETRIC PRESENTATION ATTACK DETECTION</small></div></div>
      <div className="top-right"><span className={`dot ${health?.pad_model === "ready" ? "online" : "warning"}`}></span><span>{health?.pad_model === "ready" ? "PAD MODEL ONLINE" : "MODEL NOT CONFIGURED"}</span><span className="version">LOCAL / DEV</span></div>
    </header>

    <section className="intro">
      <div><div className="eyebrow"><Activity size={14}/> SECURITY OPERATIONS / LIVE MONITOR</div><h1>Face Liveness <em>Verification</em></h1><p>Presentation attack detection powered by computer vision and deep learning.</p></div>
      <div className="system-pill"><span className="pulse"></span> SYSTEM {health?.status === "ok" ? "OPERATIONAL" : "CONNECTING"}</div>
    </section>

    {error && <div className="error"><ShieldAlert size={17}/>{error}</div>}
    {health?.pad_model !== "ready" && <div className="notice"><ShieldQuestion size={18}/><div><b>Anti-spoof model required</b><p>Camera detection can run, but liveness will remain UNCERTAIN until compatible MiniFASNet ONNX weights are installed (see models/MODEL_SETUP.md). Do not use this build for real access control.</p></div></div>}

    <section className="main-grid">
      <div className="panel camera-panel">
        <div className="panel-head"><div><span className="eyebrow">01 / INPUT SOURCE</span><h2>Live camera feed</h2></div><span className={`live-label ${running ? "active" : ""}`}><CircleDot size={13}/>{running ? "STREAMING" : "STANDBY"}</span></div>
        <div className="camera-frame">
          <video ref={videoRef} autoPlay muted playsInline/>
          {!running && <div className="camera-placeholder"><div className="camera-icon"><Camera size={34}/></div><b>Camera feed offline</b><span>Enable your camera to begin analysis</span></div>}
          <FaceOverlay video={videoRef.current} data={result}/>
          <div className="scan-corners"><i/><i/><i/><i/></div>
          {running && <div className="camera-overlay"><span>● REC</span><span>FRAME ANALYSIS ACTIVE</span></div>}
        </div>
        <div className="camera-controls"><button className="primary" onClick={startCamera} disabled={running}><Camera size={16}/> Start camera</button><button className="secondary" onClick={stopCamera} disabled={!running}><Power size={16}/> Stop camera</button><button className="icon-button" onClick={refresh} title="Refresh system"><RefreshCw size={17}/></button></div>
        <div className="stream-status"><span className="muted">STATUS</span><span>{status}</span></div>
      </div>

      <div className="right-stack">
        <div className="panel result-panel">
          <div className="panel-head"><div><span className="eyebrow">02 / PAD CLASSIFICATION</span><h2>Verification result</h2></div><span className="tiny-tag">TEMPORAL + CHALLENGE</span></div>
          <div className={`result-orb ${badge(current)}`}><ResultIcon size={34}/></div>
          <div className={`result-word ${badge(current)}`}>{result ? current : "WAITING"}</div>
          <p className="result-desc">{result?.reason || "Start the camera to begin verification."}</p>
          <div className="score-line"><span>Live class score</span><b>{result?.live_score == null ? "—" : `${(result.live_score * 100).toFixed(1)}%`}</b></div>
          <div className="progress"><i style={{width: `${(result?.live_score || 0) * 100}%`}}/></div>
          <div className="score-line"><span>Image quality proxy</span><b>{result ? `${(result.face_quality * 100).toFixed(0)}%` : "—"}</b></div>
        </div>
        <div className="panel model-panel">
          <div className="panel-head"><div><span className="eyebrow">03 / ENGINE STATUS</span><h2>AI components</h2></div><Cpu size={18} className="subtle-icon"/></div>
          <div className="component-row"><span>Face detector ({health?.detector_backend || "-"})</span><b className={health?.landmarks ? "good" : "bad"}>{health?.landmarks ? "LANDMARKS" : "NO LANDMARKS"}</b></div>
          {Object.entries(health?.pad_models || {}).map(([n, st]) => <div className="component-row" key={n}><span>{n}</span><b className={st === "ready" ? "good" : "bad"}>{st === "ready" ? "READY" : "MISSING"}</b></div>)}
          <div className="component-row"><span>Challenge policy</span><b className={health?.challenge_required ? "good" : "bad"}>{health?.challenge_required ? "REQUIRED" : "OFF"}</b></div>
          <div className="component-row"><span>Event database</span><b className="good">READY</b></div>
        </div>
      </div>
    </section>

    <section className="side-by-side">
      <ChallengePanel ch={challenge} onRestart={restart}/>
      <SignalsPanel s={result?.signals || null}/>
      <div className="panel">
        <div className="panel-head"><div><span className="eyebrow">SCORE TRACE</span><h2>Fused live score</h2></div><span className="tiny-tag">{result ? `${result.latency_ms} ms` : "-"}</span></div>
        <Sparkline values={result?.trace || []} live={health?.decision_thresholds?.live ?? 0.9} spoof={health?.decision_thresholds?.spoof ?? 0.1}/>
        <div className="legend"><span>- - live threshold</span><span>- - spoof threshold</span></div>
      </div>
    </section>

    <section className="stats-grid">
      <Metric icon={<Activity/>} label="TOTAL ATTEMPTS" value={stats.total}/>
      <Metric icon={<ShieldCheck/>} label="LIVE CLASSIFIED" value={stats.live} tone="green"/>
      <Metric icon={<ShieldAlert/>} label="SPOOF CLASSIFIED" value={stats.spoof} tone="red"/>
      <Metric icon={<ShieldQuestion/>} label="UNCERTAIN" value={stats.uncertain} tone="amber"/>
    </section>

    <section className="panel history-panel">
      <div className="panel-head"><div><span className="eyebrow">04 / AUDIT TRAIL</span><h2>Recent verification attempts</h2></div><button className="text-button" onClick={refresh}><RefreshCw size={14}/> Refresh</button></div>
      <div className="table-wrap"><table><thead><tr><th>REFERENCE</th><th>RESULT</th><th>LIVE SCORE</th><th>IMAGE QUALITY</th><th>CHALLENGE</th><th>LATENCY</th><th>TIME</th></tr></thead>
        <tbody>{history.length === 0 ? <tr><td colSpan={7} className="empty">No verification records yet.</td></tr> : history.map(row => <tr key={row.id}><td className="ref">AF-{String(row.id).padStart(6,"0")}</td><td><span className={`table-badge ${badge(row.result)}`}>{row.result}</span></td><td>{row.live_score == null ? "—" : `${(row.live_score*100).toFixed(1)}%`}</td><td>{(row.face_quality*100).toFixed(0)}%</td><td>{row.challenge_status || "—"}</td><td>{row.latency_ms == null ? "—" : `${Math.round(row.latency_ms)} ms`}</td><td><Clock3 size={13}/> {new Date(row.created_at).toLocaleString()}</td></tr>)}</tbody>
      </table></div>
    </section>
    <footer><span><LockKeyhole size={13}/> LOCAL PROCESSING • NO VIDEO STORAGE</span><span>AEGISFACE AI / DEVELOPMENT BUILD 0.2.0</span></footer>
  </main>;
}
function Metric({icon,label,value,tone=""}:{icon:React.ReactNode,label:string,value:number,tone?:string}) {
  return <div className="metric"><div className={`metric-icon ${tone}`}>{icon}</div><div><small>{label}</small><strong>{value}</strong></div></div>;
}
export default App;
