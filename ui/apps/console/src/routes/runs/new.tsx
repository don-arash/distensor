import { useState } from "react";
import { useNavigate } from "react-router-dom";
import { runs as runsApi } from "@distensor/api-client";

export default function NewRunRoute() {
  const navigate = useNavigate();
  const [totalSteps, setTotalSteps] = useState(1000);
  const [dp, setDp] = useState(2);
  const [tp, setTp] = useState(2);
  const [pp, setPp] = useState(1);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  async function handleSubmit() {
    setError(null);
    setBusy(true);
    try {
      const run = await runsApi.create({
        total_steps: totalSteps,
        parallel_config: { data_parallel: dp, tensor_parallel: tp, pipeline_parallel: pp },
      });
      navigate(`/runs/${run.id}`);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  return (
    <>
      <h1>Submit a run</h1>
      <div className="card" style={{ maxWidth: 520 }}>
        <div className="field" style={{ marginBottom: 16 }}>
          <label>Total steps</label>
          <input
            type="number"
            value={totalSteps}
            onChange={(e) => setTotalSteps(Number(e.target.value))}
          />
        </div>

        <h2 style={{ marginTop: 24 }}>Parallelism</h2>
        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: 12 }}>
          <div className="field">
            <label>Data parallel</label>
            <input type="number" value={dp} onChange={(e) => setDp(Number(e.target.value))} />
          </div>
          <div className="field">
            <label>Tensor parallel</label>
            <input type="number" value={tp} onChange={(e) => setTp(Number(e.target.value))} />
          </div>
          <div className="field">
            <label>Pipeline parallel</label>
            <input type="number" value={pp} onChange={(e) => setPp(Number(e.target.value))} />
          </div>
        </div>
        <p style={{ color: "var(--text-dim)", fontSize: 12, marginTop: 8 }}>
          Workers needed: <strong>{dp * tp * pp}</strong>
        </p>

        <button
          className="primary"
          style={{ marginTop: 16 }}
          onClick={handleSubmit}
          disabled={busy}
        >
          {busy ? "Submitting…" : "Submit"}
        </button>
        {error && <div className="error">{error}</div>}
      </div>
    </>
  );
}
