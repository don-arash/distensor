import { useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { runs as runsApi } from "@distensor/api-client";

export default function NewRunRoute() {
  const navigate = useNavigate();
  const [totalSteps, setTotalSteps] = useState(1000);
  const [dp, setDp] = useState(2);
  const [tp, setTp] = useState(2);
  const [pp, setPp] = useState(1);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const workers = dp * tp * pp;

  async function handleSubmit() {
    setError(null);
    setBusy(true);
    try {
      const run = await runsApi.create({
        total_steps: totalSteps,
        parallel_config: {
          data_parallel: dp,
          tensor_parallel: tp,
          pipeline_parallel: pp,
        },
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
      <div className="page-header">
        <div style={{ display: "flex", alignItems: "center" }}>
          <Link to="/runs" className="back">
            ← Runs
          </Link>
          <h1 style={{ margin: 0 }}>Submit a run</h1>
        </div>
      </div>

      <div className="card" style={{ maxWidth: 560 }}>
        <div className="field" style={{ marginBottom: 20 }}>
          <label
            style={{
              display: "block",
              fontFamily: "var(--font-mono)",
              fontSize: 10,
              fontWeight: 500,
              color: "var(--text-muted)",
              marginBottom: 6,
              textTransform: "uppercase",
              letterSpacing: "0.1em",
            }}
          >
            Total steps
          </label>
          <input
            type="number"
            value={totalSteps}
            onChange={(e) => setTotalSteps(Number(e.target.value))}
          />
        </div>

        <h2>Parallelism</h2>
        <div
          style={{
            display: "grid",
            gridTemplateColumns: "1fr 1fr 1fr",
            gap: 12,
            marginBottom: 16,
          }}
        >
          {[
            { label: "Data parallel", value: dp, set: setDp },
            { label: "Tensor parallel", value: tp, set: setTp },
            { label: "Pipeline parallel", value: pp, set: setPp },
          ].map((item) => (
            <div key={item.label}>
              <label
                style={{
                  display: "block",
                  fontFamily: "var(--font-mono)",
                  fontSize: 10,
                  fontWeight: 500,
                  color: "var(--text-muted)",
                  marginBottom: 6,
                  textTransform: "uppercase",
                  letterSpacing: "0.1em",
                }}
              >
                {item.label}
              </label>
              <input
                type="number"
                value={item.value}
                onChange={(e) => item.set(Number(e.target.value))}
                min={1}
              />
            </div>
          ))}
        </div>

        <div
          style={{
            fontFamily: "var(--font-mono)",
            fontSize: 12,
            color: "var(--text-muted)",
            padding: "12px 16px",
            background: "var(--void)",
            border: "1px solid var(--border)",
            borderRadius: 4,
            marginBottom: 20,
          }}
        >
          Workers required:{" "}
          <span style={{ color: "var(--accent)", fontWeight: 600 }}>
            {workers}
          </span>
          <span style={{ marginLeft: 16 }}>
            ({dp} DP × {tp} TP × {pp} PP)
          </span>
        </div>

        <button
          className="primary"
          onClick={handleSubmit}
          disabled={busy}
          style={{ width: "100%" }}
        >
          {busy ? "Submitting…" : "Submit run"}
        </button>
        {error && <div className="error">{error}</div>}
      </div>
    </>
  );
}
