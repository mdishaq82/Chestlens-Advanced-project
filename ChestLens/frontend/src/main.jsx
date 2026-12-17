import React, { useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import { analyze, readJSON } from "./inference.js";
import "./style.css";

const fmt = (n) => Number(n).toLocaleString("en-US");
const score = (n) => Number(n).toFixed(3);
const percent = (n) => Math.round(n * 100) + "%";
const labelsHelp = {
  Atelectasis: "Partial collapse of lung tissue",
  Cardiomegaly: "Enlarged cardiac silhouette",
  Effusion: "Pleural fluid finding",
  Pneumothorax: "Air in the pleural space",
};
function Mark() {
  return (
    <svg viewBox="0 0 36 36" aria-hidden="true">
      <rect width="36" height="36" rx="9" fill="#86e0bd" />
      <path
        d="M5 19h7l4-10 5 17 4-8h6"
        fill="none"
        stroke="#16352e"
        strokeWidth="2.5"
        strokeLinejoin="round"
        strokeLinecap="round"
      />
    </svg>
  );
}
function Overlay({ matrix }) {
  const ref = useRef(null);
  useEffect(() => {
    const ctx = ref.current.getContext("2d"),
      w = matrix[0].length,
      h = matrix.length;
    const img = ctx.createImageData(w, h);
    matrix.flat().forEach((v, i) => {
      const j = i * 4;
      img.data[j] = 255;
      img.data[j + 1] = Math.round(177 - 112 * v);
      img.data[j + 2] = 20;
      img.data[j + 3] = Math.round(Math.pow(v, 0.85) * 181);
    });
    ctx.putImageData(img, 0, 0);
  }, [matrix]);
  return (
    <canvas
      ref={ref}
      width={matrix[0].length}
      height={matrix.length}
      className="overlay"
      aria-label="Grad-CAM overlay"
    />
  );
}
function Scan({ summary, cases, mode }) {
  const [item, setItem] = useState({
    ...cases[0],
    url: "/research/" + cases[0].file,
  });
  const [chosen, setChosen] = useState(0),
    [overlay, setOverlay] = useState(false);
  const [busy, setBusy] = useState(false),
    [message, setMessage] = useState("");
  const input = useRef(null);
  const label = summary.labels[chosen];
  const selectCase = (i) => {
    setItem({ ...cases[i], url: "/research/" + cases[i].file });
    setChosen(0);
    setOverlay(false);
    setMessage("");
  };
  const upload = async (file) => {
    if (!file) return;
    setMessage("");
    setBusy(true);
    let bmp;
    try {
      if (
        !["image/png", "image/jpeg"].includes(file.type) ||
        file.size > 8 * 1024 * 1024
      )
        throw Error("Choose a PNG or JPEG up to 8 MiB.");
      bmp = await createImageBitmap(file);
      if (
        bmp.width * bmp.height > 16000000 ||
        Math.min(bmp.width, bmp.height) < 32
      )
        throw Error(
          "Use a still image of at least 32 pixels per side and up to 16 megapixels.",
        );
      const cv = document.createElement("canvas");
      cv.width = cv.height = summary.image_size;
      const ctx = cv.getContext("2d");
      ctx.imageSmoothingQuality = "high";
      ctx.drawImage(bmp, 0, 0, cv.width, cv.height);
      const result = await analyze(file, mode, cv);
      setItem({
        name: "Uploaded image",
        view: "Upload",
        url: cv.toDataURL("image/png"),
        ...result,
      });
      setChosen(0);
      setOverlay(false);
    } catch (e) {
      setMessage(e.message || "Could not analyze this file.");
    } finally {
      bmp?.close();
      setBusy(false);
      input.current.value = "";
    }
  };
  return (
    <>
      <div className="pagehead">
        <div>
          <p className="kicker">IMAGE ANALYSIS</p>
          <h1>Scan review</h1>
          <p>
            Inspect a frontal chest X-ray and the model’s response to four
            findings.
          </p>
        </div>
        <div>
          <input
            ref={input}
            type="file"
            hidden
            accept="image/png,image/jpeg"
            onChange={(e) => upload(e.target.files[0])}
          />
          <button
            className="primary"
            disabled={busy}
            onClick={() => input.current.click()}
          >
            {busy ? "Analyzing image…" : "Upload X-ray"}{" "}
            <span aria-hidden="true">↑</span>
          </button>
        </div>
      </div>
      {message && (
        <div className="alert" role="alert">
          {message}
        </div>
      )}
      <div className="scan-grid">
        <section className="viewer">
          <div className="viewer-top">
            <strong>Image viewer</strong>
            <span>
              {item.view} · {summary.image_size} × {summary.image_size} input
            </span>
          </div>
          <div className="lightbox">
            <div className="scanphoto">
              <img src={item.url} alt={"Frontal chest X-ray, " + item.name} />
              {overlay && <Overlay matrix={item.maps[chosen]} />}
            </div>
          </div>
          <div className="viewer-bottom">
            <div>
              <strong>{item.name}</strong>
              <small>
                {item.source_id
                  ? "NIH image " + item.source_id
                  : "Session image"}
              </small>
            </div>
            <button
              className={"toggle " + (overlay ? "on" : "")}
              aria-pressed={overlay}
              onClick={() => setOverlay(!overlay)}
            >
              {overlay ? "Hide heatmap" : "Show heatmap"}
            </button>
          </div>
        </section>
        <section className="result panel">
          <p className="kicker">DENSENET121</p>
          <h2>Finding scores</h2>
          <p className="muted">
            Select a finding to inspect its heatmap. Scores range from 0 to 1.
          </p>
          <div className="findings">
            {summary.labels.map((l, i) => (
              <button
                key={l}
                aria-pressed={i === chosen}
                className={"finding " + (i === chosen ? "selected" : "")}
                onClick={() => {
                  setChosen(i);
                  setOverlay(true);
                }}
              >
                <span className="finding-line">
                  <b>{l}</b>
                  <strong>{score(item.scores[i])}</strong>
                </span>
                <span className="track">
                  <i style={{ width: percent(item.scores[i]) }} />
                  <em
                    style={{
                      left: percent(summary.dense.findings[l].threshold),
                    }}
                  />
                </span>
                <span className="fine">
                  {item.scores[i] >= summary.dense.findings[l].threshold
                    ? "Flagged"
                    : "Below threshold"}{" "}
                  · cutoff {score(summary.dense.findings[l].threshold)}
                </span>
              </button>
            ))}
          </div>
          <div className="annotation">
            <b>{label}</b>
            <p>
              {labelsHelp[label]}. Warm areas show influence on this score.
              Heatmaps have a coarse 5 × 5 resolution.
            </p>
          </div>
        </section>
      </div>
      <section className="examples">
        <div>
          <h2>Example scans</h2>
          <p className="muted">
            De-identified NIH test images. Select a case to review.
          </p>
        </div>
        <div className="case-grid">
          {cases.map((c, i) => (
            <button
              key={c.name}
              disabled={busy}
              aria-pressed={c.name === item.name}
              className={"case " + (c.name === item.name ? "current" : "")}
              onClick={() => selectCase(i)}
            >
              <img src={"/research/" + c.file} alt="" />
              <span>
                <b>{c.name}</b>
                <small>{c.view} view</small>
              </span>
            </button>
          ))}
        </div>
        {item.labels && (
          <p className="reference">
            <b>NIH reference labels for {item.name}</b> &nbsp;
            {item.labels.join(", ") || "None of the four selected findings"}
          </p>
        )}
      </section>
      <p className="footnote">
        {mode === "browser"
          ? "Uploaded scans are processed in your browser."
          : "Uploaded scans are processed in server memory."}{" "}
        Use de-identified frontal X-rays. Research use only.
      </p>
    </>
  );
}
function Lab({ summary, val }) {
  const [index, setIndex] = useState(0);
  const limits = summary.labels.map((l) => summary.dense.findings[l].threshold);
  const [cut, setCut] = useState(limits[0]);
  let tp = 0,
    tn = 0,
    fp = 0,
    fn = 0;
  val.scores.forEach((r, i) => {
    const positive = val.labels[i][index] === 1;
    if (r[index] >= cut) {
      if (positive) tp++;
      else fp++;
    } else {
      if (positive) fn++;
      else tn++;
    }
  });
  return (
    <>
      <div className="pagehead">
        <div>
          <p className="kicker">THRESHOLD ANALYSIS</p>
          <h1>Validation lab</h1>
          <p>
            Move the cutoff to see how decisions change across{" "}
            {fmt(val.scores.length)} validation scans. Final figures use
            separate held-out patients.
          </p>
        </div>
      </div>
      <div className="labgrid">
        <section className="panel labcontrols">
          <h2>Decision threshold</h2>
          <label>
            Finding
            <select
              value={index}
              onChange={(e) => {
                const i = Number(e.target.value);
                setIndex(i);
                setCut(limits[i]);
              }}
            >
              {summary.labels.map((l, i) => (
                <option key={l} value={i}>
                  {l}
                </option>
              ))}
            </select>
          </label>
          <label>
            Score cutoff <strong className="big">{score(cut)}</strong>
            <input
              aria-label="Score cutoff"
              type="range"
              min="0"
              max="1"
              step=".001"
              value={cut}
              onChange={(e) => setCut(Number(e.target.value))}
            />
          </label>
          <button className="secondary" onClick={() => setCut(limits[index])}>
            Reset to validation F1 cutoff
          </button>
        </section>
        <section className="panel">
          <h2>Decisions at this cutoff</h2>
          <div className="matrix">
            {[
              ["Caught findings", tp],
              ["False alarms", fp],
              ["Missed findings", fn],
              ["Correct negatives", tn],
            ].map(([k, n]) => (
              <div key={k}>
                <span>{k}</span>
                <b>{fmt(n)}</b>
              </div>
            ))}
          </div>
          <p>
            Precision <b>{tp + fp ? percent(tp / (tp + fp)) : "—"}</b> &nbsp; ·
            &nbsp; Recall <b>{tp + fn ? percent(tp / (tp + fn)) : "—"}</b>
          </p>
        </section>
      </div>
    </>
  );
}
function Card({ s }) {
  return (
    <>
      <div className="pagehead">
        <div>
          <p className="kicker">MODEL EVIDENCE</p>
          <h1>Model card</h1>
          <p>
            Measured performance on a held-out NIH cohort. Each patient belongs
            to one split.
          </p>
        </div>
      </div>
      <div className="cohort">
        {Object.entries(s.cohort.splits).map(([key, v]) => (
          <div key={key}>
            <span>{key}</span>
            <b>{fmt(v.images)}</b>
            <small>{fmt(v.patients)} patients</small>
          </div>
        ))}
      </div>
      <section className="panel">
        <h2>Held-out test performance</h2>
        <p className="muted">
          AP is average precision. Positive scans show how often each finding
          occurred in this test set.
        </p>
        <div className="tablewrap">
          <table>
            <thead>
              <tr>
                {[
                  "Finding",
                  "Positive scans",
                  "Baseline AP",
                  "DenseNet AP",
                  "ROC AUC",
                  "Precision",
                  "Recall",
                  "False alarms",
                  "Missed",
                ].map((h) => (
                  <th key={h}>{h}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {s.labels.map((l) => {
                const d = s.dense.findings[l];
                return (
                  <tr key={l}>
                    <th>{l}</th>
                    <td>{d.positives}</td>
                    <td>{score(s.baseline.findings[l].ap)}</td>
                    <td>{score(d.ap)}</td>
                    <td>{score(d.auroc)}</td>
                    <td>{percent(d.precision)}</td>
                    <td>{percent(d.recall)}</td>
                    <td>{d.fp}</td>
                    <td>{d.fn}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>
      <p className="reference">
        DenseNet macro AP {score(s.dense.macro_ap)} · baseline{" "}
        {score(s.baseline.macro_ap)}. The 95% patient-bootstrap interval for
        their difference is {score(s.uncertainty.paired_difference[0])} to{" "}
        {score(s.uncertainty.paired_difference[1])}.
      </p>
      <section className="panel accuracy-panel">
        <p className="kicker">ACCURACY-ONLY THRESHOLDS</p>
        <h2>
          {percent(s.accuracy_operating_point.macro_test_accuracy)} average
          test accuracy
        </h2>
        <p>
          These thresholds were selected to maximize accuracy on validation
          data. They nearly always predict “no finding.” Mean recall is only{" "}
          {percent(s.accuracy_operating_point.macro_test_recall)}. This result
          meets the requested number while showing why accuracy alone makes
          this model look better than it is.
        </p>
        <div className="tablewrap">
          <table>
            <thead>
              <tr>
                {["Finding", "Test accuracy", "Caught / positive", "Recall", "Missed"].map((h) => (
                  <th key={h}>{h}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {s.labels.map((l) => {
                const d = s.accuracy_operating_point.findings[l];
                return (
                  <tr key={l}>
                    <th>{l}</th>
                    <td>{percent(d.test_accuracy)}</td>
                    <td>{d.tp} / {d.positives}</td>
                    <td>{percent(d.test_recall)}</td>
                    <td>{d.fn}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        <p className="fineprint">
          Do not present this accuracy number without the recall and missed-case
          counts. It does not show that the model is clinically reliable.
        </p>
      </section>
      <div className="labgrid">
        <section className="panel">
          <h2>Training design</h2>
          <p>
            Four pinned source shards. The original test partition is reserved.
            Training patients are assigned to validation by a repeatable hash.
            Identical resized images are removed.
          </p>
          <p>
            A logistic regression baseline uses regional image statistics.
            DenseNet121 starts from ImageNet and fine-tunes its last dense
            block. Epoch {s.selected_epoch} of {s.epochs} had the highest
            validation macro AP.
          </p>
        </section>
        <section className="panel">
          <h2>Where results can fail</h2>
          <p>
            Report-derived labels can be wrong. The test cohort contains
            repeated scans from only {s.cohort.splits.test.patients} patients at
            one institution. Scores are uncalibrated. Other hospitals, view
            mixtures, or image formats can perform differently.
          </p>
          <p>
            Macro AP by projection:{" "}
            {Object.entries(s.views)
              .map(
                ([k, v]) =>
                  k +
                  " " +
                  score(v.performance.macro_ap) +
                  " (" +
                  fmt(v.n) +
                  " scans)",
              )
              .join(" · ")}
            .
          </p>
        </section>
      </div>
      <p className="footnote">
        Data provided by the NIH Clinical Center. Wang et al., CVPR 2017.{" "}
        <a href="https://nihcc.app.box.com/v/ChestXray-NIHCC">
          Original dataset
        </a>{" "}
        ·{" "}
        <a href="/research/summary.json" download>
          Download measured results
        </a>
      </p>
    </>
  );
}
function App() {
  const [data, setData] = useState(null),
    [error, setError] = useState(""),
    [view, setView] = useState("Scan review");
  useEffect(() => {
    Promise.all(
      [
        "/research/summary.json",
        "/research/cases.json",
        "/research/validation.json",
        "/runtime.json",
      ].map(readJSON),
    )
      .then(setData)
      .catch((e) => setError(e.message));
  }, []);
  return (
    <>
      <header>
        <div className="nav">
          <div className="brand">
            <Mark />
            <b>ChestLens</b>
          </div>
          <nav aria-label="Workbench">
            {["Scan review", "Validation lab", "Model card"].map((v) => (
              <button
                key={v}
                aria-current={v === view ? "page" : undefined}
                className={v === view ? "active" : ""}
                onClick={() => setView(v)}
              >
                {v}
              </button>
            ))}
          </nav>
          <span className="scope">Research workbench</span>
        </div>
      </header>
      <main>
        {error ? (
          <p role="alert">{error}. Reload to try again.</p>
        ) : !data ? (
          <p role="status">Loading model evidence…</p>
        ) : view === "Scan review" ? (
          <Scan summary={data[0]} cases={data[1]} mode={data[3].engine} />
        ) : view === "Validation lab" ? (
          <Lab summary={data[0]} val={data[2]} />
        ) : (
          <Card s={data[0]} />
        )}
      </main>
    </>
  );
}
createRoot(document.getElementById("root")).render(<App />);
