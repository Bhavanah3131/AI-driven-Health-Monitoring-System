let bpmInterval = null;
let lastBpm = null;
let sameBpmCount = 0;
const pauseThreshold = 5;

// elements
const startBtn = document.getElementById("start-btn");
const toggleSearchBtn = document.getElementById("toggle-search-btn");
const togglePlotBtn = document.getElementById("toggle-plot-btn");
const downloadCsvBtn = document.getElementById("download-csv-btn");
const askBtn = document.getElementById("ask-suggestion");
const clearBtn = document.getElementById("clear-suggestion");

const bpmEl = document.getElementById("bpm");
const spo2El = document.getElementById("spo2");
const stressEl = document.getElementById("stress");
const healthEl = document.getElementById("health_score");
const suggestionBox = document.getElementById("suggestion-box");
const handWarning = document.getElementById("hand-warning");

// attach basic control handlers
startBtn.addEventListener("click", async () => {
  startBtn.classList.toggle("on");
  await fetch("/start");
  if (!bpmInterval) startPolling();
});

toggleSearchBtn.addEventListener("click", async () => {
  toggleSearchBtn.classList.toggle("on");
  await fetch("/toggle_search");
});

togglePlotBtn.addEventListener("click", async () => {
  togglePlotBtn.classList.toggle("on");
  await fetch("/toggle_plot");
});

downloadCsvBtn.addEventListener("click", () => {
  window.location.href = "/download_csv";
});

askBtn.addEventListener("click", askSuggestion);
clearBtn.addEventListener("click", clearSuggestion);

function startPolling() {
  bpmInterval = setInterval(() => {
    fetchVitals();
    fetchHandWarning();  // Poll hand detection status every second
  }, 1000);
}

async function fetchVitals() {
  try {
    const bpmRes = await fetch("/get_bpm");
    const bpmJson = await bpmRes.json();
    const bpmValue = parseInt(bpmJson.bpm);
    const bpmText = isNaN(bpmValue) ? "--" : bpmValue;
    bpmEl.innerText = `${bpmText} BPM`;

    if (bpmText === "--") {
      sameBpmCount = pauseThreshold;
      spo2El.innerText = `-- %`;
      stressEl.innerText = `--`;
      healthEl.innerText = `--`;
      return;
    }

    if (bpmValue === lastBpm) {
      sameBpmCount++;
    } else {
      sameBpmCount = 0;
      lastBpm = bpmValue;
    }

    if (bpmValue === 0) {
      spo2El.innerText = `0 %`;
      stressEl.innerText = `--`;
      healthEl.innerText = `--`;
      return;
    }

    if (sameBpmCount < pauseThreshold) {
      // spo2
      const spo2Res = await fetch("/get_spo2");
      const spo2Json = await spo2Res.json();
      spo2El.innerText = `${spo2Json.spo2} %`;

      // preds
      const predRes = await fetch("/predict_health");
      const predJson = await predRes.json();
      stressEl.innerText = `${predJson.stress}`;
      healthEl.innerText = `${predJson.health_score}`;
    } else {
      spo2El.innerText = `-- %`;
      stressEl.innerText = `--`;
      healthEl.innerText = `--`;
    }
  } catch (e) {
    console.warn("fetchVitals error:", e);
  }
}

// New function to fetch hand warning status
async function fetchHandWarning() {
  try {
    const res = await fetch("/get_hand_warning");
    const data = await res.json();
    if (data.hand_detected) {
      handWarning.innerText = "⚠️ Hand detected! Please remove hand from face.";
    } else {
      handWarning.innerText = "";
    }
  } catch (e) {
    console.warn("fetchHandWarning error:", e);
    handWarning.innerText = "";  // clear on error too
  }
}

// ask AI suggestion
async function askSuggestion() {
  suggestionBox.innerText = "Generating suggestion...";
  try {
    const res = await fetch("/get_ai_suggestion");
    if (!res.ok) {
      const err = await res.json();
      suggestionBox.innerText = err.error || "Failed to fetch suggestion.";
      return;
    }
    const data = await res.json();
    const s = data.suggestion;
    // try to format nicely
    if (s.summary || s.suggestions) {
      let out = "";
      if (s.summary) out += `Summary: ${s.summary}\n\n`;
      if (s.suggestions && Array.isArray(s.suggestions)) {
        s.suggestions.forEach(item => {
          out += `• ${item.meal || ""} — ${item.food || ""} (${item.portion || ""})\n  Reason: ${item.reason || ""}\n\n`;
        });
      } else if (s.raw) {
        out += s.raw;
      } else {
        out += JSON.stringify(s, null, 2);
      }
      suggestionBox.innerText = out.trim();
    } else if (s.raw) {
      suggestionBox.innerText = s.raw;
    } else {
      suggestionBox.innerText = JSON.stringify(s, null, 2);
    }
  } catch (e) {
    suggestionBox.innerText = "Error fetching suggestion.";
    console.error(e);
  }
}

function clearSuggestion() {
  suggestionBox.innerText = "No suggestions yet.";
}
