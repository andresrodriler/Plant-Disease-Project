// Leaf Check demo page (owner: Solorio)
// Talks to the FastAPI app in main.py: GET /crops and POST /predict/{crop}.

// Where the API lives. Your Mac for now; change this to the Render address after deploying,
// for example "https://plant-disease-api.onrender.com" (no slash at the end).
const API_URL = "http://127.0.0.1:8000";

const MAX_UPLOAD_MB = 5;     // same limit as main.py
const SHRINK_TO_PX = 1280;   // phone photos are shrunk before upload; the model only needs 224 px
const SLOW_MS = 4000;        // after this long, explain that the server may be waking up

const els = {
  form: document.getElementById("form"),
  crops: document.getElementById("crops"),
  camera: document.getElementById("camera"),
  library: document.getElementById("library"),
  preview: document.getElementById("preview"),
  photoEmpty: document.getElementById("photo-empty"),
  check: document.getElementById("check"),
  status: document.getElementById("status"),
  result: document.getElementById("result"),
  verdict: document.getElementById("verdict"),
  predictions: document.getElementById("predictions"),
};

let selectedCrop = null;
let selectedFile = null;

// ---------------------------------------------------------------- helpers

function setStatus(text, isError = false) {
  els.status.textContent = text;
  els.status.classList.toggle("error", isError);
}

function updateCheckButton() {
  els.check.disabled = !(selectedCrop && selectedFile);
}

// fetch() that shows "waking up the server" if it's slow (Render's free tier sleeps when idle)
async function fetchWithWakeNote(url, options) {
  const timer = setTimeout(() => {
    setStatus("Waking up the server… the first check after a break can take up to a minute.");
  }, SLOW_MS);
  try {
    return await fetch(url, options);
  } finally {
    clearTimeout(timer);
  }
}

// Turn the API's error response into a sentence for the page
async function errorMessage(response) {
  try {
    const body = await response.json();
    if (typeof body.detail === "string") return body.detail;
  } catch (_) { /* not JSON */ }
  return `Something went wrong (error ${response.status}). Please try again.`;
}

// Shrink big photos in the browser so uploads are fast and stay under the size limit.
// Falls back to the original file if the browser can't read it.
async function shrinkPhoto(file) {
  try {
    const bitmap = await createImageBitmap(file);
    const scale = Math.min(1, SHRINK_TO_PX / Math.max(bitmap.width, bitmap.height));
    if (scale === 1 && file.size < 1.5 * 1024 * 1024) return file;
    const canvas = document.createElement("canvas");
    canvas.width = Math.round(bitmap.width * scale);
    canvas.height = Math.round(bitmap.height * scale);
    canvas.getContext("2d").drawImage(bitmap, 0, 0, canvas.width, canvas.height);
    const blob = await new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.9));
    return blob ? new File([blob], "leaf.jpg", { type: "image/jpeg" }) : file;
  } catch (_) {
    return file;
  }
}

// ---------------------------------------------------------------- crops

async function loadCrops() {
  setStatus("Connecting to the server…");
  try {
    const response = await fetchWithWakeNote(`${API_URL}/crops`);
    if (!response.ok) throw new Error(await errorMessage(response));
    const { crops } = await response.json();
    els.crops.innerHTML = "";
    for (const crop of crops) {
      const label = document.createElement("label");
      label.className = "crop";
      label.innerHTML = `
        <input type="radio" name="crop" value="${crop.name}" ${crop.available ? "" : "disabled"}>
        <span>${crop.name}${crop.available ? "" : "<small>coming soon</small>"}</span>`;
      els.crops.appendChild(label);
    }
    setStatus("");
  } catch (err) {
    els.crops.innerHTML = '<span class="muted">Couldn\'t load crops.</span>';
    setStatus(`Can't reach the server at ${API_URL}. Is it running? Then reload this page.`, true);
  }
}

els.crops.addEventListener("change", (event) => {
  selectedCrop = event.target.value;
  els.result.hidden = true;
  updateCheckButton();
});

// ---------------------------------------------------------------- photo

async function handlePhoto(event) {
  const file = event.target.files[0];
  event.target.value = ""; // so choosing the same photo again still triggers this
  if (!file) return;
  els.result.hidden = true;

  if (!file.type.startsWith("image/")) {
    setStatus("That file isn't a photo. Try a JPG or PNG.", true);
    return;
  }
  const shrunk = await shrinkPhoto(file);
  if (shrunk.size > MAX_UPLOAD_MB * 1024 * 1024) {
    setStatus(`That photo is too large. The limit is ${MAX_UPLOAD_MB} MB.`, true);
    return;
  }

  selectedFile = shrunk;
  els.preview.src = URL.createObjectURL(shrunk);
  els.preview.hidden = false;
  els.photoEmpty.hidden = true;
  setStatus("");
  updateCheckButton();
}

els.camera.addEventListener("change", handlePhoto);
els.library.addEventListener("change", handlePhoto);

// ---------------------------------------------------------------- predict

function showResult(data) {
  const top = data.predictions[0];
  const percent = (p) => `${Math.round(p.confidence * 100)}%`;

  if (data.sure) {
    const healthy = top.label.toLowerCase() === "healthy";
    els.verdict.className = "verdict sure";
    els.verdict.innerHTML = healthy
      ? `<strong>Looks healthy</strong>${percent(top)} confident`
      : `<strong>Most likely: ${top.label}</strong>${percent(top)} confident`;
  } else {
    els.verdict.className = "verdict unsure";
    els.verdict.innerHTML = `<strong>Not sure</strong>${data.message}`;
  }

  els.predictions.innerHTML = "";
  for (const p of data.predictions) {
    const li = document.createElement("li");
    li.innerHTML = `
      <div class="row"><span>${p.label}</span><span>${percent(p)}</span></div>
      <div class="bar"><div class="fill" style="width:${p.confidence * 100}%"></div></div>`;
    els.predictions.appendChild(li);
  }
  els.result.hidden = false;
}

els.form.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (!selectedCrop || !selectedFile) return;

  els.check.disabled = true;
  els.result.hidden = true;
  setStatus("Checking the leaf…");

  const form = new FormData();
  form.append("file", selectedFile, selectedFile.name || "leaf.jpg");

  try {
    const response = await fetchWithWakeNote(`${API_URL}/predict/${selectedCrop}`, {
      method: "POST",
      body: form,
    });
    if (!response.ok) {
      setStatus(await errorMessage(response), true);
      return;
    }
    showResult(await response.json());
    setStatus("");
  } catch (err) {
    setStatus(`Can't reach the server at ${API_URL}. Is it running?`, true);
  } finally {
    updateCheckButton();
  }
});

loadCrops();
