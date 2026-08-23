const audioInput = document.querySelector("#audioInput");
const dropZone = document.querySelector("#dropZone");
const uploadModeButton = document.querySelector("#uploadModeButton");
const recordModeButton = document.querySelector("#recordModeButton");
const uploadPanel = document.querySelector("#uploadPanel");
const recordPanel = document.querySelector("#recordPanel");
const recordIdle = document.querySelector("#recordIdle");
const startRecordButton = document.querySelector("#startRecordButton");
const stopRecordButton = document.querySelector("#stopRecordButton");
const recordSupportText = document.querySelector("#recordSupportText");
const recordingPanel = document.querySelector("#recordingPanel");
const recordTimer = document.querySelector("#recordTimer");
const waveformCanvas = document.querySelector("#waveformCanvas");
const filePanel = document.querySelector("#filePanel");
const fileName = document.querySelector("#fileName");
const fileMeta = document.querySelector("#fileMeta");
const audioPlayer = document.querySelector("#audioPlayer");
const removeFile = document.querySelector("#removeFile");
const analyzeButton = document.querySelector("#analyzeButton");
const loadingCard = document.querySelector("#loadingCard");
const errorCard = document.querySelector("#errorCard");
const errorText = document.querySelector("#errorText");
const resultsCard = document.querySelector("#resultsCard");
const predictionLabel = document.querySelector("#predictionLabel");
const confidenceLabel = document.querySelector("#confidenceLabel");
const analyzedFile = document.querySelector("#analyzedFile");
const probabilityList = document.querySelector("#probabilityList");
const resetButton = document.querySelector("#resetButton");

const state = {
  IDLE: "IDLE",
  REQUESTING_MIC_PERMISSION: "REQUESTING_MIC_PERMISSION",
  READY: "READY",
  RECORDING: "RECORDING",
  PREVIEW: "PREVIEW",
  ANALYZING: "ANALYZING",
  RESULT: "RESULT",
};

const maxFileSize = 16 * 1024 * 1024;
const minRecordingSeconds = 3;
const maxRecordingSeconds = 30;
const uploadExtensions = ["wav", "mp3", "m4a", "webm", "ogg"];
let selectedFile = null;
let selectedSource = "upload";
let appState = state.IDLE;
let objectUrl = null;
let mediaRecorder = null;
let mediaStream = null;
let audioContext = null;
let analyser = null;
let animationFrameId = null;
let recordingChunks = [];
let recordingStartedAt = 0;
let timerIntervalId = null;
let maxDurationTimeoutId = null;

function formatBytes(bytes) {
  if (bytes < 1024 * 1024) {
    return `${(bytes / 1024).toFixed(1)} KB`;
  }
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function formatTime(totalSeconds) {
  const minutes = Math.floor(totalSeconds / 60).toString().padStart(2, "0");
  const seconds = Math.floor(totalSeconds % 60).toString().padStart(2, "0");
  return `${minutes}:${seconds}`;
}

function chooseRecordingMimeType() {
  const candidates = [
    "audio/webm;codecs=opus",
    "audio/webm",
    "audio/ogg;codecs=opus",
    "audio/ogg",
    "audio/mp4",
  ];
  return candidates.find((type) => MediaRecorder.isTypeSupported(type)) || "";
}

function extensionForMimeType(mimeType) {
  if (mimeType.includes("ogg")) return "ogg";
  if (mimeType.includes("mp4")) return "m4a";
  return "webm";
}

function setState(nextState) {
  appState = nextState;
  startRecordButton.disabled = nextState === state.REQUESTING_MIC_PERMISSION || nextState === state.ANALYZING;
  analyzeButton.disabled = !selectedFile || nextState === state.RECORDING || nextState === state.ANALYZING;
  analyzeButton.textContent = nextState === state.ANALYZING ? "Analyzing voice..." : "Analyze Voice";
  startRecordButton.textContent =
    nextState === state.REQUESTING_MIC_PERMISSION ? "Requesting microphone access..." : "Record Voice";
}

function showError(message) {
  errorText.textContent = message;
  errorCard.classList.remove("hidden");
}

function clearError() {
  errorCard.classList.add("hidden");
}

function hideResults() {
  resultsCard.classList.add("hidden");
  probabilityList.innerHTML = "";
}

function clearObjectUrl() {
  if (objectUrl) {
    URL.revokeObjectURL(objectUrl);
    objectUrl = null;
  }
}

function stopMediaStream() {
  if (mediaStream) {
    mediaStream.getTracks().forEach((track) => track.stop());
    mediaStream = null;
  }
}

function stopVisualization() {
  if (animationFrameId) {
    cancelAnimationFrame(animationFrameId);
    animationFrameId = null;
  }
  if (audioContext) {
    audioContext.close();
    audioContext = null;
  }
}

function clearRecordingTimers() {
  clearInterval(timerIntervalId);
  clearTimeout(maxDurationTimeoutId);
  timerIntervalId = null;
  maxDurationTimeoutId = null;
}

function resetSelection() {
  selectedFile = null;
  selectedSource = "upload";
  audioInput.value = "";
  filePanel.classList.add("hidden");
  recordingPanel.classList.add("hidden");
  recordIdle.classList.remove("hidden");
  clearObjectUrl();
  stopMediaStream();
  stopVisualization();
  clearRecordingTimers();
  audioPlayer.removeAttribute("src");
  audioPlayer.load();
  setState(state.IDLE);
}

function setMode(mode) {
  clearError();
  hideResults();
  resetSelection();

  const isUpload = mode === "upload";
  uploadModeButton.classList.toggle("active", isUpload);
  recordModeButton.classList.toggle("active", !isUpload);
  uploadPanel.classList.toggle("hidden", !isUpload);
  recordPanel.classList.toggle("hidden", isUpload);
  selectedSource = mode;

  if (!isUpload && (!navigator.mediaDevices || !window.MediaRecorder)) {
    startRecordButton.disabled = true;
    recordSupportText.textContent =
      "Voice recording isn't supported by this browser. Please upload an audio file instead.";
  }
}

function validateUploadFile(file) {
  const extension = file.name.split(".").pop().toLowerCase();
  if (!uploadExtensions.includes(extension)) {
    return "Unsupported file type. Please upload a WAV, MP3, M4A, WebM, or OGG file.";
  }
  if (file.size > maxFileSize) {
    return "File is too large. Please upload an audio file under 16 MB.";
  }
  if (file.size === 0) {
    return "The selected file is empty.";
  }
  return "";
}

function showPreview(file, source, label, durationSeconds = null) {
  selectedFile = file;
  selectedSource = source;
  fileName.textContent = label || file.name;
  fileMeta.textContent = `${formatBytes(file.size)} selected`;
  filePanel.classList.remove("hidden");

  clearObjectUrl();
  objectUrl = URL.createObjectURL(file);
  audioPlayer.src = objectUrl;

  audioPlayer.onloadedmetadata = () => {
    const duration = Number.isFinite(audioPlayer.duration) ? audioPlayer.duration : durationSeconds;
    if (Number.isFinite(duration)) {
      fileMeta.textContent = `${formatBytes(file.size)} - ${duration.toFixed(1)} seconds`;
    }
  };

  setState(source === "recording" ? state.PREVIEW : state.READY);
}

function handleUploadFile(file) {
  clearError();
  hideResults();

  const validationMessage = validateUploadFile(file);
  if (validationMessage) {
    resetSelection();
    showError(validationMessage);
    return;
  }

  showPreview(file, "upload", file.name);
}

function drawWaveform() {
  if (!analyser) return;

  const canvasContext = waveformCanvas.getContext("2d");
  const bufferLength = analyser.fftSize;
  const data = new Uint8Array(bufferLength);
  const width = waveformCanvas.width;
  const height = waveformCanvas.height;

  analyser.getByteTimeDomainData(data);
  canvasContext.clearRect(0, 0, width, height);
  canvasContext.fillStyle = "#f0f9fb";
  canvasContext.fillRect(0, 0, width, height);
  canvasContext.lineWidth = 3;
  canvasContext.strokeStyle = "#1468d4";
  canvasContext.beginPath();

  const sliceWidth = width / bufferLength;
  let x = 0;
  for (let i = 0; i < bufferLength; i += 1) {
    const y = (data[i] / 128.0) * (height / 2);
    if (i === 0) {
      canvasContext.moveTo(x, y);
    } else {
      canvasContext.lineTo(x, y);
    }
    x += sliceWidth;
  }

  canvasContext.lineTo(width, height / 2);
  canvasContext.stroke();
  animationFrameId = requestAnimationFrame(drawWaveform);
}

function startTimer() {
  recordingStartedAt = Date.now();
  recordTimer.textContent = "00:00";
  timerIntervalId = setInterval(() => {
    const elapsedSeconds = (Date.now() - recordingStartedAt) / 1000;
    recordTimer.textContent = formatTime(elapsedSeconds);
  }, 250);
  maxDurationTimeoutId = setTimeout(() => {
    if (mediaRecorder && mediaRecorder.state === "recording") {
      mediaRecorder.stop();
    }
  }, maxRecordingSeconds * 1000);
}

async function startRecording() {
  clearError();
  hideResults();

  if (!navigator.mediaDevices || !window.MediaRecorder) {
    showError("Voice recording isn't supported by this browser. Please upload an audio file instead.");
    return;
  }

  setState(state.REQUESTING_MIC_PERMISSION);
  try {
    mediaStream = await navigator.mediaDevices.getUserMedia({ audio: true });
  } catch (error) {
    setState(state.IDLE);
    showError("Microphone access is required to record your voice. Please allow microphone access and try again.");
    return;
  }

  const mimeType = chooseRecordingMimeType();
  recordingChunks = [];
  mediaRecorder = mimeType ? new MediaRecorder(mediaStream, { mimeType }) : new MediaRecorder(mediaStream);

  mediaRecorder.ondataavailable = (event) => {
    if (event.data && event.data.size > 0) {
      recordingChunks.push(event.data);
    }
  };

  mediaRecorder.onstop = () => {
    const recordingDuration = (Date.now() - recordingStartedAt) / 1000;
    const recordedMimeType = mediaRecorder.mimeType || mimeType || "audio/webm";
    const extension = extensionForMimeType(recordedMimeType);
    const blob = new Blob(recordingChunks, { type: recordedMimeType });
    const file = new File([blob], `recording.${extension}`, { type: recordedMimeType });

    clearRecordingTimers();
    stopMediaStream();
    stopVisualization();
    recordingPanel.classList.add("hidden");
    recordIdle.classList.remove("hidden");

    if (recordingDuration < minRecordingSeconds) {
      resetSelection();
      setMode("record");
      showError("Recording is too short. Please record your voice for at least 3 seconds.");
      return;
    }

    showPreview(file, "recording", file.name, recordingDuration);
  };

  audioContext = new AudioContext();
  const source = audioContext.createMediaStreamSource(mediaStream);
  analyser = audioContext.createAnalyser();
  analyser.fftSize = 2048;
  source.connect(analyser);

  recordIdle.classList.add("hidden");
  filePanel.classList.add("hidden");
  recordingPanel.classList.remove("hidden");
  setState(state.RECORDING);
  startTimer();
  drawWaveform();
  mediaRecorder.start();
}

function stopRecording() {
  if (mediaRecorder && mediaRecorder.state === "recording") {
    mediaRecorder.stop();
  }
}

function renderResults(data) {
  predictionLabel.textContent = data.prediction;
  confidenceLabel.textContent = `Confidence: ${data.confidence.toFixed(2)}%`;
  analyzedFile.textContent = `Analyzed file: ${data.filename || selectedFile.name}`;
  probabilityList.innerHTML = "";

  Object.entries(data.probabilities).forEach(([label, value]) => {
    const row = document.createElement("div");
    row.className = "probability-row";
    row.innerHTML = `
      <span>${label}</span>
      <div class="bar-track"><div class="bar-fill" style="width: ${value}%"></div></div>
      <strong>${value.toFixed(2)}%</strong>
    `;
    probabilityList.appendChild(row);
  });

  resultsCard.classList.remove("hidden");
  setState(state.RESULT);
}

async function analyzeVoice() {
  if (!selectedFile) {
    showError("Please select or record an audio file first.");
    return;
  }

  clearError();
  hideResults();
  loadingCard.classList.remove("hidden");
  setState(state.ANALYZING);

  // FormData: do NOT manually set Content-Type header so browser adds boundary
  const formData = new FormData();
  formData.append("audio", selectedFile);
  formData.append("source", selectedSource);

  try {
    const response = await fetch("/predict", {
      method: "POST",
      body: formData,
    });

    const contentType = response.headers.get("content-type") || "";
    let data = null;

    if (contentType.includes("application/json")) {
      try {
        data = await response.json();
      } catch (jsonErr) {
        console.error("Failed to parse JSON response:", jsonErr);
      }
    } else {
      const rawText = await response.text();
      console.error(`Non-JSON response received (HTTP ${response.status}):`, rawText);
    }

    if (!response.ok) {
      const serverError =
        (data && data.error) ||
        (data && data.message) ||
        (response.status >= 500
          ? "Server error. Please try again shortly."
          : `Request error (${response.status}). Please check your audio file.`);
      throw new Error(serverError);
    }

    if (!data || !data.success) {
      throw new Error((data && data.error) || "Unable to process the audio file.");
    }

    renderResults(data);
  } catch (error) {
    console.error("Prediction failed:", error);
    setState(selectedFile ? state.PREVIEW : state.IDLE);
    const userMessage =
      error.message && !error.message.includes("<!DOCTYPE") && !error.message.includes("Unexpected token")
        ? error.message
        : "Server returned an unexpected response. Please try again.";
    showError(userMessage);
  } finally {
    loadingCard.classList.add("hidden");
  }
}

audioInput.addEventListener("change", (event) => {
  const file = event.target.files[0];
  if (file) {
    handleUploadFile(file);
  }
});

dropZone.addEventListener("dragover", (event) => {
  event.preventDefault();
  dropZone.classList.add("dragging");
});

dropZone.addEventListener("dragleave", () => {
  dropZone.classList.remove("dragging");
});

dropZone.addEventListener("drop", (event) => {
  event.preventDefault();
  dropZone.classList.remove("dragging");
  const file = event.dataTransfer.files[0];
  if (file) {
    handleUploadFile(file);
  }
});

uploadModeButton.addEventListener("click", () => setMode("upload"));
recordModeButton.addEventListener("click", () => setMode("record"));
startRecordButton.addEventListener("click", startRecording);
stopRecordButton.addEventListener("click", stopRecording);

removeFile.addEventListener("click", () => {
  const mode = selectedSource;
  resetSelection();
  clearError();
  hideResults();
  if (mode === "recording") {
    setMode("record");
  }
});

resetButton.addEventListener("click", () => {
  resetSelection();
  clearError();
  hideResults();
  window.scrollTo({ top: 0, behavior: "smooth" });
});

analyzeButton.addEventListener("click", analyzeVoice);
setState(state.IDLE);
