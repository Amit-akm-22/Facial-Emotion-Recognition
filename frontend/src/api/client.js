export const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL?.replace(/\/$/, "") || "http://127.0.0.1:8001";

async function parseJsonResponse(response) {
  const text = await response.text();
  let data = null;
  if (text) {
    try {
      data = JSON.parse(text);
    } catch {
      data = { detail: text };
    }
  }
  if (!response.ok) {
    const detail = data?.detail || data?.message || `HTTP ${response.status}`;
    throw new Error(detail);
  }
  return data;
}

export async function fetchHealth() {
  const res = await fetch(`${API_BASE_URL}/api/health`);
  return parseJsonResponse(res);
}

export async function fetchEmotions() {
  const res = await fetch(`${API_BASE_URL}/api/emotions`);
  return parseJsonResponse(res);
}

export async function fetchModelInfo() {
  const res = await fetch(`${API_BASE_URL}/api/model-info`);
  return parseJsonResponse(res);
}

export async function fetchAnalytics() {
  const res = await fetch(`${API_BASE_URL}/api/analytics`);
  return parseJsonResponse(res);
}

export async function predictImage(
  fileOrBlob,
  { assumeCroppedFace = false, includeVisuals = true, includeGradcam = false } = {}
) {
  const formData = new FormData();
  formData.append("file", fileOrBlob, fileOrBlob.name || "frame.jpg");
  formData.append("assume_cropped_face", String(assumeCroppedFace));
  formData.append("include_visuals", String(includeVisuals));
  formData.append("include_gradcam", String(includeGradcam));

  const res = await fetch(`${API_BASE_URL}/api/predict`, {
    method: "POST",
    body: formData,
  });
  return parseJsonResponse(res);
}

export async function generateGradcam(
  fileOrBlob,
  { assumeCroppedFace = false, targetEmotion = "" } = {}
) {
  const formData = new FormData();
  formData.append("file", fileOrBlob, fileOrBlob.name || "image.jpg");
  formData.append("assume_cropped_face", String(assumeCroppedFace));
  if (targetEmotion) {
    formData.append("target_emotion", targetEmotion);
  }

  const res = await fetch(`${API_BASE_URL}/api/gradcam`, {
    method: "POST",
    body: formData,
  });
  return parseJsonResponse(res);
}

export function buildArtifactUrl(relativeUrl) {
  if (!relativeUrl) return "";
  if (relativeUrl.startsWith("http")) return relativeUrl;
  return `${API_BASE_URL}${relativeUrl}`;
}
