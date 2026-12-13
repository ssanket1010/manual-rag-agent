const byId = (id) => document.getElementById(id);
const form = byId("ask-form");
const questionInput = byId("question");
const askButton = byId("ask-button");
const indexStatus = byId("index-status");
const requestStatus = byId("request-status");
const result = byId("result");
const references = byId("references");
const error = byId("error");
const uploadForm = byId("upload-form");
const pdfInput = byId("pdf-file");
const uploadButton = byId("upload-button");
const uploadStatus = byId("upload-status");
const uploadError = byId("upload-error");

const toolNames = {
  search_manuals: "Manual search",
  calculate: "Calculator",
  convert_units: "Unit conversion",
};

async function checkIndex() {
  try {
    const response = await fetch("/health");
    if (!response.ok) throw new Error();
    const { indexed_chunks: chunks } = await response.json();
    indexStatus.textContent = chunks
      ? `Index ready · ${chunks} ${chunks === 1 ? "passage" : "passages"}`
      : "Upload a PDF to start";
    indexStatus.dataset.ready = String(chunks > 0);
  } catch {
    indexStatus.textContent = "Index unavailable";
    indexStatus.dataset.ready = "false";
  }
}

function showAnswer(data) {
  byId("result-heading").textContent = data.abstained ? "No answer found" : "Answer";
  byId("answer").textContent = data.answer;
  result.hidden = false;

  const sources = byId("sources");
  sources.replaceChildren();
  for (const citation of data.citations) {
    const passage = data.retrieved.find(
      (entry) => citation === `[${entry.source} p.${entry.page}]`,
    );
    const summary = document.createElement("summary");
    summary.textContent = citation.slice(1, -1);

    const detail = document.createElement("details");
    detail.className = "source";
    detail.append(summary);
    if (passage) {
      const excerpt = document.createElement("p");
      excerpt.className = "excerpt";
      excerpt.textContent = passage.text;
      detail.append(excerpt);
    }
    sources.append(detail);
  }
  if (!sources.childElementCount) {
    const message = document.createElement("p");
    message.textContent = "No pages were cited for this question.";
    sources.append(message);
  }

  const toolList = byId("tool-list");
  toolList.replaceChildren();
  for (const name of new Set(data.tool_calls)) {
    const item = document.createElement("li");
    item.textContent = Object.hasOwn(toolNames, name) ? toolNames[name] : name;
    toolList.append(item);
  }
  byId("tools").hidden = !toolList.childElementCount;
  references.hidden = false;
}

questionInput.addEventListener("input", () => questionInput.setCustomValidity(""));

byId("examples").addEventListener("click", (event) => {
  const button = event.target.closest("button");
  if (!button) return;
  questionInput.value = button.textContent;
  questionInput.setCustomValidity("");
  questionInput.focus();
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (askButton.disabled) return;
  const question = questionInput.value.trim();
  if (!question) {
    questionInput.setCustomValidity("Enter a question about the manuals.");
    questionInput.reportValidity();
    return;
  }

  askButton.disabled = true;
  byId("ask-label").textContent = "Searching…";
  requestStatus.textContent = "Finding relevant pages and preparing an answer.";
  result.hidden = true;
  references.hidden = true;
  error.hidden = true;
  try {
    const response = await fetch("/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
    }).catch(() => {
      throw new Error("Could not reach the API. Check that the local server is running.");
    });
    const data = await response.json().catch(() => null);
    if (!response.ok || !data) {
      throw new Error(typeof data?.detail === "string" ? data.detail : "The request failed. Try again.");
    }
    showAnswer(data);
    requestStatus.textContent = "Response ready.";
  } catch (failure) {
    error.textContent = failure.message;
    error.hidden = false;
    requestStatus.textContent = "";
  } finally {
    askButton.disabled = false;
    byId("ask-label").textContent = "Ask the agent";
  }
});

uploadForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (uploadButton.disabled || !pdfInput.files.length) return;
  uploadError.hidden = true;
  uploadStatus.hidden = true;
  const file = pdfInput.files[0];
  if (!file.name.toLowerCase().endsWith(".pdf") || file.size > 20 * 1024 * 1024) {
    uploadError.textContent = "Choose a PDF that is no larger than 20 MiB.";
    uploadError.hidden = false;
    return;
  }

  const body = new FormData(uploadForm);
  pdfInput.disabled = true;
  uploadButton.disabled = true;
  uploadButton.textContent = "Indexing…";
  uploadStatus.textContent = `Indexing ${file.name}…`;
  uploadStatus.hidden = false;
  try {
    const response = await fetch("/upload", { method: "POST", body });
    const data = await response.json().catch(() => null);
    if (!response.ok || !data) {
      throw new Error(typeof data?.detail === "string" ? data.detail : "The upload failed. Try again.");
    }
    uploadStatus.textContent = data.already_indexed
      ? `${data.filename} is already searchable.`
      : `${data.filename} is ready. You can ask about it now.`;
    uploadForm.reset();
    await checkIndex();
  } catch (failure) {
    uploadStatus.hidden = true;
    uploadError.textContent = failure.message;
    uploadError.hidden = false;
  } finally {
    pdfInput.disabled = false;
    uploadButton.disabled = false;
    uploadButton.textContent = "Upload PDF";
  }
});

checkIndex();
