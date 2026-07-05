(function () {
  "use strict";

  const messageInput = document.getElementById("messageInput");
  const charCount = document.getElementById("charCount");
  const checkBtn = document.getElementById("checkBtn");
  const clearBtn = document.getElementById("clearBtn");
  const scanLine = document.getElementById("scanLine");

  const resultCard = document.getElementById("resultCard");
  const resultBadge = document.getElementById("resultBadge");
  const resultIcon = document.getElementById("resultIcon");
  const resultLabel = document.getElementById("resultLabel");
  const gaugeArc = document.getElementById("gaugeArc");
  const confidenceValue = document.getElementById("confidenceValue");
  const spamProb = document.getElementById("spamProb");
  const hamProb = document.getElementById("hamProb");
  const copyBtn = document.getElementById("copyBtn");
  const errorMsg = document.getElementById("errorMsg");

  const historyList = document.getElementById("historyList");
  const clearHistoryBtn = document.getElementById("clearHistoryBtn");

  const HISTORY_KEY = "signal_spam_history";
  const MAX_HISTORY = 8;
  const GAUGE_CIRCUMFERENCE = 157; // matches the arc path length

  const ICONS = {
    spam: '<path d="M12 9v4M12 16.5h.01M10.3 3.9 2.7 17.3A2 2 0 0 0 4.4 20.3h15.2a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0Z" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"/>',
    ham: '<path d="M20 6 9 17l-5-5" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>',
  };

  let lastResult = null;

  // ---------------------------------------------------------------------
  // Character counter
  // ---------------------------------------------------------------------
  function updateCharCount() {
    const len = messageInput.value.length;
    charCount.textContent = len;
    checkBtn.disabled = len === 0;
  }
  messageInput.addEventListener("input", updateCharCount);
  updateCharCount();

  // ---------------------------------------------------------------------
  // Clear button
  // ---------------------------------------------------------------------
  clearBtn.addEventListener("click", () => {
    messageInput.value = "";
    updateCharCount();
    hideResult();
    hideError();
    messageInput.focus();
  });

  // ---------------------------------------------------------------------
  // Check spam
  // ---------------------------------------------------------------------
  checkBtn.addEventListener("click", checkMessage);
  messageInput.addEventListener("keydown", (e) => {
    if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
      checkMessage();
    }
  });

  async function checkMessage() {
    const text = messageInput.value.trim();
    hideError();

    if (!text) {
      showError("Please enter a message to check.");
      return;
    }

    setLoading(true);

    try {
      const response = await fetch("/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message: text }),
      });

      const data = await response.json();

      if (!response.ok) {
        showError(data.error || "Something went wrong. Please try again.");
        hideResult();
        return;
      }

      renderResult(data, text);
      saveToHistory(data, text);
      renderHistory();
    } catch (err) {
      showError("Could not reach the server. Please check your connection and try again.");
      hideResult();
    } finally {
      setLoading(false);
    }
  }

  function setLoading(isLoading) {
    checkBtn.disabled = isLoading || messageInput.value.length === 0;
    scanLine.classList.toggle("active", isLoading);
    checkBtn.querySelector(".btn-label").textContent = isLoading ? "Scanning…" : "Check message";
  }

  // ---------------------------------------------------------------------
  // Result rendering
  // ---------------------------------------------------------------------
  function renderResult(data, originalText) {
    lastResult = { ...data, originalText };

    const isSpam = data.is_spam;
    resultBadge.className = "result-badge " + (isSpam ? "is-spam" : "is-ham");
    resultIcon.innerHTML = isSpam ? ICONS.spam : ICONS.ham;
    resultLabel.textContent = isSpam ? "Spam detected" : "Not spam";

    const confidence = data.confidence;
    confidenceValue.textContent = confidence.toFixed(1) + "%";
    const offset = GAUGE_CIRCUMFERENCE - (GAUGE_CIRCUMFERENCE * confidence) / 100;
    gaugeArc.style.strokeDashoffset = offset;
    gaugeArc.style.stroke = isSpam ? "var(--danger)" : "var(--success)";

    spamProb.textContent = data.spam_probability.toFixed(1) + "%";
    hamProb.textContent = data.ham_probability.toFixed(1) + "%";

    resultCard.hidden = false;
  }

  function hideResult() {
    resultCard.hidden = true;
    lastResult = null;
  }

  function showError(msg) {
    errorMsg.textContent = msg;
    errorMsg.hidden = false;
  }

  function hideError() {
    errorMsg.hidden = true;
  }

  // ---------------------------------------------------------------------
  // Copy result
  // ---------------------------------------------------------------------
  copyBtn.addEventListener("click", async () => {
    if (!lastResult) return;
    const summary =
      `Signal spam check\n` +
      `Result: ${lastResult.is_spam ? "Spam" : "Not spam"}\n` +
      `Confidence: ${lastResult.confidence.toFixed(1)}%\n` +
      `Spam probability: ${lastResult.spam_probability.toFixed(1)}%\n` +
      `Not spam probability: ${lastResult.ham_probability.toFixed(1)}%`;

    try {
      await navigator.clipboard.writeText(summary);
      const original = copyBtn.textContent;
      copyBtn.textContent = "Copied!";
      setTimeout(() => (copyBtn.textContent = original), 1500);
    } catch (err) {
      showError("Could not copy to clipboard.");
    }
  });

  // ---------------------------------------------------------------------
  // History (Local Storage)
  // ---------------------------------------------------------------------
  function getHistory() {
    try {
      return JSON.parse(localStorage.getItem(HISTORY_KEY)) || [];
    } catch (err) {
      return [];
    }
  }

  function saveToHistory(data, text) {
    const history = getHistory();
    history.unshift({
      text: text.slice(0, 120),
      isSpam: data.is_spam,
      confidence: data.confidence,
      timestamp: Date.now(),
    });
    localStorage.setItem(HISTORY_KEY, JSON.stringify(history.slice(0, MAX_HISTORY)));
  }

  function renderHistory() {
    const history = getHistory();

    if (history.length === 0) {
      historyList.innerHTML = '<li class="history-empty">Nothing scanned yet — your recent results will appear here.</li>';
      return;
    }

    historyList.innerHTML = history
      .map((item) => {
        const tagClass = item.isSpam ? "is-spam" : "is-ham";
        const tagLabel = item.isSpam ? "Spam" : "Safe";
        const safeText = escapeHtml(item.text);
        return `
          <li class="history-item">
            <span class="history-tag ${tagClass}">${tagLabel}</span>
            <span class="history-text" title="${safeText}">${safeText}</span>
            <span class="history-confidence">${item.confidence.toFixed(1)}%</span>
          </li>`;
      })
      .join("");
  }

  function escapeHtml(str) {
    const div = document.createElement("div");
    div.textContent = str;
    return div.innerHTML;
  }

  clearHistoryBtn.addEventListener("click", () => {
    localStorage.removeItem(HISTORY_KEY);
    renderHistory();
  });

  // ---------------------------------------------------------------------
  // Init
  // ---------------------------------------------------------------------
  renderHistory();
})();
