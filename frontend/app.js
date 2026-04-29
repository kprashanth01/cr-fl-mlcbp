const API_BASE = "http://localhost:5000";

const userIdInput = document.getElementById("user-id-input");
const recommendBtn = document.getElementById("recommend-btn");
const loader = document.getElementById("loader");
const errorBox = document.getElementById("error-box");
const modelPanel = document.getElementById("model-panel");
const modelTabs = document.getElementById("model-tabs");
const resultsSection = document.getElementById("results-section");
const resultsHeading = document.getElementById("results-heading");
const resultsStats = document.getElementById("results-stats");
const resultsGrid = document.getElementById("results-grid");
const ratingSummary = document.getElementById("rating-summary");
const movieRowTemplate = document.getElementById("movie-row-template");

let recommendationSets = {};
let activeModelKey = "global";
let currentUser = null;

recommendBtn.addEventListener("click", getRecommendations);
userIdInput.addEventListener("keydown", (event) => {
  if (event.key === "Enter") {
    getRecommendations();
  }
});

async function getRecommendations() {
  const rawValue = userIdInput.value.trim();

  if (!rawValue) {
    showError("Please enter a user ID.");
    return;
  }

  const userId = Number.parseInt(rawValue, 10);
  if (Number.isNaN(userId) || userId < 1) {
    showError("User ID must be a positive number.");
    return;
  }

  hideError();
  showLoadingState();
  recommendBtn.disabled = true;

  try {
    const response = await fetch(`${API_BASE}/recommend?user_id=${userId}&count=10`);
    const data = await response.json();

    if (!response.ok) {
      throw new Error(data.error || "Could not fetch recommendations.");
    }

    renderResults(data);
  } catch (error) {
    if (error.message === "Failed to fetch") {
      showError("Could not connect to the backend. Make sure Flask is running on port 5000.");
    } else {
      showError(error.message);
    }
    resetResults();
  } finally {
    hideLoader();
    recommendBtn.disabled = false;
  }
}

function renderResults(data) {
  currentUser = data;
  activeModelKey = "global";
  recommendationSets = {
    global: {
      label: "Global model",
      recommendations: data.global || [],
    },
  };

  Object.entries(data.clients || {}).forEach(([clientName, recommendations]) => {
    recommendationSets[clientName] = {
      label: formatModelName(clientName),
      recommendations,
    };
  });

  resultsSection.classList.remove("empty-state");
  modelPanel.classList.remove("hidden");
  resultsHeading.textContent = `Recommendations for User ${data.userId}`;
  resultsStats.textContent = `${data.alreadyRated} rated movies | ${data.totalMovies} candidate movies`;

  renderModelTabs();
  renderActiveRecommendations();
}

function renderModelTabs() {
  modelTabs.innerHTML = "";

  Object.entries(recommendationSets).forEach(([key, modelSet]) => {
    const button = document.createElement("button");
    button.className = key === activeModelKey ? "model-tab active" : "model-tab";
    button.type = "button";
    button.innerHTML = `
      <span>${escapeHtml(modelSet.label)}</span>
      <strong>${modelSet.recommendations.length}</strong>
    `;
    button.addEventListener("click", () => {
      activeModelKey = key;
      renderModelTabs();
      renderActiveRecommendations();
    });
    modelTabs.appendChild(button);
  });
}

function renderActiveRecommendations() {
  const activeSet = recommendationSets[activeModelKey];
  const recommendations = activeSet.recommendations;
  const averageRating = getAverageRating(recommendations);

  ratingSummary.classList.remove("hidden");
  ratingSummary.innerHTML = `
    <span>${escapeHtml(activeSet.label)}</span>
    <strong>${averageRating}</strong>
  `;

  resultsGrid.innerHTML = "";

  recommendations.forEach((movie) => {
    const row = movieRowTemplate.content.firstElementChild.cloneNode(true);
    row.querySelector(".rank-cell").textContent = `#${movie.rank}`;
    row.querySelector(".movie-title").textContent = movie.title;
    row.querySelector(".movie-meta").textContent = `${movie.genres || "Unknown"} | Movie ID ${movie.movieId}`;
    row.querySelector(".rating-cell").textContent = Number(movie.predictedRating).toFixed(2);
    resultsGrid.appendChild(row);
  });
}

function showLoadingState() {
  showLoader();
  resultsGrid.innerHTML = "";
  ratingSummary.classList.add("hidden");
  resultsSection.classList.add("empty-state");
  resultsHeading.textContent = "Loading recommendations";
  resultsStats.textContent = "Fetching model outputs from the backend.";
  modelPanel.classList.add("hidden");
}

function resetResults() {
  modelPanel.classList.add("hidden");
  ratingSummary.classList.add("hidden");
  resultsSection.classList.add("empty-state");
  resultsHeading.textContent = "Select a user to begin";
  resultsStats.textContent = "Compare global and client model recommendations in one place.";
  resultsGrid.innerHTML = `
    <div class="placeholder">
      <span class="placeholder-icon">?</span>
      <p>Enter a user ID and run recommendations.</p>
    </div>
  `;
}

function getAverageRating(recommendations) {
  if (!recommendations.length) {
    return "0.00";
  }

  const total = recommendations.reduce((sum, movie) => sum + Number(movie.predictedRating), 0);
  return (total / recommendations.length).toFixed(2);
}

function formatModelName(value) {
  return value.replace("_", " ");
}

function showLoader() {
  loader.classList.remove("hidden");
}

function hideLoader() {
  loader.classList.add("hidden");
}

function showError(message) {
  errorBox.textContent = message;
  errorBox.classList.remove("hidden");
}

function hideError() {
  errorBox.classList.add("hidden");
}

function escapeHtml(value) {
  const div = document.createElement("div");
  div.textContent = value;
  return div.innerHTML;
}
