
const API_BASE = "http://127.0.0.1:5000";

const MODEL_NAMES = [
  "Seasonal Naive",
  "Random Forest",
  "XGBoost",
  "LSTM",
  "SARIMA"
];

const MODEL_CONFIG = {
  "Seasonal Naive": "chart-seasonal",
  "Random Forest": "chart-rf",
  "XGBoost": "chart-xgb",
  "LSTM": "chart-lstm",
  "SARIMA": "chart-sarima"
};

const MODEL_COLORS = {
  "Seasonal Naive": "#8b95a8",
  "Random Forest": "#4c8dff",
  "XGBoost": "#18c99a",
  "LSTM": "#e8a642",
  "SARIMA": "#b18cff"
};

let charts = {};
let metricsData = {};
let predictionData = [];

let appliedDepartments = Array.from({ length: 81 }, (_, i) => i + 1);
let appliedStores = Array.from({ length: 45 }, (_, i) => i + 1);

const money = value => {
  if (value == null || !Number.isFinite(Number(value))) return "—";
  return Number(value).toLocaleString("en-IN", {
    maximumFractionDigits: 2
  });
};


// --------------------------------------------------
// 1. Create store and department checklists
// --------------------------------------------------

function createChecklist(containerId, type, values) {
  const container = document.getElementById(containerId);
  container.innerHTML = "";

  values.forEach(value => {
    const label = document.createElement("label");
    label.className = "check-item";

    const checkbox = document.createElement("input");
    checkbox.type = "checkbox";
    checkbox.value = value;
    checkbox.checked = true;
    checkbox.className = `${type}-checkbox`;

    checkbox.addEventListener("change", updateSelectionCounts);

    const text = document.createElement("span");
    text.textContent = type === "store"
      ? `Store ${value}`
      : `Dept ${value}`;

    label.append(checkbox, text);
    container.appendChild(label);
  });
}
function selectAll(type) {
  document.querySelectorAll(`.${type}-checkbox`).forEach(cb => {
    cb.checked = true;
  });
  updateSelectionCounts();
}

function clearAll(type) {
  document.querySelectorAll(`.${type}-checkbox`).forEach(cb => {
    cb.checked = false;
  });
  updateSelectionCounts();
}

function getSelected(type) {
  return Array.from(
    document.querySelectorAll(`.${type}-checkbox:checked`)
  ).map(cb => Number(cb.value));
}

function updateSelectionCounts() {
  const stores = getSelected("store");
  const departments = getSelected("department");

  document.getElementById("storeCount").textContent =
    `${stores.length} of 45 selected`;

  document.getElementById("departmentCount").textContent =
    `${departments.length} of ${document.querySelectorAll(".department-checkbox").length} selected`;

  document.getElementById("selectionSummary").textContent =
    `${stores.length} stores and ${departments.length} departments selected`;
}


// --------------------------------------------------
// 2. Checklist search
// --------------------------------------------------

function setupSearch(inputId, containerId) {
  const input = document.getElementById(inputId);

  input.addEventListener("input", () => {
    const query = input.value.toLowerCase();

    document.querySelectorAll(
      `#${containerId} .check-item`
    ).forEach(item => {
      item.style.display = item.textContent
        .toLowerCase()
        .includes(query) ? "flex" : "none";
    });
  });
}


// --------------------------------------------------
// 3. Reset selections
// --------------------------------------------------

function resetFilters() {
  selectAll("store");
  selectAll("department");

  document.getElementById("storeSearch").value = "";
  document.getElementById("departmentSearch").value = "";

  document.querySelectorAll(".check-item").forEach(item => {
    item.style.display = "flex";
  });
}


// --------------------------------------------------
// 4. API helper
// --------------------------------------------------

async function apiRequest(url, options = {}) {
  const response = await fetch(url, options);

  if (!response.ok) {
    throw new Error(`Server returned HTTP ${response.status}`);
  }

  return response.json();
}


// --------------------------------------------------
// 5. Load metrics
// --------------------------------------------------

async function loadMetrics() {
  try {
    metricsData = await apiRequest(`${API_BASE}/api/metrics`);

    renderMetricsTable(metricsData);
    renderMetricChart(metricsData);

  } catch (error) {
    console.error("Metrics error:", error);

    document.getElementById("metricsTable").innerHTML =
      `<tr><td colspan="4">Unable to load metrics. Check Flask server.</td></tr>`;
  }
}

function renderMetricsTable(metrics) {
  const tbody = document.getElementById("metricsTable");
  tbody.innerHTML = "";

  MODEL_NAMES.forEach(model => {
    const result = metrics[model];
    if (!result) return;

    const row = document.createElement("tr");

    row.innerHTML = `
      <td><strong>${model}</strong></td>
      <td>${money(result.MAE)}</td>
      <td>${money(result.RMSE)}</td>
      <td>${money(result.WMAE)}</td>
    `;

    tbody.appendChild(row);
  });
}

function renderMetricChart(metrics) {
  destroyChart("metricChart");

  const names = MODEL_NAMES.filter(name => metrics[name]);

  charts.metricChart = new Chart(
    document.getElementById("metricChart"),
    {
      type: "bar",
      data: {
        labels: names,
        datasets: [{
          label: "WMAE",
          data: names.map(name => metrics[name].WMAE),
          backgroundColor: names.map(name => MODEL_COLORS[name]),
          borderRadius: 6
        }]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { display: false }
        },
        scales: {
          x: {
            ticks: { color: "#a9c8f3" },
            grid: { display: false }
          },
          y: {
            beginAtZero: true,
            ticks: {
              color: "#a9c8f3",
              callback: value => Number(value).toLocaleString("en-IN")
            },
            grid: { color: "rgba(125,164,220,.12)" }
          }
        }
      }
    }
  );
}


// --------------------------------------------------
// 6. Fetch one department/model prediction
// --------------------------------------------------

async function fetchDepartmentPrediction(deptId, modelName) {
  return apiRequest(`${API_BASE}/api/predict`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json"
    },
    body: JSON.stringify({
      dept_id: deptId,
      model_name: modelName
    })
  });
}


// --------------------------------------------------
// 7. Run requests with limited concurrency
// --------------------------------------------------

async function runWithConcurrency(tasks, limit = 6) {
  const results = new Array(tasks.length);
  let nextIndex = 0;

  async function worker() {
    while (true) {
      const index = nextIndex++;

      if (index >= tasks.length) return;

      try {
        results[index] = await tasks[index]();
      } catch (error) {
        results[index] = { error };
      }
    }
  }

  await Promise.all(
    Array.from(
      { length: Math.min(limit, tasks.length) },
      () => worker()
    )
  );

  return results;
}


// --------------------------------------------------
// 8. Aggregate departments by validation date
// --------------------------------------------------

function aggregatePredictions(results) {
  const weekly = new Map();

  results.forEach(result => {
    if (!result || result.error || !Array.isArray(result.dates)) {
      return;
    }

    const deptId = result.dept_id;
    const modelName = result.model_name;
    const actual = result.actual || [];
    const predicted = result.predicted || [];

    result.dates.forEach((date, index) => {
      if (!weekly.has(date)) {
        weekly.set(date, {
          date,
          actual: 0,
          actualDepartments: new Set(),
          ...Object.fromEntries(MODEL_NAMES.map(m => [m, 0])),
          modelDepartments: Object.fromEntries(
            MODEL_NAMES.map(m => [m, new Set()])
          )
        });
      }

      const row = weekly.get(date);

      // Add actual sales only once per department.
      if (
        actual[index] != null &&
        !row.actualDepartments.has(deptId)
      ) {
        row.actual += Number(actual[index]) || 0;
        row.actualDepartments.add(deptId);
      }

      // Add predictions once per department/model.
      if (
        MODEL_NAMES.includes(modelName) &&
        predicted[index] != null &&
        !row.modelDepartments[modelName].has(deptId)
      ) {
        row[modelName] += Number(predicted[index]) || 0;
        row.modelDepartments[modelName].add(deptId);
      }
    });
  });

  return Array.from(weekly.values())
    .sort((a, b) => a.date.localeCompare(b.date))
    .map(row => {
      const result = {
        date: row.date,
        actual: row.actual
      };

      MODEL_NAMES.forEach(model => {
        result[model] = row.modelDepartments[model].size
          ? row[model]
          : null;
      });

      return result;
    });
}


// --------------------------------------------------
// 9. Load all selected departments and models
// --------------------------------------------------

async function loadForecasts() {
  const loading = document.getElementById("loading");
  const errorBox = document.getElementById("errorMessage");

  errorBox.classList.add("hidden");

  if (appliedDepartments.length === 0) {
    errorBox.textContent = "Please select at least one department.";
    errorBox.classList.remove("hidden");
    return;
  }

  loading.classList.remove("hidden");
  destroyForecastCharts();

  try {
    const tasks = [];

    appliedDepartments.forEach(deptId => {
      MODEL_NAMES.forEach(modelName => {
        tasks.push(async () => {
          const result = await fetchDepartmentPrediction(
            deptId,
            modelName
          );

          return {
            ...result,
            dept_id: deptId,
            model_name: modelName
          };
        });
      });
    });

    const results = await runWithConcurrency(tasks, 6);
    const successful = results.filter(
      result => result && !result.error
    );

    if (!successful.length) {
      throw new Error(
        "No predictions were returned. Check the Flask backend and model artifacts."
      );
    }

    predictionData = aggregatePredictions(successful);

    if (!predictionData.length) {
      throw new Error("No validation data is available.");
    }

    renderForecastCharts(predictionData);
    renderComparisonChart(predictionData);
    renderPredictionTable(predictionData);

    const failedCount = results.length - successful.length;

    document.getElementById("forecastDescription").textContent =
      `${appliedDepartments.length} selected departments · Aggregated across all stores`;

    if (failedCount > 0) {
      errorBox.textContent =
        `${failedCount} prediction requests failed. Some model results may be incomplete.`;
      errorBox.classList.remove("hidden");
    }

  } catch (error) {
    console.error("Forecast error:", error);

    errorBox.textContent =
      error.message || "Unable to load forecasts.";

    errorBox.classList.remove("hidden");

  } finally {
    loading.classList.add("hidden");
  }
}


// --------------------------------------------------
// 10. Chart styling
// --------------------------------------------------

function chartOptions() {
  return {
    responsive: true,
    maintainAspectRatio: false,
    interaction: {
      intersect: false,
      mode: "index"
    },
    plugins: {
      legend: {
        position: "bottom",
        labels: {
          color: "#a9c8f3",
          usePointStyle: true,
          boxWidth: 8,
          padding: 14,
          font: { size: 10 }
        }
      },
      tooltip: {
        callbacks: {
          label: context =>
            `${context.dataset.label}: ${money(context.parsed.y)}`
        }
      }
    },
    scales: {
      x: {
        ticks: {
          color: "#91a4bf",
          maxTicksLimit: 9,
          maxRotation: 0
        },
        grid: { display: false }
      },
      y: {
        ticks: {
          color: "#91a4bf",
          callback: value => Number(value).toLocaleString("en-IN")
        },
        grid: {
          color: "rgba(125,164,220,.12)"
        }
      }
    }
  };
}


// --------------------------------------------------
// 11. Individual model charts
// --------------------------------------------------

function renderForecastCharts(data) {
  MODEL_NAMES.forEach(modelName => {
    const canvas = MODEL_CONFIG[modelName];

    destroyChart(canvas);

    const values = data.filter(row =>
      row[modelName] != null
    );

    charts[canvas] = new Chart(
      document.getElementById(canvas),
      {
        type: "line",
        data: {
          labels: values.map(row => row.date),
          datasets: [
            {
              label: "Actual Sales",
              data: values.map(row => row.actual),
              borderColor: "#e5efff",
              backgroundColor: "#e5efff",
              borderWidth: 2,
              pointRadius: 1,
              tension: .25
            },
            {
              label: "Predicted Sales",
              data: values.map(row => row[modelName]),
              borderColor: MODEL_COLORS[modelName],
              backgroundColor: MODEL_COLORS[modelName],
              borderWidth: 2,
              pointRadius: 1,
              tension: .25
            }
          ]
        },
        options: chartOptions()
      }
    );
  });

  applyModelHighlight();
}


// --------------------------------------------------
// 12. Combined comparison chart
// --------------------------------------------------

function renderComparisonChart(data) {
  destroyChart("comparisonChart");

  const datasets = [{
    label: "Actual Sales",
    data: data.map(row => row.actual),
    borderColor: "#e5efff",
    borderWidth: 3,
    pointRadius: 1,
    tension: .25
  }];

  MODEL_NAMES.forEach(model => {
    datasets.push({
      label: model,
      data: data.map(row => row[model]),
      borderColor: MODEL_COLORS[model],
      borderWidth: 2,
      pointRadius: 0,
      tension: .25,
      spanGaps: false
    });
  });

  charts.comparisonChart = new Chart(
    document.getElementById("comparisonChart"),
    {
      type: "line",
      data: {
        labels: data.map(row => row.date),
        datasets
      },
      options: chartOptions()
    }
  );
}


// --------------------------------------------------
// 13. Model highlighting
// --------------------------------------------------

function applyModelHighlight() {
  const selected = document.getElementById("modelSelect").value;

  document.querySelectorAll(".chart-card").forEach(card => {
    card.classList.toggle(
      "dimmed",
      selected !== "All" && card.dataset.model !== selected
    );
  });
}


// --------------------------------------------------
// 14. Prediction table
// --------------------------------------------------

function renderPredictionTable(data) {
  const tbody = document.getElementById("predictionTable");
  tbody.innerHTML = "";

  data.forEach(row => {
    const tr = document.createElement("tr");

    const values = [
      row.date,
      money(row.actual),
      money(row["Seasonal Naive"]),
      money(row["Random Forest"]),
      money(row["XGBoost"]),
      money(row["LSTM"]),
      money(row["SARIMA"])
    ];

    values.forEach(value => {
      const td = document.createElement("td");
      td.textContent = value;
      tr.appendChild(td);
    });

    tbody.appendChild(tr);
  });
}


// --------------------------------------------------
// 15. Export predictions as CSV
// --------------------------------------------------

function downloadCSV() {
  if (!predictionData.length) {
    alert("No prediction data available to export.");
    return;
  }

  const columns = [
    "date",
    "actual",
    "Seasonal Naive",
    "Random Forest",
    "XGBoost",
    "LSTM",
    "SARIMA"
  ];

  const csvRows = [
    columns.join(","),
    ...predictionData.map(row =>
      columns.map(column => {
        const value = row[column] ?? "";
        return `"${String(value).replaceAll('"', '""')}"`;
      }).join(",")
    )
  ];

  const blob = new Blob(
    [csvRows.join("\n")],
    { type: "text/csv;charset=utf-8;" }
  );

  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");

  link.href = url;
  link.download = "walmart_sales_predictions.csv";
  link.click();

  URL.revokeObjectURL(url);
}


// --------------------------------------------------
// 16. Chart cleanup
// --------------------------------------------------

function destroyChart(id) {
  if (charts[id]) {
    charts[id].destroy();
    delete charts[id];
  }
}

function destroyForecastCharts() {
  Object.values(MODEL_CONFIG).forEach(canvas => {
    destroyChart(canvas);
  });

  destroyChart("comparisonChart");
}


// --------------------------------------------------
// 17. Apply selections
// --------------------------------------------------

function applyFilters() {
  const stores = getSelected("store");
  const departments = getSelected("department");

  if (!stores.length) {
    alert("Please select at least one store.");
    return;
  }

  if (!departments.length) {
    alert("Please select at least one department.");
    return;
  }

  appliedStores = stores;
  appliedDepartments = departments;

  loadForecasts();
}


// --------------------------------------------------
// 18. Initialize dashboard
// --------------------------------------------------

document.addEventListener("DOMContentLoaded", async () => {
  try {
    const catalog = await apiRequest(`${API_BASE}/api/stores`);

    createChecklist("storeChecklist", "store", catalog.stores);
    createChecklist("departmentChecklist", "department", catalog.departments);

    appliedStores = catalog.stores;
    appliedDepartments = catalog.departments;

    setupSearch("storeSearch", "storeChecklist");
    setupSearch("departmentSearch", "departmentChecklist");

    document.getElementById("applyFilters")
      .addEventListener("click", applyFilters);

    document.getElementById("resetFilters")
      .addEventListener("click", resetFilters);

    document.getElementById("downloadCSV")
      .addEventListener("click", downloadCSV);

    document.getElementById("modelSelect")
      .addEventListener("change", applyModelHighlight);

    updateSelectionCounts();

    await loadMetrics();
    await loadForecasts();

  } catch (error) {
    console.error(error);

    const errorBox = document.getElementById("errorMessage");
    errorBox.textContent = "Unable to load data: " + error.message;
    errorBox.classList.remove("hidden");
  }
});