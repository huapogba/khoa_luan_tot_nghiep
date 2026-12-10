const DEFAULT_API_BASE = "http://127.0.0.1:5000";
const API_BASE = window.VIDEO_SEARCH_API_BASE
    || (window.location.port === "5000" ? window.location.origin : DEFAULT_API_BASE);
let currentPage = 1;
let totalPages = 1;

async function readJsonResponse(response) {
    const body = await response.text();
    if (!body.trim()) {
        throw new Error(`Backend trả về phản hồi rỗng (HTTP ${response.status}).`);
    }

    try {
        return JSON.parse(body);
    } catch {
        throw new Error(`Backend trả về dữ liệu không hợp lệ (HTTP ${response.status}).`);
    }
}

async function loadDatasetInfo() {
    const status = document.getElementById("datasetStatus");
    try {
        const response = await fetch(`${API_BASE}/dataset/info`);
        const data = await readJsonResponse(response);
        if (!response.ok) {
            throw new Error(data.error || `Không thể tải dataset (${response.status})`);
        }
        status.textContent =
            `${data.clip_count} clips · ${data.embedding_dimension} chiều · OCR ${data.ocr_count} · ASR ${data.asr_count}`;
    } catch (error) {
        status.textContent = error.message || "Không thể kết nối backend.";
    }
}

async function requestSearch(query, modes, page, pageSize) {
    const response = await fetch(`${API_BASE}/dataset/search`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query, modes, page, page_size: pageSize })
    });
    const data = await readJsonResponse(response);
    if (!response.ok) {
        throw new Error(data.error || `Search failed (${response.status})`);
    }
    return data;
}

function showSearchResults(data) {
    currentPage = data.page || 1;
    totalPages = data.total_pages || 1;
    renderResults(data.results || []);
    updatePagination();
}

async function search(page = 1) {
    const query = document.getElementById("query").value.trim();
    const pageSize = Number(document.getElementById("topk").value);
    const modes = Array.from(document.querySelectorAll('input[name="mode"]:checked'))
        .map(input => input.value);
    const status = document.getElementById("searchStatus");

    if (!query) {
        status.textContent = "Vui lòng nhập nội dung cần tìm.";
        return;
    }

    if (modes.length === 0) {
        status.textContent = "Hãy chọn ít nhất một phương thức tìm kiếm.";
        return;
    }

    status.textContent = "Đang tìm kiếm…";
    document.getElementById("results").replaceChildren();

    let preliminaryResultsShown = false;
    try {
        let data;
        if (modes.includes("reranker")) {
            const firstStageModes = modes.filter(mode => mode !== "reranker");
            if (firstStageModes.length === 0) {
                firstStageModes.push("vlm");
            }

            data = await requestSearch(query, firstStageModes, page, pageSize);
            showSearchResults(data);
            preliminaryResultsShown = true;
            status.textContent = "Đã hiện kết quả sơ bộ; reranker đang chấm lại tối đa 50 clip…";
            data = await requestSearch(query, modes, page, pageSize);
        } else {
            data = await requestSearch(query, modes, page, pageSize);
        }

        showSearchResults(data);
        status.textContent = data.total
            ? `${data.reranker ? "Đã rerank" : "Tìm thấy"} ${data.total} clips.`
            : "Không tìm thấy clip phù hợp.";
    } catch (error) {
        status.textContent = preliminaryResultsShown
            ? `Reranker chưa hoàn tất; đang giữ kết quả sơ bộ. ${error.message || ""}`
            : error.message || "Search failed.";
        updatePagination();
    }
}

function updatePagination() {
    document.getElementById("pageInfo").textContent =
        `Trang ${currentPage} / ${totalPages}`;
    const buttons = document.querySelectorAll(".pagination button");
    buttons[0].disabled = currentPage <= 1;
    buttons[1].disabled = currentPage >= totalPages;
}

function changePage(step) {
    const next = currentPage + step;
    if (next >= 1 && next <= totalPages) {
        search(next);
    }
}

function renderResults(results) {
    const gallery = document.getElementById("results");
    gallery.replaceChildren();

    results.forEach((item, index) => {
        const card = document.createElement("article");
        card.className = "result video-card";

        const thumb = document.createElement("div");
        thumb.className = "video-thumb-wrap";

        const preview = document.createElement("video");
        preview.src = `${API_BASE}${item.video_url}`;
        preview.preload = "none";
        preview.controls = true;
        preview.playsInline = true;
        preview.setAttribute("aria-label", `Xem trước ${item.title || item.video}`);
        preview.addEventListener("click", event => event.stopPropagation());

        const rank = document.createElement("span");
        rank.className = "video-rank";
        rank.textContent = `#${(currentPage - 1) * Number(document.getElementById("topk").value) + index + 1}`;

        const score = document.createElement("span");
        score.className = "video-score";
        score.textContent = Number(item.score).toFixed(4);

        thumb.append(preview, rank, score);

        const info = document.createElement("div");
        info.className = "info";

        const meta = document.createElement("div");
        meta.className = "video-meta-row";

        const method = document.createElement("span");
        method.className = "video-pill";
        method.textContent = item.reranked ? "reranked" : (item.selected_modes || []).join(" + ");

        const title = document.createElement("h3");
        title.textContent = item.title || item.video;
        meta.append(method, title);

        const time = document.createElement("p");
        time.textContent = item.start !== null && item.end !== null
            ? `Thời gian nguồn: ${Number(item.start).toFixed(1)}s – ${Number(item.end).toFixed(1)}s`
            : `Clip: ${item.video}`;

        const summary = document.createElement("p");
        summary.className = "video-summary";
        summary.textContent = item.summary || "Không có nội dung OCR/ASR.";

        const breakdown = document.createElement("p");
        breakdown.className = "score-breakdown";
        breakdown.textContent = Object.entries(item.scores || {})
            .filter(([, value]) => value !== null)
            .map(([name, value]) => `${name.toUpperCase()}: ${Number(value).toFixed(3)}`)
            .join(" · ");

        info.append(meta, time, summary, breakdown);
        card.append(thumb, info);
        card.addEventListener("click", () => playClip(item));
        gallery.appendChild(card);
    });
}

function playClip(item) {
    const player = document.getElementById("videoPlayer");
    player.src = `${API_BASE}${item.video_url}`;
    player.load();
    player.play().catch(error => {
        document.getElementById("searchStatus").textContent =
            `Đã tải clip. Nhấn phát để xem: ${error.message}`;
    });
}

document.getElementById("query").addEventListener("keydown", event => {
    if (event.key === "Enter") {
        search();
    }
});

window.addEventListener("load", () => {
    updatePagination();
    loadDatasetInfo();
});
