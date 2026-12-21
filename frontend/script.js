const chat = document.getElementById("chat");
const chatThread = document.getElementById("chatThread");
const messageInput = document.getElementById("messageInput");
const sendButton = document.getElementById("sendButton");
const clearButton = document.getElementById("clearButton");
const exportButton = document.getElementById("exportButton");
const scrollBottomBtn = document.getElementById("scrollBottomBtn");
const headerDocStatus = document.getElementById("headerDocStatus");
const headerDocStatusText = document.getElementById("headerDocStatusText");
const uploadButton = document.getElementById("uploadButton");
const dropZone = document.getElementById("dropZone");
const fileInput = document.getElementById("fileInput");
const statusLine = document.getElementById("statusLine");
const documentList = document.getElementById("documentList");
const docSearchInput = document.getElementById("docSearchInput");
const docCountBadge = document.getElementById("docCountBadge");
const emptyDocsState = document.getElementById("emptyDocsState");
const sidebar = document.getElementById("sidebar");
const sidebarToggle = document.getElementById("sidebarToggle");
const sidebarBackdrop = document.getElementById("sidebarBackdrop");

const ALLOWED_EXTENSIONS = [".pdf", ".docx", ".txt", ".md"];
const MAX_FILE_SIZE = 20 * 1024 * 1024;
const SUGGESTED_PROMPTS = [
    "Summarize the key points across the uploaded documents",
    "What policies, deadlines, or action items are mentioned?",
    "List the main requirements or guidelines I should know"
];

let sessionId = "session" + Date.now() + Math.floor(Math.random() * 100000);
let allDocuments = [];
let transcript = [];
let isSending = false;
let isUploading = false;

function formatTimestamp(date) {
    return date.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
}

function scrollToBottom() {
    chat.scrollTop = chat.scrollHeight;
    updateScrollButtonVisibility();
}

function updateScrollButtonVisibility() {
    const distanceFromBottom = chat.scrollHeight - chat.scrollTop - chat.clientHeight;
    scrollBottomBtn.hidden = distanceFromBottom < 120;
}

function updateExportState() {
    exportButton.disabled = transcript.length === 0;
}

function setStatus(message, type = "") {
    statusLine.textContent = message;
    statusLine.className = "status-line" + (type ? " is-" + type : "");
}

function autoResizeInput() {
    messageInput.style.height = "auto";
    messageInput.style.height = Math.min(messageInput.scrollHeight, 160) + "px";
}

function openMobileSidebar(open) {
    if (open) {
        sidebar.classList.add("is-open");
        sidebarBackdrop.hidden = false;
        sidebarToggle.setAttribute("aria-expanded", "true");
    } else {
        sidebar.classList.remove("is-open");
        sidebarBackdrop.hidden = true;
        sidebarToggle.setAttribute("aria-expanded", "false");
    }
}

function appendFormattedInline(parent, text) {
    const tokenRegex = /(\*\*[^*]+\*\*|\*[^*\n]+\*|`[^`]+`|<br\s*\/?>)/gi;
    let lastIndex = 0;
    let match;

    while ((match = tokenRegex.exec(text)) !== null) {
        if (match.index > lastIndex) {
            parent.appendChild(document.createTextNode(text.slice(lastIndex, match.index)));
        }
        const token = match[0];
        if (token.startsWith("**") && token.endsWith("**")) {
            const strong = document.createElement("strong");
            strong.textContent = token.slice(2, -2);
            parent.appendChild(strong);
        } else if (token.startsWith("*") && token.endsWith("*")) {
            const em = document.createElement("em");
            em.textContent = token.slice(1, -1);
            parent.appendChild(em);
        } else if (token.startsWith("`") && token.endsWith("`")) {
            const code = document.createElement("code");
            code.textContent = token.slice(1, -1);
            parent.appendChild(code);
        } else if (/^<br\s*\/?>$/i.test(token)) {
            parent.appendChild(document.createElement("br"));
        }
        lastIndex = tokenRegex.lastIndex;
    }

    if (lastIndex < text.length) {
        parent.appendChild(document.createTextNode(text.slice(lastIndex)));
    }
}

function parseTableRow(line) {
    let trimmed = line.trim();
    if (trimmed.startsWith("|")) {
        trimmed = trimmed.slice(1);
    }
    if (trimmed.endsWith("|")) {
        trimmed = trimmed.slice(0, -1);
    }
    return trimmed.split("|").map(function (cell) {
        return cell.trim();
    });
}

function isTableSeparator(line) {
    return /^\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?$/.test(line.trim());
}

function renderFormattedText(container, text) {
    container.innerHTML = "";
    const lines = String(text || "").split(/\r?\n/);
    let currentList = null;
    let listType = null;
    let inCodeBlock = false;
    let codeLines = [];

    function flushList() {
        if (currentList) {
            container.appendChild(currentList);
            currentList = null;
            listType = null;
        }
    }

    function flushCodeBlock() {
        if (codeLines.length > 0 || inCodeBlock) {
            const pre = document.createElement("pre");
            const code = document.createElement("code");
            code.textContent = codeLines.join("\n");
            pre.appendChild(code);
            container.appendChild(pre);
            codeLines = [];
        }
    }

    for (let i = 0; i < lines.length; i++) {
        const rawLine = lines[i];
        const line = rawLine.trim();

        if (line.startsWith("```")) {
            flushList();
            if (inCodeBlock) {
                flushCodeBlock();
                inCodeBlock = false;
            } else {
                inCodeBlock = true;
                codeLines = [];
            }
            continue;
        }

        if (inCodeBlock) {
            codeLines.push(rawLine);
            continue;
        }

        if (line === "") {
            flushList();
            continue;
        }

        if (/^(-{3,}|\*{3,})$/.test(line)) {
            flushList();
            container.appendChild(document.createElement("hr"));
            continue;
        }

        const headingMatch = line.match(/^(#{1,4})\s+(.*)$/);
        if (headingMatch) {
            flushList();
            const level = headingMatch[1].length <= 2 ? "h3" : "h4";
            const heading = document.createElement(level);
            appendFormattedInline(heading, headingMatch[2]);
            container.appendChild(heading);
            continue;
        }

        if (line.includes("|") && i + 1 < lines.length && isTableSeparator(lines[i + 1])) {
            flushList();
            const wrap = document.createElement("div");
            wrap.className = "table-wrap";
            const table = document.createElement("table");

            const thead = document.createElement("thead");
            const headTr = document.createElement("tr");
            for (const headerCell of parseTableRow(line)) {
                const th = document.createElement("th");
                appendFormattedInline(th, headerCell);
                headTr.appendChild(th);
            }
            thead.appendChild(headTr);
            table.appendChild(thead);

            const tbody = document.createElement("tbody");
            i += 2;
            while (i < lines.length && lines[i].trim().includes("|") && lines[i].trim() !== "") {
                const bodyTr = document.createElement("tr");
                for (const bodyCell of parseTableRow(lines[i])) {
                    const td = document.createElement("td");
                    appendFormattedInline(td, bodyCell);
                    bodyTr.appendChild(td);
                }
                tbody.appendChild(bodyTr);
                i++;
            }
            i--;
            table.appendChild(tbody);
            wrap.appendChild(table);
            container.appendChild(wrap);
            continue;
        }

        const bulletMatch = line.match(/^[-*•]\s+(.*)$/);
        const orderedMatch = line.match(/^\d+\.\s+(.*)$/);

        if (bulletMatch) {
            if (listType !== "ul") {
                flushList();
                currentList = document.createElement("ul");
                listType = "ul";
            }
            const li = document.createElement("li");
            appendFormattedInline(li, bulletMatch[1]);
            currentList.appendChild(li);
        } else if (orderedMatch) {
            if (listType !== "ol") {
                flushList();
                currentList = document.createElement("ol");
                listType = "ol";
            }
            const li = document.createElement("li");
            appendFormattedInline(li, orderedMatch[1]);
            currentList.appendChild(li);
        } else {
            flushList();
            const p = document.createElement("p");
            appendFormattedInline(p, line);
            container.appendChild(p);
        }
    }

    if (inCodeBlock) {
        flushCodeBlock();
    }
    flushList();

    if (!container.hasChildNodes()) {
        const p = document.createElement("p");
        p.textContent = text;
        container.appendChild(p);
    }
}

function createMessageMeta(who, timeStr) {
    const meta = document.createElement("div");
    meta.className = "message-meta";

    const author = document.createElement("span");
    author.textContent = who === "user" ? "You" : "RagAssistant";
    meta.appendChild(author);

    const time = document.createElement("span");
    time.className = "message-time";
    time.textContent = timeStr;
    meta.appendChild(time);

    return meta;
}

function addMessage(text, who) {
    const row = document.createElement("div");
    row.className = "message-row " + who;

    const timeStr = formatTimestamp(new Date());
    row.appendChild(createMessageMeta(who, timeStr));

    const bubble = document.createElement("div");
    bubble.className = "message " + who;

    if (who === "user") {
        bubble.textContent = text;
    } else {
        const body = document.createElement("div");
        body.className = "message-body";
        renderFormattedText(body, text);
        bubble.appendChild(body);
    }

    row.appendChild(bubble);
    chatThread.appendChild(row);
    scrollToBottom();
    return { bubble: bubble, time: timeStr };
}

function addThinkingMessage() {
    const row = document.createElement("div");
    row.className = "message-row assistant";
    row.appendChild(createMessageMeta("assistant", formatTimestamp(new Date())));

    const bubble = document.createElement("div");
    bubble.className = "message assistant";

    const indicator = document.createElement("div");
    indicator.className = "thinking-indicator";
    indicator.innerHTML =
        '<div class="thinking-dots" aria-hidden="true"><span></span><span></span><span></span></div>' +
        "<span>Searching documents and drafting response...</span>";

    bubble.appendChild(indicator);
    row.appendChild(bubble);
    chatThread.appendChild(row);
    scrollToBottom();
    return bubble;
}

function populateAssistantReply(bubble, answerText, sources) {
    bubble.innerHTML = "";

    const body = document.createElement("div");
    body.className = "message-body";
    renderFormattedText(body, answerText);
    bubble.appendChild(body);

    if (Array.isArray(sources) && sources.length > 0) {
        addSources(bubble, sources);
    }
}

function addSources(message, sources) {
    const details = document.createElement("details");
    details.className = "sources";

    const summary = document.createElement("summary");
    summary.textContent = "Sources (" + sources.length + ")";
    details.appendChild(summary);

    const list = document.createElement("div");
    list.className = "sources-list";

    for (let i = 0; i < sources.length; i++) {
        const item = document.createElement("div");
        item.className = "source-item";

        const header = document.createElement("div");
        header.className = "source-header";

        const name = document.createElement("span");
        name.className = "source-name";
        name.textContent = sources[i].source;
        header.appendChild(name);

        const page = document.createElement("span");
        page.className = "source-page";
        page.textContent = "Page " + sources[i].page;
        header.appendChild(page);

        item.appendChild(header);

        const text = document.createElement("div");
        text.className = "source-text";
        text.textContent = sources[i].text;
        item.appendChild(text);

        list.appendChild(item);
    }

    details.appendChild(list);
    message.appendChild(details);
}

function showWelcome() {
    chatThread.innerHTML = "";
    transcript = [];
    updateExportState();

    const card = document.createElement("section");
    card.className = "welcome-card";

    const badge = document.createElement("div");
    badge.className = "welcome-badge";
    badge.textContent = "Document-Grounded Assistant";
    card.appendChild(badge);

    const heading = document.createElement("h3");
    heading.textContent = "How can I help with your documents today?";
    card.appendChild(heading);

    const desc = document.createElement("p");
    desc.textContent =
        "Upload internal policies, SOPs, meeting notes, or reports in the Documents panel, then ask questions to receive concise answers with page-level citations.";
    card.appendChild(desc);

    const chips = document.createElement("div");
    chips.className = "prompt-chips";

    for (const promptText of SUGGESTED_PROMPTS) {
        const chip = document.createElement("button");
        chip.type = "button";
        chip.className = "prompt-chip";

        const label = document.createElement("span");
        label.textContent = promptText;
        chip.appendChild(label);

        const arrow = document.createElement("span");
        arrow.className = "prompt-chip-arrow";
        arrow.setAttribute("aria-hidden", "true");
        arrow.textContent = "→";
        chip.appendChild(arrow);

        chip.addEventListener("click", function () {
            messageInput.value = promptText;
            autoResizeInput();
            messageInput.focus();
            sendMessage();
        });
        chips.appendChild(chip);
    }

    card.appendChild(chips);
    chatThread.appendChild(card);
    updateScrollButtonVisibility();
}

function getFileExtension(filename) {
    const dotIndex = filename.lastIndexOf(".");
    if (dotIndex === -1) {
        return "file";
    }
    return filename.slice(dotIndex + 1).toLowerCase();
}

function updateHeaderDocStatus() {
    const count = allDocuments.length;
    headerDocStatusText.textContent = count === 1 ? "1 doc ready" : count + " docs ready";
    if (count > 0) {
        headerDocStatus.classList.add("has-docs");
    } else {
        headerDocStatus.classList.remove("has-docs");
    }
}

function renderDocumentList() {
    const query = docSearchInput.value.trim().toLowerCase();
    const filtered = allDocuments.filter(function (name) {
        return name.toLowerCase().includes(query);
    });

    docCountBadge.textContent = String(allDocuments.length);
    updateHeaderDocStatus();
    documentList.innerHTML = "";

    if (allDocuments.length === 0) {
        emptyDocsState.hidden = false;
        emptyDocsState.querySelector("p").textContent = "No documents indexed yet.";
        emptyDocsState.querySelector("span").textContent = "Upload a file above to get started.";
        return;
    }

    if (filtered.length === 0) {
        emptyDocsState.hidden = false;
        emptyDocsState.querySelector("p").textContent = "No matching documents";
        emptyDocsState.querySelector("span").textContent = "Try a different filter keyword.";
        return;
    }

    emptyDocsState.hidden = true;

    for (let i = 0; i < filtered.length; i++) {
        addDocumentToList(filtered[i]);
    }
}

async function loadDocuments() {
    try {
        const response = await fetch("/api/documents");
        const data = await response.json();
        allDocuments = Array.isArray(data.documents) ? data.documents : [];
        renderDocumentList();
    } catch (error) {
        setStatus("Could not load the document list.", "error");
    }
}

function addDocumentToList(documentName) {
    const item = document.createElement("li");
    item.className = "doc-item";

    const info = document.createElement("div");
    info.className = "doc-info";
    info.title = "Click to ask about " + documentName;
    info.addEventListener("click", function () {
        messageInput.value = "Summarize " + documentName;
        autoResizeInput();
        messageInput.focus();
        if (sidebar.classList.contains("is-open")) {
            openMobileSidebar(false);
        }
    });

    const ext = getFileExtension(documentName);
    const extBadge = document.createElement("span");
    extBadge.className = "doc-ext ext-" + ext;
    extBadge.textContent = ext.toUpperCase();
    info.appendChild(extBadge);

    const label = document.createElement("span");
    label.className = "doc-name";
    label.textContent = documentName;
    info.appendChild(label);

    item.appendChild(info);

    const deleteButton = document.createElement("button");
    deleteButton.type = "button";
    deleteButton.className = "delete-button";
    deleteButton.textContent = "Remove";
    deleteButton.title = "Remove " + documentName;

    let confirmTimer = null;
    deleteButton.addEventListener("click", function (event) {
        event.stopPropagation();
        if (!deleteButton.classList.contains("is-confirming")) {
            deleteButton.classList.add("is-confirming");
            deleteButton.textContent = "Confirm";
            confirmTimer = setTimeout(function () {
                deleteButton.classList.remove("is-confirming");
                deleteButton.textContent = "Remove";
            }, 3500);
            return;
        }
        clearTimeout(confirmTimer);
        deleteButton.disabled = true;
        deleteDocument(documentName);
    });

    item.appendChild(deleteButton);
    documentList.appendChild(item);
}

async function deleteDocument(documentName) {
    setStatus("Removing " + documentName + "...", "loading");
    try {
        const response = await fetch("/api/documents/" + encodeURIComponent(documentName), {
            method: "DELETE"
        });
        if (response.ok) {
            setStatus(documentName + " was removed.", "success");
        } else {
            setStatus("Could not delete " + documentName + ".", "error");
        }
    } catch (error) {
        setStatus("Could not delete the document.", "error");
    }
    loadDocuments();
}

async function uploadSingleFile(file) {
    const lowerName = file.name.toLowerCase();
    const hasAllowedExt = ALLOWED_EXTENSIONS.some(function (ext) {
        return lowerName.endsWith(ext);
    });
    if (!hasAllowedExt) {
        return { ok: false, message: file.name + ": unsupported format (PDF, DOCX, TXT, MD only)." };
    }
    if (file.size > MAX_FILE_SIZE) {
        return { ok: false, message: file.name + ": exceeds the 20 MB limit." };
    }

    const formData = new FormData();
    formData.append("file", file);

    try {
        const response = await fetch("/api/upload", { method: "POST", body: formData });
        const rawText = await response.text();
        let data = {};
        try {
            data = rawText ? JSON.parse(rawText) : {};
        } catch (parseError) {
            data = {};
        }
        if (response.ok) {
            return { ok: true, message: data.message || (file.name + " was added.") };
        }
        return { ok: false, message: data.error || rawText || (file.name + ": upload failed (HTTP " + response.status + ").") };
    } catch (error) {
        return { ok: false, message: file.name + ": server connection error." };
    }
}

async function uploadSelectedFiles(fileList) {
    const files = Array.from(fileList || []);
    if (files.length === 0 || isUploading) {
        return;
    }

    isUploading = true;
    uploadButton.disabled = true;

    let addedCount = 0;
    let lastSuccessMsg = "";
    const errors = [];

    for (let i = 0; i < files.length; i++) {
        const file = files[i];
        const progressLabel = files.length > 1
            ? "Indexing (" + (i + 1) + "/" + files.length + "): " + file.name + "..."
            : "Indexing " + file.name + "...";
        setStatus(progressLabel, "loading");

        const result = await uploadSingleFile(file);
        if (result.ok) {
            addedCount++;
            lastSuccessMsg = result.message;
        } else {
            errors.push(result.message);
        }
    }

    fileInput.value = "";
    isUploading = false;
    uploadButton.disabled = false;
    await loadDocuments();

    if (files.length === 1) {
        if (addedCount === 1) {
            setStatus(lastSuccessMsg, "success");
        } else {
            setStatus(errors[0] || "Upload failed.", "error");
        }
        return;
    }

    if (errors.length === 0) {
        setStatus("Added " + addedCount + " documents to the knowledge base.", "success");
    } else if (addedCount > 0) {
        setStatus("Added " + addedCount + " of " + files.length + " documents. Failed: " + errors[0], "error");
    } else {
        setStatus("Upload failed: " + errors[0], "error");
    }
}

async function sendMessage() {
    if (isSending) {
        return;
    }

    const question = messageInput.value.trim();
    if (question === "") {
        return;
    }

    const welcomeCard = chatThread.querySelector(".welcome-card");
    if (welcomeCard && chatThread.children.length === 1) {
        welcomeCard.remove();
    }

    const userMsg = addMessage(question, "user");
    transcript.push({ role: "You", time: userMsg.time, text: question, sources: [] });
    updateExportState();

    messageInput.value = "";
    autoResizeInput();

    isSending = true;
    sendButton.disabled = true;
    const replyBubble = addThinkingMessage();

    try {
        const response = await fetch("/api/chat", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ question: question, session_id: sessionId })
        });
        const data = await response.json();
        if (response.ok) {
            populateAssistantReply(replyBubble, data.answer, data.sources || []);
            transcript.push({
                role: "RagAssistant",
                time: formatTimestamp(new Date()),
                text: data.answer,
                sources: data.sources || []
            });
            updateExportState();
        } else {
            populateAssistantReply(replyBubble, "The server could not process this question.", []);
        }
    } catch (error) {
        populateAssistantReply(replyBubble, "Something went wrong while reaching the server. Please try again.", []);
    }

    isSending = false;
    sendButton.disabled = false;
    scrollToBottom();
    messageInput.focus();
}

function exportTranscript() {
    if (transcript.length === 0) {
        return;
    }
    const lines = [
        "RagAssistant Conversation Transcript",
        "Exported: " + new Date().toLocaleString(),
        "=".repeat(48),
        ""
    ];
    for (const entry of transcript) {
        lines.push("[" + entry.time + "] " + entry.role + ":");
        lines.push(entry.text);
        if (entry.sources && entry.sources.length > 0) {
            const refs = entry.sources.map(function (s) {
                return s.source + " (p." + s.page + ")";
            });
            lines.push("Sources: " + refs.join(", "));
        }
        lines.push("");
    }
    const blob = new Blob([lines.join("\n")], { type: "text/plain;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = "RagAssistant-chat.txt";
    document.body.appendChild(link);
    link.click();
    link.remove();
    URL.revokeObjectURL(url);
}

async function clearChat() {
    try {
        await fetch("/api/clear", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ session_id: sessionId })
        });
    } catch (error) {
        setStatus("Could not clear the saved conversation.", "error");
    }
    showWelcome();
}

sendButton.addEventListener("click", sendMessage);
clearButton.addEventListener("click", clearChat);
exportButton.addEventListener("click", exportTranscript);
scrollBottomBtn.addEventListener("click", scrollToBottom);
chat.addEventListener("scroll", updateScrollButtonVisibility);

uploadButton.addEventListener("click", function (event) {
    event.stopPropagation();
    fileInput.click();
});

dropZone.addEventListener("click", function () {
    fileInput.click();
});

dropZone.addEventListener("keydown", function (event) {
    if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        fileInput.click();
    }
});

dropZone.addEventListener("dragover", function (event) {
    event.preventDefault();
    dropZone.classList.add("is-dragover");
});

dropZone.addEventListener("dragleave", function () {
    dropZone.classList.remove("is-dragover");
});

dropZone.addEventListener("drop", function (event) {
    event.preventDefault();
    dropZone.classList.remove("is-dragover");
    if (event.dataTransfer && event.dataTransfer.files && event.dataTransfer.files.length > 0) {
        uploadSelectedFiles(event.dataTransfer.files);
    }
});

fileInput.addEventListener("change", function () {
    uploadSelectedFiles(fileInput.files);
});

docSearchInput.addEventListener("input", renderDocumentList);

messageInput.addEventListener("input", autoResizeInput);
messageInput.addEventListener("keydown", function (event) {
    if (event.key === "Enter" && !event.shiftKey) {
        event.preventDefault();
        sendMessage();
    }
});

sidebarToggle.addEventListener("click", function () {
    openMobileSidebar(!sidebar.classList.contains("is-open"));
});

sidebarBackdrop.addEventListener("click", function () {
    openMobileSidebar(false);
});

document.addEventListener("keydown", function (event) {
    if (event.key === "Escape" && sidebar.classList.contains("is-open")) {
        openMobileSidebar(false);
    }
    if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "k") {
        event.preventDefault();
        messageInput.focus();
    }
});

showWelcome();
loadDocuments();
