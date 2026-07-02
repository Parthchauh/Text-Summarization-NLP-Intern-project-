/**
 * app.js — Frontend logic for Dialogue Summarizer
 *
 * Handles:
 *   - API calls to FastAPI backend
 *   - Example dialogue loading
 *   - Parameter slider management
 *   - Result rendering with animations
 *   - Health check polling
 */

// ═══════════════════════════════════════════════════════════
// EXAMPLE DIALOGUES
// ═══════════════════════════════════════════════════════════
const EXAMPLES = [
    {
        title: "📱 Meeting",
        dialogue: "Hannah: Hey, do you have Betty's number?\nAmanda: Lemme check\nAmanda: Sorry, can't find it.\nAmanda: Ask Larry, he knows her better.\nHannah: I don't have Larry's number either.\nAmanda: I'll text him and ask for it.\nHannah: Thanks!",
        reference: "Hannah needs Betty's number. Amanda can't find it and will ask Larry for it.",
    },
    {
        title: "🍕 Weekend",
        dialogue: "Mike: What are you guys doing this weekend?\nAnna: I was thinking of going hiking on Saturday.\nTom: I have to work on Saturday, unfortunately.\nMike: Let's grab dinner on Sunday evening then?\nAnna: Sounds perfect.\nTom: I'm in! Where should we go?\nMike: How about that new Italian place downtown?\nAnna: Great idea!",
        reference: "Mike, Anna, and Tom will have dinner at the new Italian place on Sunday. Anna plans to go hiking on Saturday. Tom has to work.",
    },
    {
        title: "💼 Work Task",
        dialogue: "Manager: Who can take care of the client report by Friday?\nAlice: I'm swamped with the database migration.\nBob: I have some bandwidth. Send me the details.\nManager: Thanks Bob. I'll email the brief tonight.\nBob: No problem, I'll start first thing tomorrow.",
        reference: "Bob will handle the client report due Friday because Alice is busy with the database migration.",
    },
    {
        title: "🛒 Errands",
        dialogue: "Mom: Can you pick up milk and eggs on your way home?\nKevin: Yeah, I'm leaving the gym in 10 minutes.\nMom: Maybe grab a loaf of bread too, if they have fresh ones.\nKevin: Got it. Anything else?\nMom: That's all, thanks!\nKevin: No problem, be home in 20.",
        reference: "Kevin will buy milk, eggs, and possibly bread on his way home from the gym.",
    },
    {
        title: "🖥️ Tech Help",
        dialogue: "User: My laptop screen keeps freezing when I open Chrome.\nSupport: Have you tried clearing the browser cache?\nUser: Not yet, how do I do that?\nSupport: Go to Settings, Privacy, then Clear Browsing Data.\nUser: Let me try... It worked! No more freezing.\nSupport: Great. If it happens again, try updating your drivers.\nUser: Thanks for the help!",
        reference: "User's screen was freezing in Chrome. Support suggested clearing the browser cache, which fixed it.",
    },
];

// ═══════════════════════════════════════════════════════════
// DOM REFERENCES
// ═══════════════════════════════════════════════════════════
const dialogueInput = document.getElementById("dialogueInput");
const referenceInput = document.getElementById("referenceInput");
const generateBtn = document.getElementById("generateBtn");
const btnText = document.getElementById("btnText");
const btnLoading = document.getElementById("btnLoading");
const resultCard = document.getElementById("resultCard");
const summaryText = document.getElementById("summaryText");
const rougeCard = document.getElementById("rougeCard");
const statsCard = document.getElementById("statsCard");
const emptyState = document.getElementById("emptyState");
const healthDot = document.getElementById("healthDot");
const healthText = document.getElementById("healthText");
const exampleButtonsContainer = document.getElementById("exampleButtons");

// Parameter elements
const paramSliders = {
    beams: { slider: document.getElementById("paramBeams"), display: document.getElementById("paramBeamsVal") },
    maxTokens: { slider: document.getElementById("paramMaxTokens"), display: document.getElementById("paramMaxTokensVal") },
    ngram: { slider: document.getElementById("paramNgram"), display: document.getElementById("paramNgramVal") },
    lenPenalty: { slider: document.getElementById("paramLenPenalty"), display: document.getElementById("paramLenPenaltyVal") },
    repPenalty: { slider: document.getElementById("paramRepPenalty"), display: document.getElementById("paramRepPenaltyVal") },
};

// ═══════════════════════════════════════════════════════════
// INITIALIZATION
// ═══════════════════════════════════════════════════════════
document.addEventListener("DOMContentLoaded", () => {
    renderExampleButtons();
    initSliders();
    checkHealth();

    // Periodic health check
    setInterval(checkHealth, 30000);
});

// ═══════════════════════════════════════════════════════════
// EXAMPLE BUTTONS
// ═══════════════════════════════════════════════════════════
function renderExampleButtons() {
    EXAMPLES.forEach((ex, index) => {
        const btn = document.createElement("button");
        btn.className = "example-btn";
        btn.innerHTML = ex.title;
        btn.addEventListener("click", () => loadExample(index));
        exampleButtonsContainer.appendChild(btn);
    });
}

function loadExample(index) {
    const ex = EXAMPLES[index];
    dialogueInput.value = ex.dialogue;
    referenceInput.value = ex.reference;

    // Flash the textarea border
    dialogueInput.classList.add("ring-2", "ring-accent-500/40");
    setTimeout(() => dialogueInput.classList.remove("ring-2", "ring-accent-500/40"), 800);
}

// ═══════════════════════════════════════════════════════════
// PARAMETER SLIDERS
// ═══════════════════════════════════════════════════════════
function initSliders() {
    Object.values(paramSliders).forEach(({ slider, display }) => {
        slider.addEventListener("input", () => {
            display.textContent = slider.value;
        });
    });
}

function getParams() {
    return {
        num_beams: parseInt(paramSliders.beams.slider.value),
        max_new_tokens: parseInt(paramSliders.maxTokens.slider.value),
        no_repeat_ngram_size: parseInt(paramSliders.ngram.slider.value),
        length_penalty: parseFloat(paramSliders.lenPenalty.slider.value),
        repetition_penalty: parseFloat(paramSliders.repPenalty.slider.value),
    };
}

// ═══════════════════════════════════════════════════════════
// HEALTH CHECK
// ═══════════════════════════════════════════════════════════
async function checkHealth() {
    try {
        const res = await fetch("/api/health");
        const data = await res.json();

        if (data.model_loaded) {
            healthDot.className = "w-2 h-2 rounded-full bg-emerald-400";
            healthText.textContent = "Model Ready";
            healthText.className = "text-emerald-400";
        } else {
            healthDot.className = "w-2 h-2 rounded-full bg-yellow-400 animate-pulse";
            healthText.textContent = "Loading Model...";
            healthText.className = "text-yellow-400";
        }
    } catch {
        healthDot.className = "w-2 h-2 rounded-full bg-red-400";
        healthText.textContent = "Disconnected";
        healthText.className = "text-red-400";
    }
}

// ═══════════════════════════════════════════════════════════
// GENERATE SUMMARY
// ═══════════════════════════════════════════════════════════
generateBtn.addEventListener("click", generateSummary);

async function generateSummary() {
    const dialogue = dialogueInput.value.trim();
    if (!dialogue) {
        showToast("Please enter a dialogue to summarize.");
        return;
    }

    // Set loading state
    setLoading(true);

    const reference = referenceInput.value.trim();
    const params = getParams();

    try {
        const res = await fetch("/api/summarize", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                dialogue,
                reference: reference || null,
                ...params,
            }),
        });

        if (!res.ok) {
            const err = await res.json();
            throw new Error(err.detail || "Server error");
        }

        const data = await res.json();
        showResults(data);
    } catch (error) {
        showToast(`Error: ${error.message}`);
    } finally {
        setLoading(false);
    }
}

// ═══════════════════════════════════════════════════════════
// DISPLAY RESULTS
// ═══════════════════════════════════════════════════════════
function showResults(data) {
    // Hide empty state
    emptyState.classList.add("hidden");

    // Show summary
    summaryText.textContent = data.summary;
    resultCard.classList.remove("hidden");
    resultCard.classList.add("result-reveal");

    // Show stats
    document.getElementById("statLatency").textContent = `${data.latency_ms} ms`;
    document.getElementById("statModel").textContent = data.model_source;
    document.getElementById("statInputTokens").textContent = data.input_tokens;
    document.getElementById("statOutputTokens").textContent = data.output_tokens;
    statsCard.classList.remove("hidden");
    statsCard.classList.add("result-reveal");

    // Show ROUGE if available
    if (data.rouge) {
        document.getElementById("rouge1").textContent = data.rouge["ROUGE-1"].toFixed(1);
        document.getElementById("rouge2").textContent = data.rouge["ROUGE-2"].toFixed(1);
        document.getElementById("rougeL").textContent = data.rouge["ROUGE-L"].toFixed(1);
        rougeCard.classList.remove("hidden");
        rougeCard.classList.add("result-reveal");

        // Animate metric values
        animateMetrics(data.rouge);
    } else {
        rougeCard.classList.add("hidden");
    }

    // Remove animation classes after animation completes
    setTimeout(() => {
        resultCard.classList.remove("result-reveal");
        statsCard.classList.remove("result-reveal");
        rougeCard.classList.remove("result-reveal");
    }, 600);
}

function animateMetrics(rouge) {
    const metrics = [
        { id: "rouge1", value: rouge["ROUGE-1"] },
        { id: "rouge2", value: rouge["ROUGE-2"] },
        { id: "rougeL", value: rouge["ROUGE-L"] },
    ];

    metrics.forEach(({ id, value }) => {
        const el = document.getElementById(id);
        let current = 0;
        const target = value;
        const duration = 800;
        const startTime = performance.now();

        function animate(currentTime) {
            const elapsed = currentTime - startTime;
            const progress = Math.min(elapsed / duration, 1);

            // Ease out cubic
            const eased = 1 - Math.pow(1 - progress, 3);
            current = target * eased;

            el.textContent = current.toFixed(1);

            if (progress < 1) {
                requestAnimationFrame(animate);
            }
        }

        requestAnimationFrame(animate);
    });
}

// ═══════════════════════════════════════════════════════════
// UI HELPERS
// ═══════════════════════════════════════════════════════════
function setLoading(loading) {
    generateBtn.disabled = loading;
    btnText.classList.toggle("hidden", loading);
    btnLoading.classList.toggle("hidden", !loading);

    if (loading) {
        btnLoading.classList.add("flex");
    } else {
        btnLoading.classList.remove("flex");
    }
}

function showToast(message) {
    // Remove existing toasts
    document.querySelectorAll(".toast-error").forEach((el) => el.remove());

    const toast = document.createElement("div");
    toast.className = "toast-error";
    toast.textContent = message;
    document.body.appendChild(toast);

    setTimeout(() => {
        toast.style.opacity = "0";
        toast.style.transition = "opacity 0.3s ease";
        setTimeout(() => toast.remove(), 300);
    }, 4000);
}

// Keyboard shortcut: Ctrl+Enter to generate
document.addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
        generateSummary();
    }
});
