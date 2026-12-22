// Use the host's active card argument. Do not parse or evaluate card HTML.
(() => {
    "use strict";
    const tag = /<(?:lora|lyco):([^:<>]+)(?::[^<>]*)?>/i;
    const prompts = "#aac_fields .aac-prompt, #aac_region_text textarea";
    const clean = text => text.replace(/^[\s,]+|[\s,]+$/g, "");
    const parts = text => text.split(",").map(clean).filter(Boolean);

    function insert(area, text) {
        const value = area.value;
        const cursor = area.selectionStart;
        const split = area.classList.contains("aac-prompt");
        const from = split ? 0 : value.slice(0, cursor).lastIndexOf("\n") + 1;
        const to = split ? -1 : value.indexOf("\n", cursor);
        const line = value.slice(from, to < 0 ? value.length : to);
        const head = split ? null : line.match(/^\s*([a-z])\s*[:：]\s*/i);
        const label = head ? head[1].toUpperCase() : String.fromCharCode(65 + value.slice(0, from).split("\n").length - 1);
        if (label > "Z") return;
        let body = line.slice(head?.[0].length || 0);
        const current = body.match(tag);
        const next = text.match(tag);
        if (!next) return;
        const remove = current && current[1].toLowerCase() === next[1].toLowerCase();
        const words = parts(text.replace(tag, ""));
        const old = area._aacCards?.get(label);
        if (current) {
            body = body.replace(tag, "");
            // Keep attributes appended after the card. An edited trigger
            // or a reordered line belongs to the user and is left intact.
            if (old && line.startsWith(old.line)) {
                const tail = line.slice(old.line.length);
                if (!tail || /^\s*,/.test(tail)) body = old.previous + tail;
            }
        }
        const previous = clean(body);
        const content = parts(previous);
        if (!remove) {
            const supplied = new Set(words.map(s => s.toLowerCase()));
            body = [next[0], ...words, ...content.filter(s => !supplied.has(s.toLowerCase()))].join(", ");
        } else {
            body = previous;
        }
        const replacement = split ? body : label + ": " + body;
        area._aacCards ??= new Map();
        if (remove) area._aacCards.delete(label);
        else area._aacCards.set(label, {line: replacement, previous});
        const scroll = area.scrollTop;
        area.setRangeText(replacement, from, from + line.length, "end");
        updateInput(area);
        area.scrollTop = scroll;
    }

    onUiLoaded(() => {
        const app = gradioApp();
        const slot = app.querySelector("#aac_slot");
        if (!slot || slot.dataset.aacBound) return;
        slot.dataset.aacBound = "1";
        let target = null;
        function complete(area) {
            if (!app.querySelector("#aac_enable input")?.checked || typeof window.addAutocompleteToArea !== "function" || !app.querySelector("#txt2img_prompt .autocompleteParent")
                || area.parentElement.querySelector(".autocompleteParent") || area.dataset.aacTac) return;
            try {
                window.addAutocompleteToArea(area);
                area.dataset.aacTac = "1";
            } catch (error) {
                console.warn("[AutoCast] Could not connect tag completion", error);
            }
        }
        app.addEventListener("focusin", event => {
            const el = event.target;
            if (el.matches(prompts)) {
                complete(el);
                target = el.closest(".aac-person") || el;
            } else if (el.matches("textarea, [contenteditable=true]")) target = null;
        }, true);
        slot.addEventListener("input", event => {
            if (event.target.matches(prompts) && event.target.getClientRects().length) complete(event.target);
            if (event.target.closest("#aac_enable")) target = null;
        }, true);
        // Limit the redirect to a single txt2img LoRA click, including the case
        // where another extension consumes the click before Forge handles it.
        app.addEventListener("click", event => {
            if (!target || !event.target.closest("#txt2img_lora_cards .card")
                || !target.isConnected || !target.getClientRects().length
                || !app.querySelector("#aac_enable input")?.checked) return;
            const original = window.cardClicked;
            if (typeof original !== "function") return;
            const area = target.querySelector(".aac-prompt") || target;
            function restore() {
                if (window.cardClicked === redirect) window.cardClicked = original;
            }
            function redirect(tab, text) {
                restore();
                if (tab !== "txt2img" || !tag.test(text)) return original.apply(this, arguments);
                insert(area, text);
            }
            window.cardClicked = redirect;
            setTimeout(restore, 0);
        }, true);
    });
})();
