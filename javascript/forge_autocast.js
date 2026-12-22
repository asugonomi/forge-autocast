// Use the host's active card argument. Do not parse or evaluate card HTML.
(() => {
    "use strict";
    const tag = /<(?:lora|lyco):([^:<>]+)(?::[^<>]*)?>/i;
    const prompts = "#aac_fields .aac-prompt, #aac_region_text textarea";
    const clean = text => text.replace(/^[\s,]+|[\s,]+$/g, "");
    const parts = text => text.split(",").map(clean).filter(Boolean);

    function insert(area, text) {
        const next = text.match(tag);
        if (!next) return;
        const value = area.value;
        const cursor = area.selectionStart;
        const split = area.classList.contains("aac-prompt");
        const from = split ? 0 : value.slice(0, cursor).lastIndexOf("\n") + 1;
        const end = split ? -1 : value.indexOf("\n", cursor);
        const line = value.slice(from, end < 0 ? value.length : end);
        const head = split ? null : line.match(/^\s*([a-z])\s*[:：]\s*/i);
        const label = split ? "field" : head ? head[1].toUpperCase() : String.fromCharCode(65 + value.slice(0, from).split("\n").length - 1);
        if (!split && label > "Z") return;
        const prefix = split ? "" : label + ": ";
        const body = line.slice(head?.[0].length || 0);
        const current = body.match(tag);
        const remove = current && current[1].toLowerCase() === next[1].toLowerCase();
        const old = area._aacCards?.get(label);
        let before, after;
        if (current) {
            // Only remove words we inserted, and only if the recorded span remains intact.
            const known = old && current.index === old.at && body.startsWith(old.text, old.at)
                && /^(?:\s*,|$)/.test(body.slice(old.at + old.text.length));
            before = body.slice(0, current.index);
            after = body.slice(current.index + (known ? old.text.length : current[0].length));
        } else {
            let pos = Math.max(0, cursor - from - (head?.[0].length || 0));
            // A click inside a tag must not split it in two.
            if (pos && pos < body.length && !/,\s*$/.test(body.slice(0, pos)) && !/^\s*,/.test(body.slice(pos))) {
                const comma = body.indexOf(",", pos);
                pos = comma < 0 ? body.length : comma;
            }
            before = body.slice(0, pos);
            after = body.slice(pos);
        }
        before = clean(before);
        after = clean(after);
        const seen = new Set(parts(before + "," + after).map(s => s.toLowerCase()));
        const words = parts(text.replace(tag, "")).filter(word => {
            const key = word.toLowerCase();
            if (seen.has(key)) return false;
            seen.add(key);
            return true;
        });
        const added = remove ? "" : [next[0], ...words].join(", ");
        const left = [before, added].filter(Boolean).join(", ");
        const replacement = prefix + [left, after].filter(Boolean).join(", ");
        area._aacCards ??= new Map();
        if (remove) area._aacCards.delete(label);
        else area._aacCards.set(label, {at: left.length - added.length, text: added});
        const scroll = area.scrollTop;
        area.setRangeText(replacement, from, from + line.length, "end");
        const caret = from + prefix.length + left.length;
        area.setSelectionRange(caret, caret);
        updateInput(area);
        area.scrollTop = scroll;
    }

    // Use Forge's own card weight and activation text first. A missing trigger
    // never blocks tag insertion or changes a later edit.
    function choose(area, card, text) {
        const match = text.match(tag);
        const name = card.dataset.name;
        insert(area, text);
        const snapshot = area.value;
        if (!name || !area.matches(".aac-prompt") || clean(text.replace(tag, "")) ||
            !snapshot.includes(match[0])) return;
        const row = area.closest(".aac-person");
        const marker = area._aacCards?.get("field");
        if (!marker) return;
        fetch("./forge-autocast/trigger?name=" + encodeURIComponent(name), {cache:"no-store"})
            .then(response => response.ok ? response.json() : null)
            .then(word => {
                if (!word || !row?.isConnected || !row.contains(area) || area.value !== snapshot ||
                    marker !== area._aacCards?.get("field")) return;
                const present = new Set(parts(snapshot).map(s => s.toLowerCase()));
                const extra = parts(word).filter(s => {
                    const key = s.toLowerCase();
                    if (present.has(key)) return false;
                    present.add(key);
                    return true;
                });
                if (!extra.length || Array.from(snapshot + ", " + extra.join(", ")).length > 600) return;
                const pos = marker.at + marker.text.length;
                const suffix = ", " + extra.join(", ");
                marker.text += suffix;
                area.setRangeText(suffix, pos, pos, "preserve");
                updateInput(area);
            }).catch(error => console.warn("[AutoCast] Trigger lookup failed", error));
    }

    onUiLoaded(() => {
        const app = gradioApp();
        const slot = app.querySelector("#aac_slot");
        if (!slot || slot.dataset.aacBound) return;
        slot.dataset.aacBound = "1";
        let target = null;
        const en = slot.querySelector("#aac_fields")?.lang === "en";
        const t = (ja, english) => en ? english : ja;
        let lastFolder = "";
        function openPicker(area) {
            const dialog = document.createElement("dialog");
            dialog.className = "aac-picker";
            const add = (parent, node, text) => {
                const el = document.createElement(node);
                if (node === "button") el.type = "button";
                if (text) el.textContent = text;
                parent.append(el);
                return el;
            };
            const bar = add(dialog, "header");
            const title = area.id.slice(-1) + " · LoRA";
            dialog.setAttribute("aria-label", title);
            add(bar, "strong", title);
            const folders = add(bar, "select");
            folders.setAttribute("aria-label", t("フォルダー", "Folder"));
            const search = add(bar, "input");
            search.type = "search";
            search.placeholder = t("LoRAを検索", "Search LoRAs");
            search.setAttribute("aria-label", search.placeholder);
            add(bar, "button", t("閉じる", "Close")).onclick = () => dialog.close();
            const grid = add(dialog, "div");
            grid.className = "aac-results";
            const cards = Array.from(app.querySelectorAll("#txt2img_lora_cards .card[data-name]"), card => {
                const path = (card.querySelector(".search_terms")?.textContent || "").replaceAll("\\", "/");
                const folder = path.slice(0, Math.max(0, path.lastIndexOf("/")));
                return {card, folder, name:card.dataset.name, hidden:!!card.querySelector(".search_only")};
            });
            folders.add(new Option(t("全フォルダー", "All folders"), ""));
            for (const path of [...new Set(cards.filter(c=>!c.hidden).map(c=>c.folder))].sort()) {
                if (path) folders.add(new Option(path, path));
            }
            folders.value = lastFolder;
            if (folders.selectedIndex < 0) folders.selectedIndex = 0;
            let items, count;
            function more() {
                const page = document.createDocumentFragment();
                for (const {card, name, folder} of items.slice(count, count + 48)) {
                    count++;
                    const button = add(page, "button");
                    button.title = folder + "/" + name;
                    const src = card.querySelector("img.preview")?.getAttribute("src");
                    if (src && new URL(src, document.baseURI).origin === location.origin) {
                        const image = add(button, "img");
                        image.loading = "lazy";
                        image.alt = "";
                        image.src = src;
                    }
                    add(button, "span", name);
                    button.onclick = () => {
                        if (!card.isConnected || !area.isConnected) return dialog.close();
                        dialog.close();
                        area.focus({preventScroll:true});
                        target = null;
                        redirectCard(area, card, () => card.click());
                        target = area.closest(".aac-person");
                    };
                }
                grid.append(page);
            }
            function render() {
                lastFolder = folders.value;
                const term = search.value.trim().toLowerCase();
                items = cards.filter(c => (!lastFolder || lastFolder === c.folder)
                    && (!c.hidden || term) && c.name.toLowerCase().includes(term));
                count = 0;
                grid.replaceChildren();
                grid.scrollTop = 0;
                if (!items.length) add(grid, "p", cards.length ? t("該当なし", "No matches")
                    : t("LoRAタブで一覧を更新してください", "Refresh the LoRA tab first."));
                more();
                if (dialog.open && count < items.length && grid.scrollHeight <= grid.clientHeight) more();
            }
            grid.onscroll = () => {
                if (count < items.length && grid.scrollHeight - grid.scrollTop - grid.clientHeight < 250) more();
            };
            folders.onchange = search.oninput = render;
            dialog.onclose = () => dialog.remove();
            dialog.onclick = event => {
                if (event.target === dialog) dialog.close();
            };
            slot.append(dialog);
            dialog.showModal();
            render();
            search.focus();
        }
        slot.addEventListener("click", event => {
            const button = event.target.closest(".aac-browse");
            if (button) openPicker(button.closest(".aac-person").querySelector(".aac-prompt"));
        });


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
        function redirectCard(area, card, click) {
            const original = window.cardClicked;
            if (typeof original !== "function") return;
            function restore() {
                if (window.cardClicked === redirect) window.cardClicked = original;
            }
            function redirect(tab, text) {
                restore();
                if (tab !== "txt2img" || !tag.test(text)) return original.apply(this, arguments);
                choose(area, card, text);
            }
            window.cardClicked = redirect;
            if (click) {
                try { click(); } finally { restore(); }
            } else {
                setTimeout(restore, 0);
            }
        }
        app.addEventListener("click", event => {
            const card = event.target.closest("#txt2img_lora_cards .card");
            if (!card || !target || !target.isConnected || event.target.closest(".button-row")
                || !app.querySelector("#aac_enable input")?.checked) return;
            redirectCard(target.querySelector(".aac-prompt") || target, card);
        }, true);
    });
})();
