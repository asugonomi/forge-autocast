// The editor is a view of the existing Forge field. No API slot is added per person.
(() => {
    "use strict";
    const letter = i => String.fromCharCode(65 + i);
    const index = key => key.charCodeAt(0) - 65;
    const tags = text => text.split(/[\r\n\v\f\x1c-\x1e\x85\u2028\u2029]+/)
        .map(line => line.trim()).filter(Boolean)
        .reduce((s, t) => s ? s + (/,$/.test(s) || /^,/.test(t) ? " " : ", ") + t : t, "");

    function unpack(raw) {
        const entries = new Map();
        for (const line of raw.split(/\r\n?|\n/)) {
            if (!line.trim()) continue;
            const m = line.match(/^\s*([a-z])\s*[:：]\s*(.*)$/i);
            if (!m) return null;
            const key = index(m[1].toUpperCase());
            if (entries.has(key)) return null;
            entries.set(key, m[2]);
        }
        return entries;
    }

    onUiLoaded(() => {
        const app = gradioApp();
        const slot = app.querySelector("#aac_slot");
        const root = slot?.querySelector("#aac_fields");
        const field = () => slot.querySelector("#aac_region_text textarea");
        const coordinates = () => slot.querySelector("#aac_coords textarea");
        if (!root || !field() || root.dataset.ready) return;

        const english = slot.querySelector("#aac_fields")?.lang === "en";
        const tr = (ja, en) => english ? en : ja;

        function make(parent, name, cls, label) {
            const node = document.createElement(name);
            node.className = cls;
            if (name === "button") node.type = "button";
            if (label) node.textContent = label;
            parent.appendChild(node);
            return node;
        }
        make(root, "div", "aac-heading", tr("人物別プロンプト", "Individual prompts"));
        const list = make(root, "div", "aac-edit-list");
        // A delayed completion may still need its result element after deletion.
        // Keep registered editors attached and reuse them, up to the field limit.
        const spare = make(root, "div", "aac-spare");
        spare.hidden = true;
        const actions = make(root, "div", "aac-actions");
        const add = make(actions, "button", "aac-add", tr("＋ 人物を追加", "+ Add person"));
        const undo = make(actions, "button", "aac-undo");
        const note = make(root, "div", "aac-notice");
        note.setAttribute("role", "status");
        let previous, removed;

        const boxes = () => Array.from(list.querySelectorAll("textarea.aac-prompt"));
        function create(text="", at=list.children.length) {
            const row = make(list, "div", "aac-person");
            make(row, "label", "aac-letter");
            // The host handles selection weights and tag order on .prompt textareas.
            let area;
            if (spare.firstElementChild) {
                const wrap = row.appendChild(spare.firstElementChild);
                area = wrap.querySelector("textarea");
                area.disabled = false;
                area.classList.add("aac-prompt");
            } else {
                const wrap = make(row, "div", "aac-entry prompt");
                area = make(wrap, "textarea", "aac-prompt");
                area.spellcheck = false;
                area.autocomplete = "off";
                area.rows = 1;
            }
            area.value = text;
            make(row, "button", "aac-browse", "LoRA");
            const del = make(row, "button", "aac-remove", tr("削除", "Remove"));
            del.onclick = () => remove(row);
            if (at < list.children.length-1) list.insertBefore(row, list.children[at]);
            return area;
        }

        function retire(row) {
            const area = row.querySelector(".aac-prompt");
            if (area.dataset.aacTac) {
                area.disabled = true;
                area.removeAttribute("id");
                area.classList.remove("aac-prompt");
                area.value = "";
                delete area._aacCards;
                spare.appendChild(area.parentElement);
            }
            row.remove();
        }

        function refresh() {
            const count = list.children.length;
            Array.from(list.children).forEach((row, i) => {
                const key = letter(i);
                const area = row.querySelector(".aac-prompt");
                const label = row.querySelector(".aac-letter");
                const del = row.querySelector(".aac-remove");
                area.id = "aac_prompt_" + key;
                area.setAttribute("aria-label", key+tr(" のプロンプト", " prompt"));
                area.placeholder = [tr("<lora:名前:1>, red coat", "<lora:name:1>, red coat"), "short blonde hair, blue jacket"][i] || tr("キャラクターや小物のタグ", "Character or object tags");
                row.querySelector(".aac-browse").setAttribute("aria-label", key+tr(" のLoRAを選択", " · Choose LoRA"));
                label.htmlFor = area.id;
                label.textContent = key;
                del.hidden = count === 1;
                del.title = key+tr(" の入力欄を削除", " · Remove field");
                del.setAttribute("aria-label", del.title);
            });
            slot.dispatchEvent(new Event("aac-fields"));
            add.disabled = count >= 26;
            undo.hidden = !removed;
            if (removed) undo.textContent = letter(removed.at) + tr(" の削除を戻す", " · Undo removal");
        }

        function publish() {
            const lines = [];
            const fields = boxes();
            let gap = "", warning = "";
            fields.forEach((area, i) => {
                const text = tags(area.value);
                if (!text) {
                    if (!gap) gap = letter(i);
                    return;
                }
                if (gap) warning = gap+tr(" が空です。タグを入力するか欄を削除してください。", " is empty. Add tags or remove the field.");
                if (Array.from(text).length > 600) warning = letter(i)+tr(" は600文字以内にしてください。", " exceeds 600 characters.");
                lines.push(letter(i)+": "+text);
            });
            note.textContent = warning;
            previous = lines.join("\n");
            const area = field();
            if (area.value !== previous) {
                area.value = previous;
                updateInput(area);
            }
        }

        // The labels are positional. Keep the person's point and object kind
        // with their text when an earlier row is deleted or brought back.
        function adjust(at, restore) {
            const input = coordinates();
            if (!input?.value && !restore?.point) return;
            let data;
            try {
                data = JSON.parse(input.value || "{}");
                if (!data || Array.isArray(data) || typeof data !== "object" ||
                    !Object.entries(data).every(([k, v]) => /^[A-Z]$/.test(k) && Array.isArray(v) && v.length >= 2)) return;
            } catch { return; }
            const mapped = {};
            for (const [key, entry] of Object.entries(data)) {
                const i = index(key);
                if (i === at && !restore) {
                    removed.point = entry;
                    continue;
                }
                mapped[letter(i < at ? i : i + (restore ? 1 : -1))] = entry;
            }
            let occupied = false;
            if (restore?.point) {
                occupied = Object.values(mapped).some(v => v[0] === restore.point[0] && v[1] === restore.point[1]);
                if (!occupied) mapped[letter(at)] = restore.point;
            }
            const keys = Object.keys(mapped).sort();
            input.value = keys.length ? JSON.stringify(Object.fromEntries(keys.map(k=>[k,mapped[k]]))) : "";
            updateInput(input);
            return occupied;
        }

        function remove(row) {
            if (list.children.length < 2) return;
            const at = Array.from(list.children).indexOf(row);
            if (at < 0) return;
            const area = row.querySelector(".aac-prompt");
            removed = {text: area.value, cards: area._aacCards, at};
            retire(row);
            adjust(at);
            refresh();
            publish();
            undo.focus({preventScroll:true});
        }
        undo.onclick = () => {
            if (!removed) return;
            const {text, cards, at} = removed;
            const area = create(text, at);
            area._aacCards = cards;
            const occupied = adjust(at, removed);
            removed = null;
            refresh();
            publish();
            if (occupied) note.textContent = tr("元の位置は使用中です。戻した人物の位置を指定してください。", "Position already in use. Set a new position for the restored entry.");
            area.focus();
        };
        add.onclick = () => {
            if (list.children.length >= 26) return;
            const area = create();
            removed = null;
            refresh();
            area.focus();
        };
        list.addEventListener("input", event => {
            if (event.target.matches(".aac-prompt")) publish();
        });

        // Accept the A/B block format used in older instructions and PNGs.
        list.addEventListener("paste", event => {
            const area = event.target;
            if (!area.matches(".aac-prompt") || !event.clipboardData) return;
            const text = event.clipboardData.getData("text/plain");
            const entries = unpack(text);
            if (!entries?.size) {
                if (!entries && text.match(/^\s*[A-Za-z]\s*[:：]/gm)?.length >= 2) {
                    event.preventDefault();
                    note.textContent = tr("貼り付ける各行の先頭を確認してください。A、Bなどは1回ずつ使えます。", "Start each line with a different letter, such as A or B.");
                }
                return;
            }
            if (entries.size === 1) {
                const [[, value]] = entries;
                event.preventDefault();
                area.setRangeText(value, area.selectionStart, area.selectionEnd, "end");
                updateInput(area);
                return;
            }
            event.preventDefault();
            const fields = boxes();
            for (const i of entries.keys()) {
                const target = fields[i];
                if (target?.value.trim() && (target !== area || target.selectionStart || target.selectionEnd !== target.value.length)) {
                    note.textContent = letter(i)+tr(" に入力があるため、まとめて貼り付けませんでした。", " already has content. Paste canceled.");
                    return;
                }
            }
            const last = Math.max(...entries.keys());
            while (fields.length <= last) fields.push(create());
            for (const [i, value] of entries) {
                fields[i].value = value;
                delete fields[i]._aacCards;
            }
            removed = null;
            refresh();
            publish();
        });

        function fill(entries, count) {
            while (list.firstElementChild) retire(list.firstElementChild);
            for (let i=0; i<count; ++i) create(entries.get(i) || "");
            note.textContent = "";
            removed = null;
            refresh();
        }

        // PNG Info replaces the serialized field through Gradio without an input event.
        function sync() {
            const area = field();
            if (!area || area.value === previous) return;
            const entries = unpack(area.value);
            if (!entries) {
                delete root.dataset.ready;
                previous = undefined;
                return;
            }
            previous = area.value;
            fill(entries, entries.size ? Math.max(...entries.keys())+1 : 2);
            root.dataset.ready = "1";
        }
        slot.addEventListener("input", event => {
            if (event.target.closest("#aac_region_text")) sync();
        });
        onAfterUiUpdate(sync);
        sync();
    });
})();
