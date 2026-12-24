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

    // Send at most a 1 MP working copy to Forge. SnapRef encodes 0.4 MP.
    // Use the browser's oriented image dimensions, including EXIF rotation.
    async function workingCopy(file) {
        const source = new Image();
        const url = URL.createObjectURL(file);
        try {
            source.src = url;
            await source.decode();
            const w = source.naturalWidth, h = source.naturalHeight;
            const scale = Math.min(1, 2048 / Math.max(w, h), 1024 / Math.sqrt(w * h));
            if (scale === 1 && file.size <= 4 * 1024 ** 2) return file;
            const canvas = document.createElement("canvas");
            canvas.width = Math.max(1, Math.round(w * scale));
            canvas.height = Math.max(1, Math.round(h * scale));
            const ctx = canvas.getContext("2d");
            ctx.imageSmoothingQuality = "high";
            ctx.drawImage(source, 0, 0, canvas.width, canvas.height);
            return await new Promise((resolve, reject) => {
                canvas.toBlob(result => result ? resolve(result) : reject(), "image/png");
            });
        } finally {
            URL.revokeObjectURL(url);
        }
    }

    function dataUrl(file) {
        return new Promise((resolve, reject) => {
            const reader = new FileReader();
            reader.onerror = reject;
            reader.onload = () => resolve(reader.result);
            reader.readAsDataURL(file);
        });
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
        const transport = () => slot.querySelector("#aac_reference_data textarea");
        const options = make(root, "label", "aac-ref-options");
        options.hidden = true;
        const placementHint = make(options, "span", "", tr("全員の位置を指定してください　", "Place every marker　"));
        options.append(tr("参照精度 ", "Precision "));
        const precision = make(options, "select", "");
        for (const kind of ["bf16", "fp8"]) make(precision, "option", "", kind.toUpperCase()).value = kind;
        precision.onchange = sendRefs;

        function sendRefs() {
            const target = transport();
            if (!target) return;
            const people = {};
            let pending = false;
            boxes().forEach((area,i) => {
                const ref = area._reference;
                if (!ref?.enabled || !ref.strength) return;
                if (!ref.image || ref.busy) pending = true;
                people[letter(i)] = {id:ref.id, mode:ref.mode, strength:ref.strength, image:ref.image};
            });
            options.hidden = !Object.keys(people).length;
            updateHint();
            delete target.dataset.handled;
            target.value = pending ? "pending" : options.hidden ? "" :
                JSON.stringify({v:1, precision:precision.value, people});
            updateInput(target);
        }

        function reference(area, state) {
            const ref = area._reference = state || {id:Array.from(crypto.getRandomValues(new Uint32Array(3))).join("-"), enabled:false, strength:1, mode:"char"};
            const group = make(area.parentElement, "details", "aac-reference");
            const summary = make(group, "summary", "");
            const label = make(group, "label", "");
            const enabled = make(label, "input", "");
            enabled.type = "checkbox";
            label.append(tr(" 画像参照（実験）", " Use image (experimental)"));
            const mode = make(group, "select", "aac-ref-mode");
            mode.setAttribute("aria-label", tr("参照モード", "Reference mode"));
            make(mode, "option", "", tr("キャラ再現", "Character")).value = "char";
            make(mode, "option", "", tr("画風再現", "Style")).value = "style";
            make(mode, "option", "", tr("キャラ＋画風", "Character & Style")).value = "cs";
            mode.value = ref.mode;
            const choose = make(group, "button", "aac-choose");
            const file = make(group, "input", "aac-file");
            file.hidden = true;
            choose.onclick = () => file.click();
            file.type = "file";
            file.accept = "image/png,image/jpeg,image/webp";
            const preview = make(group, "img", "");
            preview.alt = tr("参照画像", "Reference");
            const power = make(group, "label", "", tr("強度 ", "Strength "));
            const value = make(power, "input", "");
            Object.assign(value, {type:"number",min:"0",max:"2",step:"0.05",value:ref.strength});
            const clear = make(group, "button", "");
            const message = make(group, "span", "");
            message.setAttribute("role", "status");
            function caption() {
                const title = mode.selectedOptions[0].textContent;
                const status = ref.busy ? tr("読込中", "Loading") :
                    ref.image ? ref.strength : tr("画像が必要です", "Choose image");
                summary.textContent = "SnapRef" + (ref.enabled ? " · " + title + " · " + status : "");
            }
            function show() {
                caption();
                enabled.checked = ref.enabled;
                choose.textContent = ref.image ? tr("画像を差し替え", "Replace image") : tr("画像を選択", "Choose image");
                preview.hidden = !ref.image;
                clear.hidden = !ref.image && !ref.busy && !message.textContent;
                clear.textContent = ref.image ? tr("画像を削除", "Clear image") : tr("取り消す", "Cancel");
                if (ref.image && !preview.hasAttribute("src")) preview.src = "data:"+ref.type+";base64,"+ref.image;
                if (!ref.image) preview.removeAttribute("src");
            }
            function update() { show(); sendRefs(); publish(); }
            mode.onchange = () => { ref.mode = mode.value; caption(); sendRefs(); };
            enabled.onchange = () => { ref.enabled = enabled.checked; update(); };
            value.oninput = () => {
                ref.strength = Math.min(2, Math.max(0, Number(value.value)));
                caption();
                sendRefs();
            };
            value.onchange = () => { value.value = ref.strength; show(); };
            clear.onclick = () => {
                ref.busy = ref.image = null;
                ref.enabled = false;
                message.textContent = file.value = "";
                update();
            };
            async function load(pic) {
                if (!pic) return;
                const job = ref.busy = {};
                ref.enabled = true;
                ref.image = null;
                message.textContent = file.value = "";
                update();
                try {
                    if (!["image/png","image/jpeg","image/webp"].includes(pic.type)) throw new TypeError();
                    const small = await workingCopy(pic);
                    if (ref.busy !== job) return;
                    const url = await dataUrl(small);
                    if (ref.busy !== job) return;
                    ref.type = small.type;
                    ref.image = url.split(",")[1];
                } catch {
                    if (ref.busy !== job) return;
                    message.textContent = tr("PNG・JPEG・WebPの静止画を選び直してください", "Choose a still PNG, JPEG or WebP.");
                } finally {
                    if (ref.busy === job) {
                        ref.busy = null;
                        if (group.isConnected) update();
                    }
                }
            }
            file.onchange = () => load(file.files[0]);
            group.ondragover = e => { e.preventDefault(); e.stopPropagation(); };
            group.ondrop = e => { e.preventDefault(); e.stopPropagation(); load(e.dataTransfer.files[0]); };
            show();
        }

        function create(text="", at=list.children.length, state=null) {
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
            reference(area, state);
            make(row, "button", "aac-browse", "LoRA");
            const del = make(row, "button", "aac-remove", tr("削除", "Remove"));
            del.onclick = () => remove(row);
            if (at < list.children.length-1) list.insertBefore(row, list.children[at]);
            return area;
        }

        function retire(row) {
            const area = row.querySelector(".aac-prompt");
            area.parentElement.querySelector(".aac-reference")?.remove();
            delete area._reference;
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
                row.querySelector(".aac-ref-mode").setAttribute("aria-label", key+tr(" の参照モード", " reference mode"));
                row.querySelector(".aac-reference").hidden = i >= 4 && !area._reference.enabled;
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

        function updateHint() {
            placementHint.hidden = !boxes().slice(1).some(area =>
                area.value.trim() || (area._reference.enabled && area._reference.strength));
        }

        function publish() {
            updateHint();
            const lines = [];
            const fields = boxes();
            let gap = "", warning = "";
            fields.forEach((area, i) => {
                const text = tags(area.value);
                if (!text && area._reference?.enabled) return;
                if (!text) {
                    if (!gap) gap = letter(i);
                    return;
                }
                if (gap) warning = gap+tr(" が空です。タグを入力するか欄を削除してください。", " is empty. Add tags or remove the field.");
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
            const ref = area._reference;
            ref.busy = null;
            removed = {text: area.value, cards: area._aacCards, at, ref};
            retire(row);
            sendRefs();
            adjust(at);
            refresh();
            publish();
            undo.focus({preventScroll:true});
        }
        undo.onclick = () => {
            if (!removed) return;
            const {text, cards, at} = removed;
            const area = create(text, at, removed.ref);
            sendRefs();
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
            const target = transport();
            const area = field();
            const markerOnly = target?.value === "reset:one";
            if (target && /^(reset(?::one)?$|reselect:)/.test(target.value) && target.value !== target.dataset.handled) {
                target.dataset.handled = target.value;
                previous = undefined;
                if (markerOnly || target.value === "reset") { target.value = ""; updateInput(target); }
            } else if (target && !/^(reset(?::one)?$|reselect:)/.test(target.value)) {
                delete target.dataset.handled;
            }
            if (!area || area.value === previous) return;
            const entries = unpack(area.value);
            if (!entries) {
                delete root.dataset.ready;
                previous = undefined;
                return;
            }
            const restore = /^reselect:(bf16|fp8) ([A-D]{1,4})(?: style=(?<style>[A-D]{1,4}))?(?: cs=(?<cs>[A-D]{1,4}))?(?: strength=(?<strength>[0-9.e+\/-]{1,100}))?$/.exec(target?.value);
            if (target?.value && !target.value.startsWith("reselect:")) {
                target.value = "";
                updateInput(target);
            }
            options.hidden = true;
            previous = area.value;
            fill(entries, entries.size ? Math.max(...entries.keys())+1 : markerOnly ? 1 : 2);
            if (restore) {
                precision.value = restore[1];
                const weights = restore.groups.strength?.split("/").map(Number);
                for (const [i, key] of Array.from(restore[2]).entries()) {
                    const area = boxes()[index(key)];
                    if (!area) continue;
                    if (area.value === ",") area.value = "";
                    const group = area.parentElement.querySelector(".aac-reference");
                    group.open = true;
                    const ref = area._reference;
                    ref.mode = ["style", "cs"].find(mode => restore.groups[mode]?.includes(key)) || "char";
                    group.querySelector(".aac-ref-mode").value = ref.mode;
                    ref.strength = weights?.[i] ?? 1;
                    group.querySelector('input[type="number"]').value = ref.strength;
                    group.querySelector('input[type="checkbox"]').click();
                }
            }
            root.dataset.ready = "1";
        }
        slot.addEventListener("input", event => {
            if (event.target.closest("#aac_region_text")) sync();
        });
        onAfterUiUpdate(sync);
        sync();
    });
})();
