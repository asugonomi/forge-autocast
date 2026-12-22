// Old integer positions are still cell centers. A drag can land anywhere between them.
(() => {
    "use strict";
    const fraction = value => (value - .5) / 5;
    const coord = ratio => (100 + Math.max(0, Math.min(1000, Math.round(1000 * ratio)))) / 200;
    const percent = value => Math.round(fraction(value) * 1000) / 10 + "%";
    const display = xy => xy.slice(0, 2).map(percent).join(", ");
    const color = key => ["#f67572", "#56cfe8", "#f4d35e", "#65da94"][key.charCodeAt(0)-65]
        || "hsl(" + ((130+222.5*(key.charCodeAt(0)-68)) % 360) + " 75% 70%)";
    const distance = (a,b) => Math.hypot(a[0]-b[0], a[1]-b[1]);

    function parse(raw) {
        const data = JSON.parse(raw || "{}");
        if (!data || typeof data !== "object" || Array.isArray(data)) return null;
        const used = new Set();
        for (const [key, val] of Object.entries(data)) {
            if (!/^[A-Z]$/.test(key) || !Array.isArray(val)
                || !(val.length === 2 || val.length === 3 && val[2] === "item")
                || !val.slice(0,2).every(v => Number.isFinite(v) && v >= .5 && v <= 5.5)) return null;
            const xy = val.slice(0,2).join(",");
            if (used.has(xy)) return null;
            used.add(xy);
        }
        return data;
    }

    // Unplaced markers are handles, not conditioning. Do not write these to Forge.
    function handles(keys, points) {
        const n = keys.length;
        const cols = n <= 3 ? n : Math.ceil(Math.sqrt(n));
        const rows = Math.ceil(n / cols);
        const result = {...points};
        keys.forEach((key, i) => {
            if (result[key]) return;
            const row = Math.floor(i / cols);
            const width = Math.min(cols, n - row*cols);
            const x = .5 + (i % cols - (width-1)/2) * Math.min(.4, 1/width);
            const y = rows === 1 ? .35 : (row+.5)/rows;
            const start = [coord(x),coord(y)];
            const busy = Object.values(result);
            const room = p => busy.every(other => distance(other,p) >= Math.min(.78,4.4/cols));
            let spot = start;
            if (!room(start)) {
                let best = Infinity;
                for (let j=0; j<36; ++j) {
                    const p = [coord((j%6+.5)/6),coord((Math.floor(j/6)+.5)/6)];
                    const cost = distance(start,p);
                    if (cost < best && room(p)) { best = cost; spot = p; }
                }
            }
            result[key] = spot;
        });
        return result;
    }

    onUiLoaded(() => {
        const slot = gradioApp().querySelector("#aac_slot");
        const q = selector => slot?.querySelector(selector);
        const board = q("#aac_board");
        const input = q("#aac_coords textarea");
        const enabled = () => q("#aac_place input")?.checked;
        if (!board || !input || board.dataset.ready) return;

        const english = slot.querySelector("#aac_fields")?.lang === "en";
        const tr = (ja, en) => english ? en : ja;

        function make(parent, type, cls, text) {
            const el = document.createElement(type);
            el.className = cls;
            if (type === "button") el.type = "button";
            if (text) el.textContent = text;
            parent.appendChild(el);
            return el;
        }
        const hint = make(board, "div", "aac-hint");
        hint.setAttribute("aria-live", "polite");
        const body = make(board, "div", "aac-body");
        const left = make(body, "div", "aac-left");
        const list = make(left, "div", "aac-list");
        const reset = make(left, "button", "aac-reset", tr("すべて自動に戻す", "Reset all positions"));
        const frame = make(body, "div", "aac-frame");
        const grid = make(frame, "div", "aac-grid");
        grid.setAttribute("role", "group");
        grid.setAttribute("aria-label", tr("配置図。ドラッグか矢印キーで移動、Deleteで自動に戻します", "Placement. Drag or use arrow keys to move. Delete restores automatic placement."));
        let selected = "", selectedField, points = {}, visible = {}, signature = "", drag;
        let rows = {}, controls = {};
        const item = k => points[k]?.[2] === "item";
        const marker = event => event.target.closest(".aac-marker");
        function readRows() {
            const entries = {};
            const fields = slot.querySelectorAll("#aac_fields[data-ready] .aac-prompt");
            if (fields.length) {
                fields.forEach((el,i) => { entries[String.fromCharCode(65+i)] = el.value.trim(); });
            } else {
                for (const line of (q("#aac_region_text textarea")?.value || "").split("\n")) {
                    const m = line.match(/^\s*([a-z])\s*[:：]\s*(.*)/i);
                    if (m) entries[m[1].toUpperCase()] = m[2];
                }
            }
            return entries;
        }
        function select(key) {
            selected = key;
            selectedField = key ? q("#aac_prompt_"+key) : null;
            for (const [id, c] of Object.entries(controls)) {
                const active = id === selected;
                c.pick.setAttribute("aria-pressed", String(active));
                c.dot?.classList.toggle("aac-active", active);
            }
        }
        function instruction() {
            const missing = Object.keys(points).filter(k => !rows[k]);
            hint.textContent = missing.length
                ? missing.join(", ")+tr(" にタグを入力するか、×で位置を解除してください。", " needs tags. Add them or clear the position with ×.")
                : tr("印をドラッグして顔や小物の中心に置きます。点線の印は自動配置です。", "Drag markers to faces or objects. Dotted markers use automatic placement.");
        }
        function position(dot, xy) {
            dot.style.left = percent(xy[0]);
            dot.style.top = percent(xy[1]);
        }
        function createControls(key) {
            const row = make(list,"div","aac-line");
            row.style.setProperty("--aac-dot",color(key));
            const pick = make(row,"button","aac-pick");
            pick.dataset.key = key;
            make(pick,"b","aac-dot",key);
            const tags = make(pick,"span","aac-tags");
            const xy = make(pick,"span","aac-xy");
            const role = make(row,"select","aac-kind");
            role.setAttribute("aria-label", key+tr(" の種類", " type"));
            role.add(new Option(tr("人物", "Person"),"person"));
            role.add(new Option(tr("小物など", "Object"),"item"));
            const clear = make(row,"button","aac-clear","×");
            clear.title = key+tr(" を自動に戻す", " · Restore automatic placement");
            clear.setAttribute("aria-label",clear.title);
            pick.onclick = () => select(key);
            role.onchange = () => {
                points[key] = points[key].slice(0,2);
                if (role.value === "item") points[key].push("item");
                save();
            };
            clear.onclick = () => {
                selected = key;
                delete points[key];
                save();
                controls[key]?.pick.focus({preventScroll:true});
            };
            const dot = make(grid,"button","aac-marker",key);
            dot.dataset.key = key;
            // Pointer events handle the full drag. Prevent a fling gesture from
            // swallowing the next tap after a quick drop on touchscreens.
            dot.addEventListener("touchstart", event => {
                if (event.cancelable) event.preventDefault();
            }, {passive:false});
            dot.style.setProperty("--aac-dot",color(key));
            dot.setAttribute("aria-keyshortcuts","ArrowUp ArrowDown ArrowLeft ArrowRight Delete");
            controls[key] = {pick, tags, xy, role, clear, dot};
        }
        function draw() {
            const keys = Object.keys(rows);
            visible = handles(keys, points);
            if (!(selected in rows)) selected = keys.find(k => !points[k]) || keys[0] || "";
            const all = [...new Set([...keys, ...Object.keys(points)])];
            // Keep the captured element alive through touchend, even when
            // dropping a point changes labels, colors or the selected row.
            if (all.join("") !== Object.keys(controls).join("")) {
                list.replaceChildren();
                grid.replaceChildren();
                controls = {};
                all.forEach(createControls);
            }
            instruction();
            body.hidden = !all.length;
            frame.hidden = !keys.length;
            reset.disabled = !Object.keys(points).length;
            for (const key of all) {
                const {pick,tags,xy,role,clear,dot} = controls[key];
                const text = rows[key] || "";
                tags.textContent = text.replace(/<(?:lora|lyco):[^>]+>/gi, "").replace(/^[\s,]+/, "") || text || tr("タグを入力", "Enter tags");
                pick.disabled = !(key in rows);
                pick.title = key+"　"+tags.textContent;
                xy.textContent = points[key] ? display(points[key]) : tr("自動", "Auto");
                role.value = item(key) ? "item" : "person";
                role.disabled = !points[key] || pick.disabled;
                role.title = role.disabled ? tr("先に位置を指定してください", "Set a position first.") : tr("小物などは人数と顔補正の対象から外します", "Objects are excluded from the person count and face correction.");
                clear.disabled = !points[key];
                dot.hidden = pick.disabled;
                if (dot.hidden) continue;
                dot.classList.remove("aac-moving","aac-drop");
                dot.classList.toggle("aac-auto",!points[key]);
                dot.classList.toggle("aac-item",item(key));
                dot.title = pick.title+"　"+xy.textContent;
                dot.setAttribute("aria-label",dot.title);
                position(dot,visible[key]);
            }
            select(selected);
        }
        function sync() {
            if (!enabled()) return;
            const next = readRows();
            const sig = JSON.stringify([next, input.value]);
            if (sig === signature) return;
            signature = sig;
            drag = null;
            const prev = Object.keys(rows);
            rows = next;
            let parsed;
            try { parsed = parse(input.value); } catch { parsed = null; }
            if (!parsed) {
                points = {};
                controls = {};
                hint.textContent = tr("配置を読み込めません。すべて自動に戻してください。", "Invalid positions. Reset all positions.");
                body.hidden = reset.disabled = false;
                frame.hidden = true;
                list.replaceChildren();
                grid.replaceChildren();
                return;
            }
            points = parsed;
            if (selectedField?.isConnected && prev.join("") !== Object.keys(rows).join("")) {
                const key = selectedField.id.slice(-1);
                if (key !== selected && key in rows) selected = key;
                else if (prev.every(k => k in rows && points[k])) {
                    selected = Object.keys(rows).find(k => !points[k]) || selected;
                }
            }
            draw();
        }
        function save() {
            const keys = Object.keys(points).sort();
            const text = keys.length ? JSON.stringify(Object.fromEntries(keys.map(k => [k,points[k]]))) : "";
            if (input.value !== text) {
                input.value = text;
                updateInput(input);
            }
            sync();
        }
        function setPoint(key,xy) {
            points[key] = [...xy.slice(0,2), ...(item(key) ? ["item"] : [])];
        }
        function neighbor(key, xy, tolerance) {
            return Object.keys(points).find(k => k !== key && distance(points[k],xy) <= tolerance);
        }
        function move(key, xy, other) {
            if (!(key in rows)) return;
            const old = points[key];
            if (other) {
                if (!old) {
                    draw();
                    hint.textContent = other+tr(" が使用中です。少し離して置いてください。", " is in use. Move the marker farther away.");
                    return;
                }
                const dest = points[other];
                setPoint(other,old);
                setPoint(key,dest);
            } else {
                setPoint(key,xy);
            }
            selected = old ? key : Object.keys(rows).find(k => !points[k]) || key;
            save();
        }
        reset.onclick = () => { points = {}; selected = ""; save(); };

        // During a drag only move the handle and its readout. One release sends
        // a single update to Gradio. An interruption leaves the saved point intact.
        function locate(ev,d) {
            return [coord((ev.clientX - d.rect.left - d.dx)/d.rect.width),
                    coord((ev.clientY - d.rect.top - d.dy)/d.rect.height)];
        }
        function cancel() {
            if (!drag) return;
            const d = drag;
            drag = null;
            if (d.dot?.hasPointerCapture(d.id)) d.dot.releasePointerCapture(d.id);
            if (d.dot) draw();
        }
        grid.onpointerdown = ev => {
            if (ev.button !== 0 || !ev.isPrimary || drag) return;
            const dot = marker(ev);
            const key = dot?.dataset.key || selected;
            if (!controls[key]) return;
            const rect = grid.getBoundingClientRect();
            const center = visible[key];
            drag = {key,dot,rect,id:ev.pointerId,x:ev.clientX,y:ev.clientY,
                dx:dot ? ev.clientX-rect.left-fraction(center[0])*rect.width : 0,
                dy:dot ? ev.clientY-rect.top-fraction(center[1])*rect.height : 0};
            if (dot) {
                if (ev.pointerType === "mouse") ev.preventDefault();
                dot.setPointerCapture(ev.pointerId);
                dot.focus({preventScroll:true});
                select(key);
                dot.classList.add("aac-moving");
            }
        };
        grid.onpointermove = ev => {
            const d = drag;
            if (ev.pointerId !== d?.id || !d.dot) return;
            if (!d.moved && Math.hypot(ev.clientX-d.x,ev.clientY-d.y)<3) return;
            d.moved = true;
            const xy = locate(ev,d);
            position(d.dot,xy);
            controls[d.key].xy.textContent = display(xy);
            const other = neighbor(d.key,xy,45/d.rect.width);
            if (d.over !== other) {
                controls[d.over]?.dot?.classList.remove("aac-drop");
                controls[other]?.dot?.classList.add("aac-drop");
                d.over = other;
                if (other) hint.textContent = points[d.key] ? other+tr(" と位置を交換します。", " · Swap positions") : other+tr(" が使用中です。", " is in use.");
                else instruction();
            }
        };
        grid.onpointerup = ev => {
            const d = drag;
            if (ev.pointerId !== d?.id) return;
            drag = null;
            if (!enabled()) { draw(); return; }
            const moved = d.moved || Math.hypot(ev.clientX-d.x,ev.clientY-d.y)>=3;
            if (!d.dot && moved) return;
            if (d.dot && !moved) {
                d.dot.classList.remove("aac-moving");
                return;
            }
            const xy = locate(ev,d);
            move(d.key,xy,neighbor(d.key,xy,d.dot ? 45/d.rect.width : 0));
            if (d.dot?.classList.contains("aac-moving")) draw();
        };
        grid.onpointercancel = grid.onlostpointercapture = ev => {
            if (ev.pointerId === drag?.id) cancel();
        };
        grid.onpointerleave = ev => {
            if (ev.pointerId === drag?.id && !drag.dot) cancel();
        };
        grid.onkeydown = ev => {
            const key = marker(ev)?.dataset.key;
            if (!key) return;
            if (ev.key === "Escape" && drag) {
                ev.preventDefault();
                ev.stopPropagation();
                cancel();
                return;
            }
            if (drag) return;
            const delta = {ArrowLeft:[-1,0],ArrowRight:[1,0],ArrowUp:[0,-1],ArrowDown:[0,1]}[ev.key];
            if (!delta && !["Enter"," ","Delete","Backspace"].includes(ev.key)) return;
            ev.preventDefault();
            select(key);
            if (ev.key === "Delete" || ev.key === "Backspace") {
                delete points[key];
                save();
                return;
            }
            const step = ev.shiftKey ? .10 : .01;
            const xy = visible[key].slice(0,2).map((v,i)=>coord(fraction(v)+(delta?.[i] || 0)*step));
            move(key,xy,neighbor(key,xy,0));
        };
        // Deleting a field updates its position, letter and text in one turn.
        slot.addEventListener("input", ev => {
            if (ev.target.closest("#aac_place, #aac_coords, #aac_region_text")) queueMicrotask(sync);
        });
        slot.addEventListener("aac-fields", () => queueMicrotask(sync));
        onAfterUiUpdate(() => { if (enabled() && board.getClientRects().length) sync(); });
        board.dataset.ready = "1";
        sync();
    });
})();
