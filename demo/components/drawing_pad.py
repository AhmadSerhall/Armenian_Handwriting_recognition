# Ahmad Serhal and Melissa Karakouzian
"""Responsive drawing canvas shared by recognition and volunteer collection."""

import base64
import io

import streamlit as st


def draw_letter(key: str) -> io.BytesIO | None:
    """Return the drawing when the user clicks Check drawing."""
    if not hasattr(st.components, "v2"):
        st.info("The drawing pad requires Streamlit components v2. You can upload an image instead.")
        return None

    practice = key.startswith("Practice_")
    pad = st.components.v2.component(
        "aybloom_practice_full_width" if practice else "armenian_handwriting_tricolor",
        html=f"""
        <div class="pad{' practice' if practice else ''}">
          <div class="tools">
            <button id="ink" type="button" aria-pressed="true">Pen</button>
            <button id="eraser" type="button" aria-pressed="false">Eraser</button>
            <button id="undo" type="button" disabled>Undo</button>
            <label for="brush">Brush <output id="brush-value">20</output> px</label>
            <input id="brush" type="range" min="6" max="48" value="20" aria-label="Brush size">
          </div>
          <div class="canvas-wrap">
            <canvas width="{704 if practice else 512}" height="512" aria-label="Draw an Armenian letter"></canvas>
            <div id="rubber" hidden aria-hidden="true"></div>
          </div>
          <div class="actions">
            <button id="read" type="button">Check drawing <span aria-hidden="true">↗</span></button>
            <button id="clear" type="button">Clear canvas</button>
          </div>
          <p class="hint">Use your mouse, trackpad, or touch screen.</p>
        </div>
        """,
        css="""
        .pad {--action: #bb1733; font-family: inherit; color: #152b50; width: 100%;}
        .canvas-wrap {position: relative; width: 100%; max-width: 520px; margin: 0 auto;
                      border: 1px solid #dbcfc0; border-radius: 16px; background: #fff;
                      overflow: hidden; box-shadow: inset 0 0 0 5px #faf7f1;}
        canvas {display: block; width: 100%; height: auto; aspect-ratio: 1;
                touch-action: none; cursor: crosshair; background: white;}
        #rubber {position:absolute; pointer-events:none; transform:translate(-50%,-50%);
                 border:2px solid black; border-radius:3px; box-sizing:border-box;
                 background:#ffffff99; box-shadow:0 0 0 1px white;}
        .practice .canvas-wrap {max-width: none; margin: 0; box-sizing: border-box;}
        .practice canvas {aspect-ratio: 11 / 8;}
        .actions {display: flex; gap: 10px; margin-top: 16px; flex-wrap: wrap;}
        .tools {display:flex; gap:8px; align-items:center; flex-wrap:wrap; margin:0 0 14px;}
        .tools button {padding:7px 12px; min-height:36px; background:#faf6ef;
                       border-color:#dfd4c5; color:#152b50;}
        .tools button[aria-pressed="true"] {background:var(--action); color:white; border-color:var(--action);}
        .tools button:disabled {opacity:.45; cursor:default;}
        .tools label {font-size:12px; color:#53647a; white-space:nowrap;}
        .tools input {width:100px; flex:1; min-width:70px; accent-color:var(--action);}
        button {padding: 13px 20px; border: 1px solid transparent; border-radius: 9px;
                cursor: pointer; font: inherit; font-size: 14px; font-weight: 650;
                min-height: 44px; transition: background .18s ease;}
        button:focus-visible {outline: 3px solid #ea9930; outline-offset: 2px;}
        #read {flex: 1; background: var(--action); color: white;}
        #read:hover {background: #94122a;}
        #read span {margin-left: 8px;}
        #clear {background: #faf6ef; color: #152b50; border-color: #dfd4c5;}
        #clear:hover {background: #f0e5d6;}
        .hint {margin: 11px 0 0; color: #766a60; text-align: center; font-size: 12px;}
        @media (max-width: 420px) {.actions button {width: 100%;} #read {flex-basis: 100%;}}
        """,
        js="""
        export default function({parentElement, setStateValue, setTriggerValue, data}) {
          const canvas = parentElement.querySelector('canvas');
          const ctx = canvas.getContext('2d');
          const clear = () => {
            ctx.fillStyle = 'white';
            ctx.fillRect(0, 0, canvas.width, canvas.height);
          };
          if (!canvas.dataset.ready) {
            clear();
            canvas.dataset.ready = 'yes';
            if (data.image) {
              const saved = new Image();
              saved.onload = () => {
                if (!canvas.edited) ctx.drawImage(saved, (canvas.width - saved.width) / 2, 0);
              };
              saved.src = data.image;
            }
          }
          // Preserve drawing tool state across Streamlit rerenders.
          const drawing = canvas.drawingTools ??= { history: [], mode: 'ink', size: 20 };
          const undo = parentElement.querySelector('#undo');
          const ink = parentElement.querySelector('#ink');
          const eraser = parentElement.querySelector('#eraser');
          const brush = parentElement.querySelector('#brush');
          const brushValue = parentElement.querySelector('#brush-value');
          const rubber = parentElement.querySelector('#rubber');
          function erase(event, start) {
            const box = canvas.getBoundingClientRect();
            const x = event.clientX - box.left, y = event.clientY - box.top;
            Object.assign(rubber.style, {left:x+'px', top:y+'px', width:'36px', height:'24px'});
            rubber.hidden = false;
            if (!canvas.hasPointerCapture(event.pointerId)) return;
            const scale = canvas.width / box.width;
            const [a,b] = start ? [x,y] : drawing.last;
            const steps = Math.max(1, Math.ceil(Math.hypot(x-a,y-b)/3));
            for (let i=1; i<=steps; i++) {
              ctx.fillRect((a+(x-a)*i/steps-18)*scale, (b+(y-b)*i/steps-12)*scale,
                           36*scale, 24*scale);
            }
            drawing.last = [x,y];
          }
          canvas.onpointerleave = canvas.onpointercancel = () => rubber.hidden = true;
          function updateTools() {
            brush.disabled = drawing.mode === 'eraser';
            canvas.style.cursor = brush.disabled ? 'none' : 'crosshair';
            rubber.hidden = true;
            undo.disabled = drawing.history.length === 0;
            ink.setAttribute('aria-pressed', String(drawing.mode === 'ink'));
            eraser.setAttribute('aria-pressed', String(drawing.mode === 'eraser'));
            brush.value = drawing.size;
            brushValue.textContent = drawing.size;
            ctx.strokeStyle = drawing.mode === 'eraser' ? '#ffffff' : '#171717';
            ctx.fillStyle = ctx.strokeStyle;
            ctx.lineWidth = drawing.size;
          }
          function remember() {
            canvas.edited = true;
            drawing.history.push(ctx.getImageData(0, 0, canvas.width, canvas.height));
            if (drawing.history.length > 20) drawing.history.shift();
            updateTools();
          }
          ink.onclick = () => { drawing.mode = 'ink'; updateTools(); };
          eraser.onclick = () => { drawing.mode = 'eraser'; updateTools(); };
          brush.oninput = () => { drawing.size = Number(brush.value); updateTools(); };
          undo.onclick = () => {
            if (!drawing.history.length) return;
            ctx.putImageData(drawing.history.pop(), 0, 0);
            updateTools();
            setStateValue('drawing', '');
          };
          updateTools();
          ctx.lineCap = 'round';
          ctx.lineJoin = 'round';
          function point(event) {
            const box = canvas.getBoundingClientRect();
            return [(event.clientX - box.left) * canvas.width / box.width,
                    (event.clientY - box.top) * canvas.height / box.height];
          }
          canvas.onpointerdown = event => {
            if (event.button !== 0 && event.pointerType === 'mouse') return;
            remember();
            canvas.setPointerCapture(event.pointerId);
            if (drawing.mode === 'eraser') return erase(event, true);
            const [x, y] = point(event);
            ctx.beginPath();
            ctx.arc(x, y, drawing.size / 2, 0, Math.PI * 2);
            ctx.fill();
            ctx.beginPath();
            ctx.moveTo(x, y);
          };
          canvas.onpointermove = event => {
            if (drawing.mode === 'eraser') return erase(event, false);
            if (!canvas.hasPointerCapture(event.pointerId)) return;
            ctx.lineTo(...point(event));
            ctx.stroke();
          };
          canvas.onpointerup = event => {
            if (canvas.hasPointerCapture(event.pointerId)) canvas.releasePointerCapture(event.pointerId);
          };
          parentElement.querySelector('#read').onclick = () => {
            const image = canvas.toDataURL();
            if (data.practice && image === data.image) setTriggerValue('recheck', true);
            else setStateValue('drawing', image);
          };
          parentElement.querySelector('#clear').onclick = () => {
            remember();
            clear();
            updateTools();
            setStateValue('drawing', '');
          };
        }
        """,
    )
    def submitted():
        if practice:
            st.session_state.check_number = st.session_state.get("check_number", 0) + 1

    state = pad(key=key, data={"image": st.session_state.get("submitted_" + key),
                              "practice": practice},
                on_drawing_change=submitted, on_recheck_change=submitted)
    encoded = getattr(state, "drawing", None)
    if not encoded:
        st.session_state.pop("submitted_" + key, None)
        return None
    if not encoded.startswith("data:image/png;base64,") or len(encoded) > 2_000_000:
        raise ValueError("Invalid drawing data.")
    st.session_state["submitted_" + key] = encoded
    return io.BytesIO(base64.b64decode(encoded.split(",", 1)[1], validate=True))
