"""Responsive drawing canvas shared by recognition and volunteer collection."""

import base64
import io

import streamlit as st


def draw_letter(key: str) -> io.BytesIO | None:
    """Return the drawing when the user clicks Check drawing."""
    if not hasattr(st.components, "v2"):
        st.info("The drawing pad requires Streamlit components v2. You can upload an image instead.")
        return None

    pad = st.components.v2.component(
        "armenian_handwriting",
        html="""
        <div class="pad">
          <div class="canvas-wrap">
            <canvas width="512" height="512" aria-label="Draw an Armenian letter"></canvas>
          </div>
          <div class="actions">
            <button id="read" type="button">Check drawing <span aria-hidden="true">↗</span></button>
            <button id="clear" type="button">Clear canvas</button>
          </div>
          <p class="hint">Use your mouse, trackpad, or touch screen.</p>
        </div>
        """,
        css="""
        .pad {font-family: inherit; color: #302621; width: 100%;}
        .canvas-wrap {position: relative; width: 100%; max-width: 520px; margin: 0 auto;
                      border: 1px solid #dbcfc0; border-radius: 16px; background: #fff;
                      overflow: hidden; box-shadow: inset 0 0 0 5px #faf7f1;}
        canvas {display: block; width: 100%; height: auto; aspect-ratio: 1;
                touch-action: none; cursor: crosshair; background: white;}
        .actions {display: flex; gap: 10px; margin-top: 16px; flex-wrap: wrap;}
        button {padding: 13px 20px; border: 1px solid transparent; border-radius: 9px;
                cursor: pointer; font: inherit; font-size: 14px; font-weight: 650;
                min-height: 44px; transition: background .18s ease;}
        button:focus-visible {outline: 3px solid #b99872; outline-offset: 2px;}
        #read {flex: 1; background: #772f3a; color: white;}
        #read:hover {background: #602430;}
        #read span {margin-left: 8px;}
        #clear {background: #faf6ef; color: #59473b; border-color: #dfd4c5;}
        #clear:hover {background: #f0e5d6;}
        .hint {margin: 11px 0 0; color: #766a60; text-align: center; font-size: 12px;}
        @media (max-width: 420px) {button {width: 100%;} #read {flex-basis: 100%;}}
        """,
        js="""
        export default function({parentElement, setStateValue}) {
          const canvas = parentElement.querySelector('canvas');
          const ctx = canvas.getContext('2d');
          const clear = () => {
            ctx.fillStyle = 'white';
            ctx.fillRect(0, 0, canvas.width, canvas.height);
          };
          if (!canvas.dataset.ready) {
            clear();
            canvas.dataset.ready = 'yes';
          }
          ctx.strokeStyle = '#171717';
          ctx.lineWidth = 20;
          ctx.lineCap = 'round';
          ctx.lineJoin = 'round';
          function point(event) {
            const box = canvas.getBoundingClientRect();
            return [(event.clientX - box.left) * canvas.width / box.width,
                    (event.clientY - box.top) * canvas.height / box.height];
          }
          canvas.onpointerdown = event => {
            canvas.setPointerCapture(event.pointerId);
            ctx.beginPath();
            ctx.moveTo(...point(event));
          };
          canvas.onpointermove = event => {
            if (!canvas.hasPointerCapture(event.pointerId)) return;
            ctx.lineTo(...point(event));
            ctx.stroke();
          };
          canvas.onpointerup = event => {
            if (canvas.hasPointerCapture(event.pointerId)) canvas.releasePointerCapture(event.pointerId);
          };
          parentElement.querySelector('#read').onclick = () => setStateValue('drawing', canvas.toDataURL());
          parentElement.querySelector('#clear').onclick = () => {
            clear();
            setStateValue('drawing', '');
          };
        }
        """,
    )
    state = pad(key=key, on_drawing_change=lambda: None)
    encoded = getattr(state, "drawing", None)
    if not encoded:
        return None
    if not encoded.startswith("data:image/png;base64,") or len(encoded) > 2_000_000:
        raise ValueError("Invalid drawing data.")
    return io.BytesIO(base64.b64decode(encoded.split(",", 1)[1], validate=True))
