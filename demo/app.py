"""Local single-letter recognition demo."""
import base64
import io
import json
from pathlib import Path
import sys

import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from demo.collection import new_writer, save_sample, progress
from secrets import choice
from armscribe.inference import CharacterPredictor


@st.cache_resource
def load_model(path, modified):
    audit = ROOT / "data/processed/mashtots_uppercase_38/audit.json"
    mapping = json.loads(audit.read_text(encoding="utf-8"))["class_to_id"]
    return CharacterPredictor.from_checkpoint(path, mapping)


def draw_letter(key):
    if not hasattr(st.components, "v2"):
        st.info("The drawing pad requires Streamlit components v2. You can upload an image instead.")
        return None
    pad = st.components.v2.component(
        "armenian_handwriting",
        html='<canvas width="360" height="360" aria-label="Draw a letter"></canvas>'
             '<div><button id="read">Check drawing</button><button id="clear">Clear</button></div>',
        css="""
        canvas {width:min(100%,360px); aspect-ratio:1; touch-action:none; cursor:crosshair;
                background:white; border:1px solid #8795a2; border-radius:10px;}
        button {margin:12px 8px 0 0; padding:9px 18px; border:0; border-radius:7px;
                background:#164e48; color:white; cursor:pointer; font:inherit;}
        #clear {background:#e2e8f0; color:#182438;}
        """,
        js="""
        export default function({parentElement, setStateValue}) {
          const canvas = parentElement.querySelector('canvas');
          const ctx = canvas.getContext('2d');
          const clear = () => {
            ctx.fillStyle = 'white';
            ctx.fillRect(0, 0, 360, 360);
          };
          if (!canvas.dataset.ready) {
            clear();
            canvas.dataset.ready = 'yes';
          }
          ctx.lineWidth = 14;
          ctx.lineCap = 'round';
          ctx.lineJoin = 'round';
          function point(event) {
            const box = canvas.getBoundingClientRect();
            return [(event.clientX-box.left)*360/box.width, (event.clientY-box.top)*360/box.height];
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
          parentElement.querySelector('#read').onclick = () => setStateValue('drawing', canvas.toDataURL());
          parentElement.querySelector('#clear').onclick = () => {
            clear();
            setStateValue('drawing', '');
          };
        }
        """,
    )
    state = pad(key=key, on_drawing_change=lambda: None)
    encoded = getattr(state, 'drawing', None)
    if not encoded:
        return None
    if not encoded.startswith("data:image/png;base64,") or len(encoded) > 2_000_000:
        raise ValueError("Invalid drawing data.")
    return io.BytesIO(base64.b64decode(encoded.split(",", 1)[1], validate=True))



def next_letter(letters):
    state = st.session_state
    state.target = choice([letter for letter in letters if letter != state.target])
    state.round_id += 1
    state.answered = False


def main():
    st.set_page_config(page_title="ArmScribe", page_icon="✍️")
    st.title("ArmScribe")
    state = st.session_state
    mapping = json.loads((ROOT / "data/processed/mashtots_uppercase_38/audit.json").read_text(encoding="utf-8"))["class_to_id"]
    letters = sorted(mapping, key=mapping.get)
    mode = st.radio("Activity", ["Recognize", "Practice", "Volunteer"], horizontal=True)
    state.setdefault("round_id", 0)
    state.setdefault("target", choice(letters))
    state.setdefault("score", 0)
    state.setdefault("attempts", 0)
    state.setdefault("answered", False)
    state.setdefault("writer", new_writer())
    if state.get("activity") != mode:
        state.activity = mode
        state.round_id += 1
    root = ROOT / "data/volunteers"
    if mode == "Practice":
        st.subheader(f"Write  {state.target}")
        st.caption(f"First attempts correct · {state.score} of {state.attempts}")
        st.button("Next letter", on_click=next_letter, args=(letters,))
    elif mode == "Volunteer":
        st.subheader("Contribute handwriting")
        st.write("Participation is optional. Only the drawing, letter, anonymous code and consent record are saved locally for this project’s evaluation. No names, signatures or photos. Keep your code to request removal from the project team. Samples are for this project only and should be deleted after grading.")
        if st.button("Start another writer"):
            state.writer = new_writer()
            state.round_id += 1
            st.rerun()
        st.caption(f"Your code · {state.writer}")
        consent = st.checkbox("I agree to the collection and use described above.", key="agree_"+state.writer)
        if not consent:
            return
        counts = progress(root, state.writer)
        st.progress(sum(counts)/114, text=f"{sum(counts)} of 114 drawings saved")
        if min(counts) >= 3:
            st.success("Your set is complete. Thank you!")
            return
        available = [c for c in letters if counts[mapping[c]] < 3]
        target = st.selectbox("Letter to write", available, key="target_"+state.writer)
        st.subheader(f"Write  {target}  ·  {counts[mapping[target]] + 1} of 3")
        if state.pop("saved", False):
            st.success("Drawing saved.")
    else:
        st.write("Draw or upload one Armenian capital on a plain background.")
    key = f"{mode}_{state.round_id}_" + (target if mode == "Volunteer" else "")
    try:
        if mode == "Volunteer":
            source = draw_letter(key)
        else:
            method = st.radio("Input", ["Draw", "Upload"], horizontal=True)
            source = draw_letter(key) if method == "Draw" else st.file_uploader(
                "Choose one letter", type=["png", "jpg", "jpeg", "webp"], key="file_"+key)
        if source is None:
            return
        with Image.open(source) as image:
            if mode == "Volunteer":
                st.image(image, width=150)
                confirmed = st.checkbox(f"I confirm this drawing is {target}", key=key+str(hash(source.getvalue())))
                if st.button("Save drawing", disabled=not confirmed):
                    save_sample(root, state.writer, mapping[target], image, consent, confirmed)
                    state.round_id += 1
                    state.saved = True
                    st.rerun()
                return
            path = ROOT / "results/cnn_no_augmentation/best_model.pt"
            result = load_model(path, path.stat().st_mtime_ns).predict(image)
    except (OSError, ValueError, RuntimeError, Image.DecompressionBombError, KeyError) as exc:
        st.error(f"Could not process the image. {exc}")
        return
    if mode == "Practice":
        correct = result["letter"] == state.target
        if not state.answered:
            state.attempts += 1
            state.score += int(correct)
            state.answered = True
            st.rerun()
        if correct:
            st.success("Correct! Try the next letter.")
        else:
            st.info(f"The model read {result['letter']}. Try writing {state.target} again.")
    left, right = st.columns([2, 1])
    with left:
        st.metric("Prediction", result["letter"])
        st.caption("Model confidence")
        for letter, score in result["top_three"]:
            st.progress(score, text=f"{letter}   {score:.1%}")
    right.image(result["preview"], width=128, caption="CNN input")


if __name__ == "__main__":
    main()
