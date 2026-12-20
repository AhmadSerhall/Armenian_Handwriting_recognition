"""Aybloom's interactive Armenian handwriting recognition application."""

from base64 import b64encode
import json
from hashlib import sha256
from datetime import datetime
from html import escape
from pathlib import Path
from unicodedata import name as unicode_name
import sys

import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from demo.collection import new_writer, progress, save_sample
from demo.components.drawing_pad import draw_letter
from demo.components.model_predictions import (
    COMPARE_ALL, FULL, LOCAL, MODEL_NAMES, MODEL_PATHS, augmented_path,
    load_predictor, predict_prepared, prepare_input,
)

LOGO = ROOT / "src/assets/aybloom logo.png"
AUDIT_PATH = ROOT / "data/processed/mashtots_uppercase_38/audit.json"
VOLUNTEER_ROOT = ROOT / "data/volunteers"
PAGES = ("Home", "Recognize", "Practice", "Contribute")


@st.cache_resource
def load_model(name, modified):
    mapping = json.loads(AUDIT_PATH.read_text(encoding="utf-8"))["class_to_id"]
    return load_predictor(name, mapping)


def load_theme():
    css = (ROOT / "demo/components/theme.css").read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def navigate(page):
    st.session_state.navigation = page


def initialize_session(letters):
    state = st.session_state
    state.setdefault("navigation", "Home")
    state.setdefault("round_id", 0)
    state.setdefault("target", letters[0])
    state.setdefault("score", 0)
    state.setdefault("attempts", 0)
    state.setdefault("answered", False)
    state.setdefault("writer", new_writer())
    state.setdefault("prediction_history", [])


def navigation():
    with st.sidebar:
        st.markdown(
            f"""
            <div class="brand">
                <img class="brand-mark" alt="Aybloom" src="data:image/png;base64,{b64encode(LOGO.read_bytes()).decode('ascii')}">
                <div class="brand-name">Aybloom</div>
                <div class="brand-detail">Armenian handwriting recognition</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        page = st.radio("Navigate", PAGES, key="navigation",
                        label_visibility="collapsed", width="stretch")
        st.markdown(
            '<div class="sidebar-note">A university project by<br>'
            '<strong>Ahmad Serhal &amp; Melissa Karakouzian</strong><br><br>'
            'Programming for AI &amp; Machine Learning</div>',
            unsafe_allow_html=True,
        )
    if st.session_state.get("activity") != page:
        st.session_state.activity = page
        st.session_state.round_id += 1
    return page


def page_heading(section, title, description):
    st.markdown(
        f'<div class="eyebrow">{escape(section)}</div>'
        f'<h1 class="page-title">{escape(title)}</h1>'
        f'<div class="page-description">{escape(description)}</div>',
        unsafe_allow_html=True,
    )


def panel_heading(title, description):
    st.markdown(
        f'<div class="panel-heading">{escape(title)}</div>'
        f'<div class="panel-description">{escape(description)}</div>',
        unsafe_allow_html=True,
    )


def metric_card(value, label):
    st.markdown(
        f'<div class="metric-card"><div class="metric-value">{escape(str(value))}</div>'
        f'<div class="metric-caption">{escape(label)}</div></div>',
        unsafe_allow_html=True,
    )


def feature_card(symbol, title, description):
    st.markdown(
        f'<div class="feature-card"><div class="feature-icon">{escape(symbol)}</div>'
        f'<div class="feature-title">{escape(title)}</div>'
        f'<div class="feature-copy">{escape(description)}</div></div>',
        unsafe_allow_html=True,
    )


def home_page(audit):
    st.markdown(
        """
        <div class="hero">
            <div>
                <div class="eyebrow">An Armenian handwriting project</div>
                <h1 class="page-title">Every letter tells a story.</h1>
                <div class="page-description">
                    Draw, recognize, and practice Armenian uppercase letters with
                    a machine learning model trained on real handwriting.
                </div>
            </div>
            <div class="hero-art" aria-hidden="true">
                <div class="hero-emblem"><div class="hero-letter">Ա</div></div>
                <div class="hero-art-caption" lang="hy">Հայերեն</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    first, second, _ = st.columns([1.1, 1, 1.6])
    first.button("Start recognizing →", type="primary", width="stretch",
                 on_click=navigate, args=("Recognize",))
    second.button("Practice a letter", width="stretch",
                  on_click=navigate, args=("Practice",))

    st.markdown("#### Inside the project")
    totals = audit.get("totals", {})
    cards = st.columns(3)
    for column, value, label in (
        (cards[0], len(audit["class_to_id"]), "Armenian character classes"),
        (cards[1], f"{totals.get('retained', 0):,}", "Cleaned handwriting images"),
        (cards[2], "3", "Model variants studied"),
    ):
        with column:
            metric_card(value, label)

    st.markdown("#### Explore Aybloom")
    recognize, practice, contribute = st.columns(3)
    with recognize:
        feature_card("Ա", "Recognize letters", "Draw on the canvas or upload an image to see the model's three best predictions.")
        st.button("Open recognition", width="stretch", on_click=navigate, args=("Recognize",))
    with practice:
        feature_card("Բ", "Learn by writing", "Try a target letter, get instant feedback, and track your correct first attempts.")
        st.button("Open practice", width="stretch", on_click=navigate, args=("Practice",))
    with contribute:
        feature_card("Գ", "Help the research", "Contribute anonymous drawings to help evaluate the model on new handwriting.")
        st.button("Open contribution", width="stretch", on_click=navigate, args=("Contribute",))


def empty_prediction():
    st.markdown(
        """
        <div class="empty-result">
            <div class="empty-result-symbol">Ա</div>
            <div class="empty-result-title">Your prediction will appear here</div>
            <div class="empty-result-copy">Draw a single letter and check it, or upload an image to begin.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def letter_name(letter):
    """Distinguish similar glyphs using the Unicode Armenian letter names."""
    return "Ou" if letter == "ՈՒ" else unicode_name(letter).split()[-1].title()


def render_prediction(result, compact=False):
    st.markdown(
        f'<div class="prediction-box"><div class="prediction-letter">{escape(result["letter"])}</div>'
        f'<div class="confidence-value">{result["confidence"]:.1%}</div>'
        '<div class="confidence-label">Model confidence</div></div>',
        unsafe_allow_html=True,
    )
    st.markdown("##### Top three predictions")
    for rank, (letter, score) in enumerate(result["top_three"]):
        track = "rank-track" if rank == 0 else "rank-track secondary"
        st.markdown(
            f'<div class="rank-row"><span><span class="rank-letter">{escape(letter)}</span>'
            f' · {letter_name(letter)}</span>'
            f'<span>{score:.1%}</span></div><div class="{track}">'
            f'<div class="rank-fill" style="width:{score * 100:.5f}%"></div></div>',
            unsafe_allow_html=True,
        )
    if not compact:
        st.divider()
        preview, description = st.columns([1, 2])
        preview.image(result["preview"], width="stretch")
        description.markdown("**Model input**")
        description.caption("64 × 64 grayscale image after preprocessing.")
    if "grad_cam" in result:
        with st.expander("Grad-CAM · model attention"):
            st.image(result["grad_cam"], width="stretch")
            st.caption("Highlighted regions contributed positively to this predicted class.")
    elif "grad_cam_error" in result:
        st.caption(f"Grad-CAM unavailable: {result['grad_cam_error']}")
    st.caption("Confidence estimates which class the model favors. It can be high even for a wrong guess.")


def image_input(key):
    method = st.radio("Input method", ["Draw", "Upload"], horizontal=True, key=f"method_{key}")
    if method == "Draw":
        return draw_letter(key)
    uploaded = st.file_uploader(
        "Upload a clear image of one Armenian capital",
        type=["png", "jpg", "jpeg", "webp"],
        key=f"file_{key}",
    )
    if uploaded is not None:
        st.image(uploaded, caption="Uploaded image", width=300)
    return uploaded


def run_predictions(source, key, names, mapping):
    """Reuse one prepared input and one result per model during widget reruns."""
    state = st.session_state
    token = (key, sha256(source.getvalue()).hexdigest())
    if state.get("prediction_token") != token:
        state.prediction_token = token
        state.prepared_input = None
        state.current_predictions = {}
        state.current_signatures = {}
        state.history_models = set()
    if state.prepared_input is None:
        state.prepared_input = prepare_input(source)
    for name in names:
        path = MODEL_PATHS[name]
        try:
            if not path.is_file():
                raise FileNotFoundError(f"Missing model: {path.relative_to(ROOT)}")
            signature = path.stat().st_mtime_ns
            if state.current_signatures.get(name) != signature:
                predictor = load_model(name, signature)
                state.current_predictions[name] = predict_prepared(
                    name, predictor, state.prepared_input, mapping
                )
                state.current_signatures[name] = signature
        except (OSError, ValueError, RuntimeError, ImportError, AttributeError, KeyError) as error:
            state.current_predictions[name] = {"error": str(error)}
            state.current_signatures.pop(name, None)
        result = state.current_predictions[name]
        if "error" not in result and name not in state.history_models:
            state.prediction_history.append({
                "Time": datetime.now().strftime("%H:%M:%S"),
                "Model": name, "Letter": result["letter"],
                "Confidence": f"{result['confidence']:.1%}",
                "Top 3": " · ".join(letter for letter, _ in result["top_three"]),
            })
            state.history_models.add(name)
    return {name: state.current_predictions[name] for name in names}


def prediction_history():
    history = st.session_state.prediction_history
    with st.expander(f"Prediction history · {len(history)} results"):
        if not history:
            st.caption("Your predictions will appear here during this session.")
            return
        st.dataframe(list(reversed(history)), hide_index=True, width="stretch")
        if st.button("Clear history", key="clear_prediction_history"):
            history.clear()
            st.rerun()


def select_target(letter):
    state = st.session_state
    state.target = letter
    state.round_id += 1
    state.answered = False


def close_picker():
    st.session_state.picking_letter = False


@st.dialog("Select letter", on_dismiss=close_picker)
def letter_picker(letters):
    with st.container(horizontal=True, gap="small", key="alphabet_grid"):
        for letter in letters:
            active = letter == st.session_state.target
            if st.button(letter, key=f"pick_{letter}", help=letter_name(letter),
                         type="primary" if active else "secondary", width=52):
                if not active:
                    select_target(letter)
                close_picker()
                st.rerun()


def practice_header(letters):
    index = letters.index(st.session_state.target)
    with st.container(key="practice_header", horizontal=True, vertical_alignment="center",
                      horizontal_alignment="distribute"):
        st.markdown('<div class="panel-heading">Your handwriting</div>',
                    unsafe_allow_html=True, width="content")
        with st.container(horizontal=True, wrap=False, width="content", gap="xxsmall",
                          key="letter_controls", vertical_alignment="center"):
            st.button("←", key="previous_practice_letter", help="Previous letter",
                      type="primary", on_click=select_target, args=(letters[index - 1],))
            if st.button("Select letter", key="choose_letter"):
                st.session_state.picking_letter = True
            if st.session_state.get("picking_letter"):
                letter_picker(letters)
            st.button("→", key="next_practice_letter", help="Next letter",
                      type="primary", on_click=select_target,
                      args=(letters[(index + 1) % len(letters)],))


def compare_predictions(results):
    """Keep all three rankings visible directly beside the drawing."""
    cards = []
    for name in MODEL_NAMES:
        result = results[name]
        if "error" in result:
            body = escape(result["error"])
        else:
            body = "".join(
                f'<div class="compare-rank"><b>{escape(letter)}</b>{score:.1%}</div>'
                f'<div class="rank-track"><div class="rank-fill" style="width:{score:.5%}"></div></div>'
                for letter, score in result["top_three"]
            )
        cards.append(f'<section><strong>{name}</strong>{body}</section>')
    st.markdown('<div class="model-grid">' + "".join(cards) + '</div>', unsafe_allow_html=True)
    st.caption("Top three per model. CNN scores and k-NN neighbor votes use different scales.")
    with st.expander("Shared input and Grad-CAM"):
        st.image(st.session_state.prepared_input, caption="Shared input", width=100)
        for name, result in results.items():
            if "grad_cam" in result:
                st.image(result["grad_cam"], caption=name, width=180)
            elif "grad_cam_error" in result:
                st.warning(f"{name}: {result['grad_cam_error']}")


def target_card(letter, title):
    st.markdown(
        f'<div class="target-card"><div class="target-label">{escape(title)}</div>'
        f'<div class="target-letter">{escape(letter)}</div></div>',
        unsafe_allow_html=True,
    )


def recognition_page(letters, mapping, practice=False):
    state = st.session_state
    MODEL_PATHS["Augmented CNN"] = augmented_path()
    if practice:
        page_heading("Learn & practice", "Practice your handwriting",
                     "Write the target letter and see how the model reads your attempt.")
        with st.container(key="practice_controls"):
            score_col, attempt_col = st.columns(2, gap="medium")
            with score_col:
                metric_card(state.score, "Correct first attempts")
            with attempt_col:
                metric_card(state.attempts, "Rounds attempted")
    else:
        page_heading("Recognition studio", "What letter did you write?",
                     "Draw or upload one Armenian capital on a plain background.")

    selection = st.radio(
        "Recognition model", MODEL_NAMES if practice else (*MODEL_NAMES, COMPARE_ALL),
        horizontal=True, key="practice_model" if practice else "recognition_model",
        index=1 if practice and MODEL_PATHS["Augmented CNN"] == LOCAL else 0,
    )
    names = MODEL_NAMES if selection == COMPARE_ALL else (selection,)
    if "Augmented CNN" in names and MODEL_PATHS["Augmented CNN"] in (LOCAL, FULL):
        st.caption("Augmented CNN uses locally trained demo weights.")
    comparing = selection == COMPARE_ALL
    input_col, result_col = st.columns([1.2, 1], gap="large")
    result = None
    results = {}
    problem = None
    with input_col:
        with st.container(border=True, key="handwriting_panel"):
            if practice:
                practice_header(letters)
                st.markdown(
                    '<div class="panel-description">Use the canvas or upload a tightly framed image.</div>',
                    unsafe_allow_html=True,
                )
                target_card(state.target, f"Target letter · {letter_name(state.target)}")
            else:
                panel_heading("Your handwriting", "Use the canvas or upload a tightly framed image.")
            key = f"{'Practice' if practice else 'Recognize'}_{state.round_id}"
            try:
                source = image_input(key)
                if source is not None:
                    with st.spinner("Reading your handwriting…"):
                        results = run_predictions(source, key, names, mapping)
                        result = results.get(selection)
                else:
                    state.prediction_token = None
            except (OSError, ValueError, RuntimeError, Image.DecompressionBombError, KeyError) as error:
                problem = str(error)
            if problem:
                st.error(f"Could not process the image. {problem}")
    with result_col:
        with st.container(border=True, key="prediction_panel"):
            panel_heading("Model comparison" if comparing else "Prediction",
                          "Same preprocessed image for all three models" if comparing
                          else f"{selection} · single-character recognition")
            if comparing and results:
                compare_predictions(results)
            elif result is None:
                empty_prediction()
                missing = [name for name in names if not MODEL_PATHS[name].is_file()]
                for name in missing:
                    st.warning(f"{name} unavailable: missing {MODEL_PATHS[name].relative_to(ROOT)}")
            elif "error" in result:
                st.warning(result["error"])
            else:
                if practice:
                    correct = result["letter"] == state.target
                    if not state.answered:
                        state.attempts += 1
                        state.score += int(correct)
                        state.answered = True
                        st.rerun()
                    if correct:
                        st.success("Correct! Try the next letter.")
                    else:
                        st.info(f"The model read {result['letter']} ({letter_name(result['letter'])}). "
                                f"The target was {state.target} ({letter_name(state.target)}). "
                                "The model can misread handwriting.")
                render_prediction(result)
    if not practice:
        prediction_history()


def contribution_page(mapping, letters):
    state = st.session_state
    page_heading("Independent handwriting study", "Contribute your handwriting",
                 "Help evaluate how well Aybloom recognizes letters written by new people.")
    with st.container(border=True):
        panel_heading("Before you begin", "Participation is optional.")
        st.write(
            "Only the drawing, letter, anonymous code and consent record are saved "
            "locally for this project’s evaluation. No names, signatures or photos. "
            "Keep your code to request removal from the project team. Samples are "
            "for this project only and should be deleted after grading."
        )
        code_col, action_col = st.columns([2, 1])
        code_col.caption(f"Your anonymous code: {state.writer}")
        if action_col.button("Start another writer", width="stretch"):
            state.writer = new_writer()
            state.round_id += 1
            st.rerun()
        consent = st.checkbox("I agree to the collection and use described above.", key="agree_" + state.writer)
    if not consent:
        st.info("Agree to participate when you are ready to begin.")
        return

    counts = progress(VOLUNTEER_ROOT, state.writer)
    st.progress(sum(counts) / 114, text=f"{sum(counts)} of 114 drawings saved")
    if min(counts) >= 3:
        st.success("Your set is complete. Thank you!")
        return

    available = [letter for letter in letters if counts[mapping[letter]] < 3]
    input_col, review_col = st.columns([1.2, 1], gap="large")
    with input_col:
        with st.container(border=True):
            panel_heading("Write a letter", "Provide three drawings of each character.")
            target = st.selectbox("Letter to write", available, key="target_" + state.writer)
            target_card(target, f"Sample {counts[mapping[target]] + 1} of 3")
            if state.pop("saved", False):
                st.success("Drawing saved.")
            key = f"Volunteer_{state.round_id}_{target}"
            try:
                with st.container(key="contribute_tools"):
                    source = draw_letter(key)
            except ValueError as error:
                st.error(str(error))
                source = None

    with review_col:
        with st.container(border=True):
            panel_heading("Review your sample", "Confirm the character before saving.")
            if source is None:
                st.info("Your drawing will appear here after you check it.")
                return
            try:
                with Image.open(source) as image:
                    st.image(image, width=210)
                    confirmed = st.checkbox(f"I confirm this drawing is {target}",
                                            key=key + str(hash(source.getvalue())))
                    if st.button("Save drawing", type="primary", disabled=not confirmed, width="stretch"):
                        save_sample(VOLUNTEER_ROOT, state.writer, mapping[target], image, consent, confirmed)
                        state.round_id += 1
                        state.saved = True
                        st.rerun()
            except (OSError, ValueError, RuntimeError, Image.DecompressionBombError, KeyError) as error:
                st.error(f"Could not save the drawing. {error}")


def main():
    st.set_page_config(
        page_title="Aybloom AI",
        page_icon=str(LOGO),
        layout="wide",
        initial_sidebar_state="expanded",
    )
    load_theme()
    try:
        audit = json.loads(AUDIT_PATH.read_text(encoding="utf-8"))
        mapping = audit["class_to_id"]
        letters = sorted(mapping, key=mapping.get)
    except (OSError, ValueError, KeyError):
        st.error("The prepared dataset is missing. Run the dataset preparation command in the project README.")
        return
    initialize_session(letters)
    page = navigation()
    if page == "Home":
        home_page(audit)
    elif page == "Recognize":
        recognition_page(letters, mapping)
    elif page == "Practice":
        recognition_page(letters, mapping, practice=True)
    else:
        contribution_page(mapping, letters)

    st.markdown(
        '<div class="footer">Aybloom AI · Armenian handwritten character recognition</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
