"""ArmScribe's interactive Armenian handwriting recognition application."""

import json
from html import escape
from pathlib import Path
from secrets import choice
import sys

import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from armscribe.inference import CharacterPredictor
from demo.collection import new_writer, progress, save_sample
from demo.components.drawing_pad import draw_letter

AUDIT_PATH = ROOT / "data/processed/mashtots_uppercase_38/audit.json"
MODEL_PATH = ROOT / "results/cnn_no_augmentation/best_model.pt"
VOLUNTEER_ROOT = ROOT / "data/volunteers"
PAGES = ("Home", "Recognize", "Practice", "Contribute")


@st.cache_resource
def load_model(path, modified):
    mapping = json.loads(AUDIT_PATH.read_text(encoding="utf-8"))["class_to_id"]
    return CharacterPredictor.from_checkpoint(path, mapping)


def load_theme():
    css = (ROOT / "demo/components/theme.css").read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def navigate(page):
    st.session_state.navigation = page


def initialize_session(letters):
    state = st.session_state
    state.setdefault("navigation", "Home")
    state.setdefault("round_id", 0)
    state.setdefault("target", choice(letters))
    state.setdefault("score", 0)
    state.setdefault("attempts", 0)
    state.setdefault("answered", False)
    state.setdefault("writer", new_writer())


def navigation():
    with st.sidebar:
        st.markdown(
            """
            <div class="brand">
                <div class="brand-mark">Ա</div>
                <div class="brand-name">ArmScribe</div>
                <div class="brand-detail">Armenian handwriting recognition</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        page = st.radio("Navigate", PAGES, key="navigation", label_visibility="collapsed")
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
                <div class="hero-letter">Ա</div>
                <div class="hero-art-caption">Հայերեն</div>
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

    st.markdown("#### Explore ArmScribe")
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


def render_prediction(result):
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
            f'<div class="rank-row"><span class="rank-letter">{escape(letter)}</span>'
            f'<span>{score:.1%}</span></div><div class="{track}">'
            f'<div class="rank-fill" style="width:{score * 100:.5f}%"></div></div>',
            unsafe_allow_html=True,
        )
    st.divider()
    preview, description = st.columns([1, 2])
    preview.image(result["preview"], width="stretch")
    description.markdown("**Model input**")
    description.caption("64 × 64 grayscale image after preprocessing.")
    st.caption("Scores describe the model’s confidence among its 38 supported letters.")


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


def run_prediction(source):
    with Image.open(source) as image:
        return load_model(MODEL_PATH, MODEL_PATH.stat().st_mtime_ns).predict(image)


def next_letter(letters):
    state = st.session_state
    state.target = choice([letter for letter in letters if letter != state.target])
    state.round_id += 1
    state.answered = False


def target_card(letter, title):
    st.markdown(
        f'<div class="target-card"><div class="target-label">{escape(title)}</div>'
        f'<div class="target-letter">{escape(letter)}</div></div>',
        unsafe_allow_html=True,
    )


def recognition_page(letters, practice=False):
    state = st.session_state
    if practice:
        page_heading("Learn & practice", "Practice your handwriting",
                     "Write the target letter and see how the model reads your attempt.")
        score_col, attempt_col, action_col = st.columns([1, 1, 1.1])
        with score_col:
            metric_card(state.score, "Correct first attempts")
        with attempt_col:
            metric_card(state.attempts, "Rounds attempted")
        with action_col:
            st.button("Next letter →", type="primary", on_click=next_letter,
                      args=(letters,), width="stretch")
    else:
        page_heading("Recognition studio", "What letter did you write?",
                     "Draw or upload one Armenian capital on a plain background.")

    input_col, result_col = st.columns([1.2, 1], gap="large")
    result = None
    problem = None
    with input_col:
        with st.container(border=True):
            panel_heading("Your handwriting", "Use the canvas or upload a tightly framed image.")
            if practice:
                target_card(state.target, "Target letter")
            key = f"{'Practice' if practice else 'Recognize'}_{state.round_id}"
            try:
                source = image_input(key)
                if source is not None:
                    with st.spinner("Reading your handwriting…"):
                        result = run_prediction(source)
            except (OSError, ValueError, RuntimeError, Image.DecompressionBombError, KeyError) as error:
                problem = str(error)
            if problem:
                st.error(f"Could not process the image. {problem}")
    with result_col:
        with st.container(border=True):
            panel_heading("Prediction", "Standard CNN · single-character recognition")
            if result is None:
                empty_prediction()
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
                        st.info(f"The model read {result['letter']}. Try writing {state.target} again.")
                render_prediction(result)


def contribution_page(mapping, letters):
    state = st.session_state
    page_heading("Independent handwriting study", "Contribute your handwriting",
                 "Help evaluate how well ArmScribe recognizes letters written by new people.")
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
        page_title="ArmScribe AI",
        page_icon="✍️",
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
        recognition_page(letters)
    elif page == "Practice":
        recognition_page(letters, practice=True)
    else:
        contribution_page(mapping, letters)

    st.markdown(
        '<div class="footer">ArmScribe AI · Armenian handwritten character recognition</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
