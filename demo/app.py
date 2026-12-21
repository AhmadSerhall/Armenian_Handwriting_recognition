# Ahmad Serhal and Melissa Karakouzian
"""Aybloom's interactive Armenian handwriting recognition application."""

from base64 import b64encode
from collections import Counter
from io import BytesIO
import json
from hashlib import sha256
from datetime import datetime
from html import escape
from pathlib import Path
from unicodedata import name as unicode_name
import sys

import numpy as np
import streamlit as st
from PIL import ImageOps
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from demo.insights import insights_page
from demo.rankings import live_rankings
from model_evaluation.unseen_writer_test import read_drawing
from demo.learning import FREE, RANDOM, FOCUS, PracticeLog, training_examples
from demo.collection import new_writer, progress, save_sample, saved_files, resume_writer, remove_sample
from demo.components.drawing_pad import draw_letter
from demo.components.model_predictions import (
    COMPARE_ALL, FULL, LOCAL, MODEL_NAMES, MODEL_PATHS, augmented_path,
    load_predictor, predict_prepared, prepare_input,
)

LOGO = ROOT / "src/assets/aybloom logo.png"
AUDIT_PATH = ROOT / "data/processed/mashtots_uppercase_38/audit.json"
VOLUNTEER_ROOT = ROOT / "data/volunteers"
PAGES = ("Home", "Recognize", "Learn", "Practice", "Model Insights", "Contribute")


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
    state.setdefault("log", PracticeLog())
    state.setdefault("retry_id", 0)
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
    st.html(
        f"""
        <div class="feature-card"><div class="feature-body">
            <div class="feature-icon">{escape(symbol)}</div>
            <div class="feature-title">{escape(title)}</div>
            <div class="feature-copy">{escape(description)}</div>
        </div></div>
        <script>
          (() => {{
          const cards = [...document.querySelectorAll('.feature-card')];
          const equalize = () => {{
            const heights = cards.map(card => {{
              const style = getComputedStyle(card);
              return card.firstElementChild.offsetHeight + parseFloat(style.paddingTop)
                + parseFloat(style.paddingBottom) + card.offsetHeight - card.clientHeight;
            }});
            const height = Math.max(...heights) + 'px';
            cards.forEach(card => card.style.setProperty('--explore-height', height));
          }};
          const observer = new ResizeObserver(equalize);
          cards.forEach(card => {{
            card.sizeObserver?.disconnect();
            card.sizeObserver = observer;
            observer.observe(card.firstElementChild);
          }});
          equalize();
          }})();
        </script>
        """,
        unsafe_allow_javascript=True,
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
    recognize, learn, practice, contribute = st.columns(4)
    with learn:
        feature_card("Դ", "Learn letters", "Compare printed letters with examples of real handwriting.")
        st.button("Open learning", width="stretch", on_click=navigate, args=("Learn",))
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


def zoom_image(image, label, width="stretch"):
    """Show an image-only trigger and a keyboard-accessible fullscreen dialog."""
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    src = "data:image/png;base64," + b64encode(buffer.getvalue()).decode("ascii")
    title = escape(label)
    st.html(
        f"""
        <div class="zoom-image">
          <button type="button" aria-label="Enlarge {title}" aria-haspopup="dialog">
            <img src="{src}" alt="{title}">
          </button>
          <dialog aria-label="{title}">
            <button type="button" aria-label="Close enlarged image">×</button>
            <img src="{src}" alt="{title}">
          </dialog>
        </div>
        <script>
          document.querySelectorAll('.zoom-image').forEach(root => {{
            const dialog = root.querySelector('dialog');
            root.querySelector('button').onclick = () => dialog.showModal();
            dialog.onclick = () => dialog.close();
          }});
        </script>
        """,
        width=width, unsafe_allow_javascript=True,
    )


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
        with preview:
            zoom_image(result["preview"], "Model input")
        description.markdown("**Model input**")
        description.caption("64 × 64 grayscale image after preprocessing.")
    if "grad_cam" in result:
        with st.expander("Grad-CAM · model attention"):
            st.image(result["grad_cam"], width="stretch")
            st.caption("Highlighted regions contributed positively to this predicted class.")
    elif "grad_cam_error" in result:
        st.caption(f"Grad-CAM unavailable: {result['grad_cam_error']}")
    st.caption("Confidence estimates which class the model favors. It can be high even for a wrong guess.")


@st.cache_resource
def prepared_rows(split):
    with np.load(AUDIT_PATH.with_name(split + ".npz")) as data:
        return data["images"], data["labels"]


def personal_input(mapping):
    """Browse only the collection associated with the active writer code."""
    files = saved_files(VOLUNTEER_ROOT, st.session_state.writer)
    if not files:
        st.info("Save your first drawing in Contribute or resume a collection with your private code.")
        st.button("Open Contribute", on_click=navigate, args=("Contribute",))
        return None
    letters = sorted(mapping, key=mapping.get)
    available = sorted({int(path.parent.name) for path in files})
    label = st.selectbox("Saved letter", available,
                         format_func=lambda i: f"{letters[i]} · {letter_name(letters[i])}")
    samples = [p for p in files if int(p.parent.name) == label][::-1]
    sample_key = f"personal_sample_{label}"
    if len(samples) > 1 and st.button("Random sample"):
        previous = st.session_state.get(sample_key, 0)
        st.session_state[sample_key] = int(np.random.choice([i for i in range(len(samples)) if i != previous]))
    index = st.radio("Drawing", range(len(samples)), horizontal=True, key=sample_key,
                     format_func=lambda i: f"Sample {i+1}")
    pixels = read_drawing(samples[index], label)
    image = Image.fromarray(np.rint(pixels*255).astype("uint8"))
    zoom_image(ImageOps.invert(image), letters[label], width=180)
    st.caption(f"Expected {letters[label]} · Your confirmed label")
    buf = BytesIO()
    image.save(buf, format="PNG")
    buf.expected = letters[label]
    return buf


def personal_evaluation(files, letters):
    """Evaluate confirmed samples in memory, without storing private results."""
    if not st.button("Evaluate my handwriting", width="stretch"):
        return
    labels = np.array([int(path.parent.name) for path in files])
    try:
        images = np.stack([read_drawing(path, int(label)) for path, label in zip(files, labels)])
    except (OSError, ValueError):
        st.warning("A drawing could not be verified. Refresh the collection and try again.")
        return
    st.caption(f"{len(files)} drawings · {len(set(labels))} letters · Personal results only")
    for name in MODEL_NAMES:
        path = MODEL_PATHS[name]
        if not path.is_file():
            st.warning(f"{name} unavailable · missing {path.relative_to(ROOT)}")
            continue
        try:
            model = load_model(name, path.stat().st_mtime_ns)
            order = live_rankings(model, name, images)
        except (OSError, ValueError, RuntimeError, ImportError) as exc:
            st.warning(f"{name} unavailable · {exc}")
            continue
        guesses = order[:, 0]
        correct = int((guesses == labels).sum())
        top = (order[:, :3] == labels[:, None]).any(axis=1).mean()
        st.progress(correct / len(files), text=f"{name} · {correct}/{len(files)} correct "
                    f"({correct/len(files):.1%}) · Top 3 {top:.1%}")
        misses = Counter((letters[a], letters[b]) for a, b in zip(labels, guesses) if a != b)
        if misses:
            st.caption("Most common misses · " + " · ".join(
                f"{a} → {b} ({n})" for (a, b), n in misses.most_common(3)))


def dataset_input():
    source = st.radio("Dataset source", ["Mashtots dataset", "My contributions"], horizontal=True)
    letters = json.loads(AUDIT_PATH.read_text(encoding="utf8"))["class_to_id"]
    if source == "My contributions":
        return personal_input(letters)
    letter = st.selectbox("Known letter", sorted(letters, key=letters.get))
    images, labels = prepared_rows("test")
    rows = np.flatnonzero(labels == letters[letter])
    if st.button("Another example") or st.session_state.get("example_row") not in rows:
        st.session_state.example_row = int(np.random.choice(rows))
    row = st.session_state.example_row
    image = Image.fromarray(np.rint(images[row]*255).astype("uint8"))
    zoom_image(ImageOps.invert(image), letter, width=180)
    st.caption(f"Local test row {row} · Expected {letter}. Older checkpoints may have seen these images.")
    buf = BytesIO()
    image.save(buf, format="PNG")
    buf.expected = letter
    return buf


def image_input(key):
    options = ["Draw", "Upload"]
    if key.startswith("Recognize_"):
        options.append("Dataset examples")
    method = st.radio("Input method", options, horizontal=True, key=f"method_{key}",
                      label_visibility="collapsed" if key.startswith("Practice_") else "visible")
    if method == "Draw":
        return draw_letter(key)
    if method == "Dataset examples":
        return dataset_input()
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


def practice_header(letters, title="Your handwriting"):
    index = letters.index(st.session_state.target)
    with st.container(key="practice_header", horizontal=True, vertical_alignment="center",
                      horizontal_alignment="distribute"):
        st.markdown(f'<div class="panel-heading">{title}</div>',
                    unsafe_allow_html=True, width="content")
        if title == "Target letter" and st.session_state.practice_mode != FREE:
            st.button("Next challenge →", type="primary", on_click=challenge_round, args=(letters,))
            return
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
        zoom_image(st.session_state.prepared_input, "Shared input", width=100)
        st.caption("Shared input")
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


@st.cache_data(show_spinner="Loading handwriting examples…")
def gallery(classes):
    return training_examples(AUDIT_PATH.with_name("train.npz"), classes)


def show_examples(letter, mapping, count=3, offset=0):
    try:
        samples = gallery(len(mapping))[mapping[letter]]
    except (OSError, ValueError, KeyError) as error:
        st.warning(f"Training examples unavailable. {error}")
        return
    with st.container(horizontal=True, gap="small", horizontal_alignment="center"):
        for i in range(min(count, len(samples))):
            zoom_image(samples[(offset + i) % len(samples)],
                       f"Handwritten {letter} example {offset + i + 1}", width=88)


def practice_letter(letter):
    st.session_state.practice_mode = FREE
    select_target(letter)
    navigate("Practice")


def learn_page(letters, mapping):
    state = st.session_state
    page_heading("Learn", "From print to handwriting",
                 "Compare a printed capital with real examples from the Mashtots training set.")
    practice_header(letters, "Explore letters")
    letter = state.target
    printed, examples = st.columns([1, 2])
    with printed:
        with st.container(key="learn_letter", height="stretch", vertical_alignment="center"):
            target_card(letter, letter_name(letter))
        st.button("Practice this letter", key="learn_practice", type="primary", width="stretch",
                  on_click=practice_letter, args=(letter,))
    with examples:
        with st.container(border=True, height="stretch"):
            panel_heading("Handwritten examples", "Look at where the strokes meet and how the proportions vary.")
            if st.button("Show other examples"):
                state.example_offset = (state.get("example_offset", 0) + 6) % 12
            show_examples(letter, mapping, 6, state.get("example_offset", 0))


def challenge_round(letters):
    state = st.session_state
    select_target(state.log.challenge(state.practice_mode, letters, state.target))


def reset_practice():
    state = st.session_state
    state.log = PracticeLog()
    state.practice_mode = FREE
    select_target(state.target)


def practice_dashboard(letters):
    state = st.session_state
    log = state.log
    modes = [FREE, RANDOM, FOCUS]
    mode = st.radio("Practice mode", modes, horizontal=True, key="practice_mode",
                    on_change=challenge_round, args=(letters,))
    if mode == FOCUS and not log.difficult():
        st.caption("No missed targets yet. Random challenges will start your practice list.")
    elif mode == FOCUS:
        st.caption("Practice up to five letters with the lowest first-attempt match rates.")
    elif mode == RANDOM:
        st.caption("Each new challenge picks a different letter at random.")
    total, hits = log.attempts.total(), log.matches.total()
    with st.container(key="practice_controls"):
        stats = [(hits, "Correct"), (total, "Attempts"),
                 (f"{hits / total:.0%}" if total else "—", "Accuracy"),
                 (log.streak, "Current streak"), (log.best, "Best streak")]
        for col, (value, label) in zip(st.columns(5), stats):
            with col:
                metric_card(value, label)
    st.caption("Only the first prediction per round counts. Scores reflect model agreement across this session.")
    if total:
        with st.expander(f"Session progress · {len(log.attempts)} of {len(letters)} letters attempted"):
            st.progress(len(log.attempts) / len(letters))
            ranked = log.ranked()
            st.write("Highest match rate", " · ".join(
                k for k in ranked if log.matches[k] * log.attempts[ranked[-1]]
                == log.matches[ranked[-1]] * log.attempts[k]))
            st.dataframe([{"Letter": k, "Name": letter_name(k), "Attempts": log.attempts[k],
                           "Correct": log.matches[k], "Accuracy": f"{log.matches[k]/log.attempts[k]:.1%}"}
                          for k in ranked], hide_index=True)
            if log.confusions:
                st.markdown("**Most frequent mismatches · target → prediction**")
                for (target, guess), n in log.confusions.most_common(3):
                    st.write(f"{target} → {guess} · {n} times")
            st.button("Reset practice progress", on_click=reset_practice)
        if log.difficult():
            with st.container(horizontal=True, vertical_alignment="center"):
                st.markdown("**Recommended practice**", width="content")
                for k in log.difficult()[:3]:
                    st.button(f"{k} · {letter_name(k)}", key=f"review_{k}",
                              on_click=practice_letter, args=(k,))


def minimize_result():
    st.session_state.result_open = False


@st.dialog("Practice result", width="medium", on_dismiss=minimize_result)
def practice_result(result, selection, letters, mapping):
    state = st.session_state
    target, guess = state.target, result["letter"]
    match = target == guess
    top = [letter for letter, _ in result["top_three"]]
    if match:
        st.success(f"Match! {selection} recognized {target} · {letter_name(target)}.")
    else:
        rank = f"ranked #{top.index(target)+1}" if target in top else "outside the top three"
        st.info(f"The target was {rank}. The model can misread handwriting.")
    with st.container(key="practice_comparison"):
        for column, label, letter in zip(st.columns(2), ("Target", "Model read"), (target, guess)):
            with column:
                target_card(letter, f"{label} · {letter_name(letter)}")
    st.caption(f"{selection} · {result['confidence']:.1%} confidence · Retries leave your score unchanged.")
    hide, retry, advance = st.columns(3)
    if hide.button("Minimize", width="stretch"):
        minimize_result()
        st.rerun()
    if retry.button("Try again", width="stretch"):
        minimize_result()
        state.retry_id += 1
        st.rerun()
    if advance.button("Next letter →", type="primary", width="stretch"):
        minimize_result()
        if state.practice_mode == FREE:
            select_target(letters[(letters.index(target) + 1) % len(letters)])
        else:
            challenge_round(letters)
        st.rerun()
    with st.expander("Top three predictions and model input"):
        render_prediction(result)
    if not match:
        with st.expander("Compare handwriting examples"):
            for letter in (target, guess):
                st.markdown(f"**{letter} · {letter_name(letter)}**")
                show_examples(letter, mapping)


def reference_panel(result, selection, letters, mapping):
    """Keep the prompt visible and retain the last submitted result until cleared."""
    state = st.session_state
    with st.container(border=True, key="practice_reference"):
        practice_header(letters, "Target letter")
        target_card(state.target, letter_name(state.target))
        with st.container(key="practice_examples"), st.expander("Handwriting examples"):
            show_examples(state.target, mapping)
        if not result or "error" in result:
            state.result_token = None
            minimize_result()
            if result:
                st.warning(result["error"])
            elif not MODEL_PATHS[selection].is_file():
                st.warning(f"Missing model: {MODEL_PATHS[selection].relative_to(ROOT)}")
            return
        token = (state.prediction_token, selection, state.get("check_number", 0))
        if state.get("result_token") != token:
            state.result_token = token
            state.result_open = True
            if state.log.record(state.round_id, state.target, result["letter"]):
                st.rerun()
        st.caption(f"Last check · {selection}")
        if st.button(f"View result  ·  {result['letter']}  {result['confidence']:.1%}",
                     width="stretch", key="restore_result"):
            state.result_open = True
        if state.get("result_open") and not state.get("picking_letter"):
            practice_result(result, selection, letters, mapping)


def recognition_page(letters, mapping, practice=False):
    state = st.session_state
    MODEL_PATHS["Augmented CNN"] = augmented_path()
    if practice:
        page_heading("Learn & practice", "Practice your handwriting",
                     "Write the target letter and see how the model reads your attempt.")
        practice_dashboard(letters)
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
                st.markdown('<div class="panel-heading">Your handwriting</div>', unsafe_allow_html=True)
                st.markdown(f'<div class="mobile-target">{state.target} · {letter_name(state.target)}</div>',
                            unsafe_allow_html=True)
            else:
                panel_heading("Your handwriting", "Use the canvas or upload a tightly framed image.")
            key = f"{'Practice' if practice else 'Recognize'}_{state.round_id}"
            if practice:
                key += f"_{state.retry_id}"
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
    if practice:
        with result_col:
            reference_panel(result, selection, letters, mapping)
        return
    with result_col:
        with st.container(border=True, key="prediction_panel"):
            if results and hasattr(source, "expected"):
                for name, item in results.items():
                    if "letter" in item:
                        verdict = "Match" if item["letter"] == source.expected else "Miss"
                        st.caption(f"{name} · {verdict} · expected {source.expected}")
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
                render_prediction(result)
    for name, item in results.items():
        if "neighbors" in item:
            with st.expander(f"{name} · nearest training examples"):
                st.caption("Closest first. Smaller distance means closer in this model’s feature space.")
                images, labels = prepared_rows("train")
                with st.container(horizontal=True):
                    for row, distance in item["neighbors"]:
                        img = images[row].reshape(64, 64)
                        st.image(1-img.clip(0, 1), width=85, caption=f"{letters[labels[row]]} · {distance:.2f}")
    prediction_history()


def switch_collection(writer):
    state = st.session_state
    state.prediction_history = []
    for key in ("prediction_token", "prepared_input", "current_predictions", "current_signatures"):
        state.pop(key, None)
    state.writer = writer
    state.round_id += 1
    state.pop("saved", None)
    state.pop("collection_target", None)


@st.dialog("Remove this sample?")
def confirm_remove(writer, path):
    st.write("This permanently deletes the selected drawing. You can then draw a replacement.")
    if st.button("Delete permanently", type="primary"):
        if st.session_state.writer == writer:
            remove_sample(VOLUNTEER_ROOT, writer, path)
            st.session_state.collection_target = int(path.parent.name)
            st.session_state.round_id += 1
        st.rerun()


def contribution_page(mapping, letters):
    state = st.session_state
    page_heading("Independent handwriting study", "Contribute your handwriting",
                 "Help us test recognition on new handwriting. Your samples stay separate from model training.")
    with st.container(border=True):
        st.markdown("**1 · Join or resume**")
        st.write("Draw up to three versions of each letter. You can stop at any time. "
                 "We store normalized PNGs, labels, a writer code and consent time locally in "
                 "`data/volunteers` for evaluation. No names or signatures. "
                 "Keep your private code for removal requests. Samples are due for deletion after grading.")
        with st.expander("Private code · save this to resume"):
            st.caption("Anyone with this code can view or delete these drawings. Keep it private.")
            st.code(state.writer, language=None)
        with st.expander("Resume a saved collection"):
            with st.form("resume", clear_on_submit=True):
                code = st.text_input("Private writer code", type="password")
                if st.form_submit_button("Resume"):
                    try:
                        switch_collection(resume_writer(VOLUNTEER_ROOT, code))
                        st.rerun()
                    except ValueError as exc:
                        st.error(str(exc))
        st.button("Switch to a new writer", on_click=lambda: switch_collection(new_writer()))
        consent = st.checkbox("I agree to the collection and use described above.", key="agree_" + state.writer)
    if not consent:
        return

    counts = progress(VOLUNTEER_ROOT, state.writer)
    total = sum(counts)
    stats = [(total, "Drawings saved"), (counts.count(3), "Letters complete"),
             (114-total, "Remaining"), (f"{total/114:.0%}", "Progress")]
    for column, (value, title) in zip(st.columns(4), stats):
        with column:
            metric_card(value, title)
    st.progress(total / 114)
    if message := state.pop("saved", None):
        st.success(message)

    files = saved_files(VOLUNTEER_ROOT, state.writer)
    if files:
        MODEL_PATHS["Augmented CNN"] = augmented_path()
        with st.container(border=True):
            personal_evaluation(files, letters)
        with st.expander("My saved handwriting", expanded=bool(message)):
            options = ["All"] + [letter for letter in letters if counts[mapping[letter]]]
            chosen = st.selectbox("Filter gallery", options)
            visible = [p for p in files if chosen == "All" or int(p.parent.name) == mapping[chosen]]
            with st.container(horizontal=True):
                for path in visible:
                    letter = letters[int(path.parent.name)]
                    with st.container(width=112, border=True):
                        st.markdown(f"**{letter}** · {letter_name(letter)}")
                        with Image.open(path) as image:
                            zoom_image(ImageOps.invert(image), letter)
                        if st.button("Remove", key="remove_" + path.stem):
                            confirm_remove(state.writer, path)
    if total == 114:
        st.success("Collection complete. Thank you!")
        return
    index = state.get("collection_target", 0)
    if counts[index] >= 3:
        index = next(i for i, count in enumerate(counts) if count < 3)
    with st.expander("Choose a letter · alphabet progress"):
        st.caption("Each counter shows saved samples out of three. Completed letters are disabled.")
        with st.container(horizontal=True):
            for i, letter in enumerate(letters):
                if st.button(f"{letter}  {counts[i]}/3", key=f"collect_{i}", disabled=counts[i] == 3,
                             type="primary" if i == index else "secondary"):
                    state.collection_target = i
                    state.round_id += 1
                    st.rerun()
    target = letters[index]
    key = f"Volunteer_{state.round_id}_{target}"
    left, right = st.columns([1.2, 1])
    with left, st.container(border=True):
        panel_heading("2 · Draw the letter", "Choose Check drawing to preview before saving.")
        with st.container(key="contribute_tools"):
            source = draw_letter(key)
    with right, st.container(border=True):
        target_card(target, f"{letter_name(target)} · Sample {counts[index]+1} of 3")
        panel_heading("3 · Review and save", "Confirm the intended letter, even if a model might misread it.")
        if source is None:
            st.caption("Your preview will appear here after you check the drawing.")
            return
        try:
            with Image.open(source) as image:
                zoom_image(image, f"Your drawing of {target}", width=210)
                confirmed = st.checkbox(f"I confirm this drawing is {target}",
                                        key=key + sha256(source.getvalue()).hexdigest())
                if st.button("Save drawing", key="save_drawing", type="primary",
                             disabled=not confirmed, width="stretch"):
                    save_sample(VOLUNTEER_ROOT, state.writer, index, image, consent, confirmed)
                    state.round_id += 1
                    state.collection_target = index
                    state.saved = f"Saved {target} · {counts[index]+1} of 3. Find it in My saved handwriting."
                    st.rerun()
        except (OSError, ValueError) as exc:
            st.error(str(exc))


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
    elif page == "Learn":
        learn_page(letters, mapping)
    elif page == "Practice":
        recognition_page(letters, mapping, practice=True)
    elif page == "Model Insights":
        insights_page(letters)
    else:
        contribution_page(mapping, letters)

    st.markdown(
        '<div class="footer">Aybloom AI · Armenian handwritten character recognition</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
