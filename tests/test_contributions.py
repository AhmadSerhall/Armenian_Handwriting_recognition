# Ahmad Serhal and Melissa Karakouzian
"""Local-only collection and gradient feature checks."""
import numpy as np
import pytest
from PIL import Image, ImageDraw

from demo.collection import new_writer, save_sample, saved_files, remove_sample, resume_writer
from demo.hog import hog


def test_recovery_and_removal(tmp_path):
    writer = new_writer()
    image = Image.new("L", (512, 512), 255)
    ImageDraw.Draw(image).line((20, 80, 200, 300), fill=0, width=15)
    path = save_sample(tmp_path, writer, 0, image, True, True)
    assert resume_writer(tmp_path, writer) == writer
    assert saved_files(tmp_path, writer) == [path]
    with pytest.raises(ValueError):
        remove_sample(tmp_path, new_writer(), path)
    assert path.exists()
    remove_sample(tmp_path, writer, path)
    with pytest.raises(ValueError):
        resume_writer(tmp_path, writer)


def test_gradient_features():
    x = np.zeros((3, 64, 64))
    x[1, :, 30] = 1
    x[2, 30, :] = 1
    features = hog(x)
    assert features.shape == (3, 1764)
    assert np.isfinite(features).all()
    assert not np.allclose(features[1], features[2])
    assert np.allclose(hog(x[1:2])[0], features[1])


def test_personal_examples_are_writer_scoped(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setattr("demo.app.VOLUNTEER_ROOT", tmp_path)
    first, second = new_writer(), new_writer()
    for label, writer in enumerate([first, second]):
        image = Image.new("L", (512, 512), 255)
        ImageDraw.Draw(image).line((40, 40, 140 + label * 90, 300), fill=0, width=15)
        save_sample(tmp_path, writer, label, image, True, True)
    app = AppTest.from_string("""
from demo.app import *
from scripts.prepare_data import LABELS
mapping = dict(zip(LABELS, range(len(LABELS))))
letters = sorted(mapping, key=mapping.get)
initialize_session(letters)
if "started" not in st.session_state:
    switch_collection(%r)
    st.session_state.started = True
st.button("Switch", on_click=switch_collection, args=(%r,))
source = personal_input(mapping)
st.write(source.expected)
""" % (first, second), default_timeout=45).run()
    assert not app.exception
    assert len(app.selectbox[0].options) == 1
    assert app.selectbox[0].options[0].startswith("Ա")
    app.session_state.prediction_history = [{"Letter": "A"}]
    app.button[0].click().run()
    assert not app.exception
    assert app.selectbox[0].options[0].startswith("Բ")
    assert not app.session_state.prediction_history
