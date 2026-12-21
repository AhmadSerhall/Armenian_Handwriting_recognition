# Ahmad Serhal and Melissa Karakouzian
"""Local, consent-based collection of anonymous canvas drawings."""
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import re
import secrets

from PIL import Image, PngImagePlugin
from aybloom.inference.predictor import prepare_drawing


def new_writer():
    return f"W{secrets.randbits(128):039d}"


def writer_folder(root, writer):
    if not re.fullmatch(r"W[0-9]{3,}", writer):
        raise ValueError("Invalid anonymous writer code.")
    folder = Path(root) / writer
    if folder.is_symlink() or folder.resolve().parent != Path(root).resolve():
        raise ValueError("Invalid volunteer directory.")
    return folder


def progress(root, writer):
    folder = writer_folder(root, writer)
    return [min(3, len(list((folder / str(i)).glob("*.png")))) for i in range(38)]


def save_sample(root, writer, label, image, consent, confirmed):
    if consent is not True or confirmed is not True:
        raise ValueError("Consent and label confirmation are required.")
    if type(label) is not int or not 0 <= label < 38:
        raise ValueError("Invalid class ID.")
    folder = writer_folder(root, writer) / str(label)
    if folder.is_symlink() or not folder.resolve().is_relative_to(Path(root).resolve()):
        raise ValueError("Invalid letter directory.")
    pixels = prepare_drawing(image)
    fingerprint = sha256(pixels.tobytes()).hexdigest()
    for previous in Path(root).glob("W*/*/" + fingerprint + ".png"):
        raise ValueError("Already saved. Please draw a new sample.")
    if progress(root, writer)[label] >= 3:
        raise ValueError("This letter already has three samples.")
    folder.mkdir(parents=True, exist_ok=True)
    metadata = PngImagePlugin.PngInfo()
    for key, value in dict(consent="evaluation-v1", confirmed_label=str(label),
                           consent_utc=datetime.now(timezone.utc).isoformat()).items():
        metadata.add_text(key, value)
    path = folder / (fingerprint + ".png")
    with path.open("xb") as stream:
        pixels.save(stream, format="PNG", pnginfo=metadata)
    return path


def saved_files(root, writer):
    """Only expose regular PNGs belonging to this collection."""
    folder = writer_folder(root, writer)
    files = []
    for label in range(38):
        directory = folder / str(label)
        if directory.resolve().parent != folder.resolve():
            raise ValueError("Invalid letter directory.")
        files.extend(p for p in directory.glob("*.png")
                     if p.is_file() and not p.is_symlink() and re.fullmatch(r"[0-9a-f]{64}", p.stem))
    return sorted(files, key=lambda p: p.stat().st_mtime_ns, reverse=True)


def resume_writer(root, code):
    code = code.strip()
    if not re.fullmatch(r"W[0-9]{12,}", code) or not saved_files(root, code):
        raise ValueError("Check the private code. Only collections with saved samples can resume.")
    return code


def remove_sample(root, writer, path):
    if path not in saved_files(root, writer):
        raise ValueError("Sample unavailable.")
    path.unlink()
