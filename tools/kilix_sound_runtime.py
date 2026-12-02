"""Assemble and verify an ABI-specific, relocatable YAMNet runtime.

This records file integrity, not a catalog admission or a license agreement.
The model must already have been obtained through the model acquisition path.
"""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import runpy
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import zipfile

MODEL_SHA = "4d8b4a53282dc83ef04e3e7dbc4fbc98082e34e44ed798e16c3a0cdd4c584faf"
LABEL_SHA = "8e1267a120c1932b7273c0d0e0c5529edbb9a35512b437b1c8982baa59047051"
MODEL_FILE = "models/yamnet.tflite"
MANIFEST = "runtime.json"


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def abi():
    return {"python": list(sys.version_info[:2]), "soabi": sysconfig.get_config_var("SOABI"),
            "platform": sysconfig.get_platform(), "machine": platform.machine()}


def model_identity(path):
    if digest(path) != MODEL_SHA:
        raise ValueError("model SHA256 does not match the selected YAMNet artifact")
    with zipfile.ZipFile(path) as archive:
        labels = archive.read("yamnet_label_list.txt")
    if hashlib.sha256(labels).hexdigest() != LABEL_SHA:
        raise ValueError("embedded label identity mismatch")
    from kilix_sound_common import CLASSES, GROUPS
    names = labels.decode("utf-8").splitlines()
    if len(names) != 521:
        raise ValueError("expected 521 labels")
    mapping = {name: [names.index(member) for member in GROUPS[name]] for name in CLASSES}
    return {"sha256": MODEL_SHA, "labels_sha256": LABEL_SHA, "labels": 521,
            "groups": mapping, "aggregation": "max", "sample_rate": 16000,
            "pipe_samples": 16000, "model_samples": 15600}


def file_index(root):
    files = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError("runtime files must not be symlinks")
        if path.is_file() and path.relative_to(root).as_posix() != MANIFEST:
            files[path.relative_to(root).as_posix()] = digest(path)
    return files


def verify(root):
    root = Path(root).resolve()
    data = json.loads((root / MANIFEST).read_text(encoding="utf-8"))
    if data["schema"] != "kilix.sound-runtime/1" or data["abi"] != abi():
        raise ValueError("runtime requires the recorded Python minor version and platform ABI; rebuild it")
    if data["files"] != file_index(root):
        raise ValueError("runtime file integrity mismatch; rebuild it")
    if model_identity(root / MODEL_FILE) != data["model"]:
        raise ValueError("runtime model mapping mismatch")
    actual = {dist.metadata["Name"].lower().replace("_", "-"): dist.version
              for dist in importlib.metadata.distributions(path=[str(root / "site")])}
    if actual != data["packages"]:
        raise ValueError("runtime package identity mismatch")
    return data


def assemble(destination, model, installer="uv", wheelhouse=None):
    destination = Path(destination).absolute()
    if destination.is_symlink() or destination == Path(destination.anchor):
        raise ValueError("unsafe runtime destination")
    identity = model_identity(model)
    source = Path(__file__).resolve().parent
    destination.parent.mkdir(parents=True, exist_ok=True)
    backup = destination.with_name(destination.name + ".previous")
    if backup.exists():
        raise ValueError("previous runtime backup exists; inspect it before rebuilding")
    stage = Path(tempfile.mkdtemp(prefix=".yamnet-", dir=destination.parent))
    try:
        for directory in ("bin", "lib", "models"):
            (stage / directory).mkdir()
        for name in ("kilix-listen-classify", "kilix_sound_common.py", "kilix_sound_runtime.py",
                     "yamnet-requirements.txt", "yamnet-LICENSE.txt", "yamnet-AUDIOSET.txt"):
            shutil.copyfile(source / name, stage / "lib" / name)
        shutil.copyfile(model, stage / MODEL_FILE)
        # Preserve existing acquisition evidence without generating a receipt.
        for provenance in (Path(str(model) + ".provenance"),
                           Path(model).with_name("yamnet.provenance.json")):
            if provenance.is_file():
                shutil.copyfile(provenance, stage / "models" / provenance.name)
        arguments = ["--require-hashes", "--target", str(stage / "site"), "--only-binary", ":all:",
                     "-r", str(stage / "lib/yamnet-requirements.txt")]
        if wheelhouse:
            arguments += ["--no-index", "--find-links", str(Path(wheelhouse).resolve())]
        if shutil.which(installer):
            command = [installer, "pip", "install", "--python", sys.executable, *arguments]
        else:
            command = [sys.executable, "-m", "pip", "install", *arguments]
        subprocess.run(command, check=True, stdout=sys.stderr)
        # Entry points contain build paths and are not used by the classifier.
        shutil.rmtree(stage / "site/bin", ignore_errors=True)
        for cache in list(stage.rglob("__pycache__")):
            shutil.rmtree(cache)
        wrapper = stage / "bin/kilix-listen-classify"
        wrapper.write_text('''#!/bin/sh
set -eu
root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
exec "${KILIX_SOUND_PYTHON:-python3}" -I -S -B "$root/lib/kilix_sound_runtime.py" --launch "$root" "$@"
''', encoding="utf-8")
        wrapper.chmod(0o755)
        packages = {dist.metadata["Name"].lower().replace("_", "-"): dist.version
                    for dist in importlib.metadata.distributions(path=[str(stage / "site")])}
        manifest = {"schema": "kilix.sound-runtime/1", "abi": abi(), "model": identity,
                    "packages": packages, "files": file_index(stage),
                    "admission": "unadmitted; integrity manifest only"}
        (stage / MANIFEST).write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n")
        subprocess.run([str(wrapper), "--check-runtime"], check=True,
                       env={**os.environ, "KILIX_SOUND_PYTHON": sys.executable}, stdout=sys.stderr)
        if destination.exists():
            destination.rename(backup)
        try:
            stage.rename(destination)
        except BaseException:
            if backup.exists():
                backup.rename(destination)
            raise
        # Kept for rollback; no destructive cleanup of the prior runtime.
        return manifest
    finally:
        if stage.exists():
            shutil.rmtree(stage)



def require_content_authority():
    """Use the host's read-only receipt and installed-asset verification."""
    host = os.environ.get("KILIX_HOME")
    launcher = str(Path(host) / "kilix") if host else shutil.which("kilix")
    if host and not os.path.isabs(host):
        raise ValueError("KILIX_HOME must be an absolute directory")
    if not launcher:
        raise ValueError("Kilix Content authority unavailable; start from Kilix or set KILIX_HOME")
    try:
        result = subprocess.run([launcher, "models", "verify", "yamnet"],
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                timeout=30, check=False)
    except (OSError, subprocess.TimeoutExpired) as problem:
        raise ValueError("YAMNet Content verification could not run") from problem
    if result.returncode:
        raise ValueError("YAMNet needs a verified catalog asset and covering licence receipt; "
                         "run kilix models install yamnet")
    return launcher


def content_model():
    """Resolve only the already verified Content asset; never create a receipt."""
    launcher = require_content_authority()
    try:
        result = subprocess.run([launcher, "models", "show", "yamnet"], check=True,
                                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                text=True, timeout=30)
        root = Path(json.loads(result.stdout)["root"])
    except (OSError, subprocess.SubprocessError, ValueError, KeyError) as problem:
        raise ValueError("cannot resolve the verified YAMNet Content asset") from problem
    if not root.is_absolute():
        raise ValueError("Content returned a relative asset root")
    return root / "assets/yamnet/yamnet.tflite"


def launch(root, arguments):
    root = Path(root).resolve()
    sys.path.insert(0, str(root / "lib"))
    verify(root)
    if arguments in (["--check-admission"], ["--check-runtime"]):
        require_content_authority()
    sys.path.insert(0, str(root / "site"))
    # Import checks detect unavailable native dependencies without inference.
    import numpy  # noqa: F401
    from ai_edge_litert.interpreter import Interpreter  # noqa: F401
    if arguments == ["--check-admission"]:
        print("kilix.sound-runtime/content-v1")
        return 0
    if arguments == ["--check-runtime"]:
        print(json.dumps({"runtime_manifest_sha256": digest(root / MANIFEST),
                          "model_sha256": MODEL_SHA, "state": "verified"}))
        return 0
    if any(arg == "--model" or arg.startswith("--model=") for arg in arguments):
        raise ValueError("the packaged runtime binds its model; use the standalone tool for experiments")
    sys.argv = [str(root / "lib/kilix-listen-classify"), "--model", str(root / MODEL_FILE),
                "--strict", *arguments]
    runpy.run_path(sys.argv[0], run_name="__main__")
    return 0


def main():
    if len(sys.argv) > 2 and sys.argv[1] == "--launch":
        return launch(sys.argv[2], sys.argv[3:])
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--destination", required=True)
    parser.add_argument("--model", required=True, help="existing verified model, never a substitute")
    parser.add_argument("--installer", default=os.environ.get("KILIX_UV", "uv"))
    parser.add_argument("--wheelhouse", help="optional local wheels for offline repeatable assembly")
    options = parser.parse_args()
    assemble(options.destination, options.model, options.installer, options.wheelhouse)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, OSError, KeyError, subprocess.CalledProcessError) as problem:
        print(f"kilix sound runtime: {problem}", file=sys.stderr)
        sys.exit(1)
