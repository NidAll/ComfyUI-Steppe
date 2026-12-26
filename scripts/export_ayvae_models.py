"""Package Recursive exports, original Ay upscaler snapshots and translator EMAs for Steppe repositories."""

import argparse
import csv
import hashlib
import json
import shutil
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from steppe import ayvae, catalog
from steppe.model import ModelInfo, make_release_metadata, read_metadata

UPSCALERS = {
    "500M_base": "ayvae_edge_v1",
    "500M_1step": "ayvae_rf_v1",
    "100M_1step": "ayvae_dmd_100_double_v1",
    "20M_1step": "ayvae_dmd_20_double_v1",
}
SOURCES = {
    "qwen_image_2_1": ("qwen", "Qwen RESEARCH LICENSE AGREEMENT"),
    "ming_image": ("ming", "MIT"),
    "wan_2_1": ("wan21", "Apache-2.0"),
    "h3_image": ("h3image", "MiniMax-H3-Image Community License Agreement"),
    "sdxl": ("sdxl", "MIT"),
    "flux_1": ("flux1", "Apache-2.0"),
    "sd_1_5": ("sd15", "CreativeML Open RAIL-M"),
    "sd_3_5": ("sd35", "Stability AI Community License"),
    "kvae_2d_3_0": ("kvae30", "MIT"),
    "dinac3_96": ("dinac3", "DINOv3 License"),
    "flux_2": ("flux2", "Apache-2.0"),
}


def export(entry: catalog.CatalogEntry, folder: Path, snapshots: Path, manifest: dict, codec: dict) -> dict:
    name = Path(entry.file_name).stem
    source = entry.source_latent_space
    student = entry.kind == "single_step"
    calls = 1 if student else (4 if source else 6)
    if source:
        key, license_name = SOURCES[source]
        row = manifest[key, calls]
        run = row["r2"].split("/")[-2]
    else:
        license_name = "MIT"
        run = UPSCALERS[name.removeprefix("steppe_ayvae_2d_")]
    path = snapshots / f"{run}.safetensors"
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if source and digest != row["sha256"]:
        raise ValueError(f"{path} failed the translator manifest check")
    metadata = json.loads(read_metadata(str(path))["translator" if source else "steppe"])
    config = metadata["config" if source else "model_config"].copy()
    if config.pop("base_mlp_hidden", 0):
        raise ValueError("Unsupported base MLP")
    if source and (metadata["weights"] != "ema" or metadata.get("calls", 4) != calls):
        raise ValueError(f"Unexpected translator variant in {path}")
    state = {}
    for key, tensor in load_file(path).items():
        if key.startswith("stats."):
            if key != "stats.offset":  # unused by the endpoint sampler
                state[key] = tensor.float()
        elif source or key.startswith("ema."):
            state[key.removeprefix("ema.")] = tensor.bfloat16()
    if ("conditioning.guidance_projection.0.weight" in state) != (student and not source):
        raise ValueError(f"Unexpected conditioning in {path}")
    for key in ("rgb_center", "rgb_scale"):
        state["stats." + key] = torch.tensor(codec[key], dtype=torch.float32).view(1, 32, 1, 1)
    if not all(torch.isfinite(value).all() for value in state.values()):
        raise ValueError(f"Nonfinite tensor in {path}")
    info = ModelInfo(name, entry.latent_space, entry.kind, entry.version, config, source)
    description = entry.description
    if source:
        description += " New translator trained by TensorForger on source VAE latents."
    release = make_release_metadata(info, name, description)
    release["modelspec.license"] = license_name
    release["steppe.source"] = f"{run} step {metadata['step']} EMA"
    release["steppe.source_sha256"] = digest
    save_file(state, folder / entry.file_name, metadata=release)
    settings = dict(hff=None, guidance=1.0, noise_scale=1.0, steps=calls)
    if not student:
        settings.update(shift=1.25, correction=0.55)
    if source and len(config["residual_std"]) == 48:
        settings["alpha_noise_scale"] = 0.0
    print(entry.file_name, release["steppe.source"], flush=True)
    return dict(
        version=entry.version,
        kind=entry.kind,
        latent_space=entry.latent_space,
        parameters=sum(t.numel() for k, t in state.items() if not k.startswith("stats.")),
        description=entry.description,
        recommended_settings=settings,
        **({"source_latent_space": source} if source else {}),
    )


def package_recursive(entry: catalog.CatalogEntry, folder: Path, directory: Path) -> dict:
    """Copy the calibrated inference export unchanged, including its provenance and conditioning weights."""
    manifest = json.loads((directory / "manifest.json").read_text())
    row = next(item for item in manifest["models"].values() if item["name"] == entry.file_name)
    path = directory / entry.file_name
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != row["sha256"]:
            raise ValueError(f"{path} failed the Recursive manifest check")
    with safe_open(path, framework="pt") as tensors:
        parameters = sum(tensors.get_tensor(key).numel() for key in tensors.keys() if not key.startswith("stats."))
    shutil.copyfile(path, folder / entry.file_name)
    return dict(
        version=entry.version,
        kind=entry.kind,
        latent_space=entry.latent_space,
        parameters=parameters,
        description=entry.description,
        recommended_settings=dict(hff=None, guidance=1.0, noise_scale=1.0, steps=1),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=Path("../STDev/outputs/exports/steppe2"))
    parser.add_argument("--recursive-dir", type=Path, default=Path("../STDev/outputs/exports/Steppe-AyVAE-Recursive"))
    parser.add_argument(
        "--recursive-only",
        action="store_true",
        help="Add the Recursive exports to an existing Steppe-AyVAE-2D release without rebuilding 2.0 weights.",
    )
    parser.add_argument("--manifest", type=Path, default=Path("../STDev/reports/ayvae/translator_checkpoints.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("../Steppe2HF"))
    args = parser.parse_args()
    if args.recursive_only:
        folder = args.output_dir / "Steppe-AyVAE-2D"
        path = folder / catalog.CATALOG_FILE_NAME
        data = json.loads(path.read_text())
        models = {
            entry.file_name: package_recursive(entry, folder, args.recursive_dir)
            for entry in catalog.ayvae_models()
            if entry.file_name.startswith("steppe_ayvae_recursive_")
        }
        data["default_model"] = next(iter(models))
        data["models"] = models | {name: info for name, info in data["models"].items() if name not in models}
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
        return
    codec = ayvae.read_metadata(str(args.output_dir / "AyVAE-2D/ayvae_2d.safetensors"))
    with args.manifest.open() as stream:
        manifest = {(r["source"], int(r["calls"])): r for r in csv.DictReader(stream) if r["weights"] == "ema"}
    repositories = {}
    for entry in catalog.ayvae_models():
        folder = args.output_dir / entry.repository.split("/")[-1]
        folder.mkdir(parents=True, exist_ok=True)
        data = repositories.setdefault(
            folder,
            dict(
                format="steppe-catalog",
                format_version=1,
                project="Steppe",
                latent_space=entry.latent_space,
                default_model=entry.file_name,
                implementation="https://github.com/TensorForger/ComfyUI-Steppe",
                models={},
            ),
        )
        if entry.source_latent_space:
            data["source_latent_space"] = entry.source_latent_space
        if entry.file_name.startswith("steppe_ayvae_recursive_"):
            data["models"][entry.file_name] = package_recursive(entry, folder, args.recursive_dir)
        else:
            data["models"][entry.file_name] = export(entry, folder, args.source_dir, manifest, codec)
    for folder, data in repositories.items():
        (folder / "config.json").write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
