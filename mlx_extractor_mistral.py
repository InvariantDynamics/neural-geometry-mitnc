"""
Experimental Mistral-family activation extractor for Neural Geometry.

Status: draft local extractor, not a validated v1.2 benchmark path.

This script is intended for exploratory local smoke tests after the repo has an
explicit Python environment contract. It writes generated activation artifacts
outside Git-tracked surfaces and emits cluster-level manifests. Do not use its
outputs for H1/H2 claims until backend hidden-state extraction, split roles,
negative controls, and gate reports are validated.
"""
import mlx.core as mx
import mlx.nn as nn
from mlx_lm import load
import json
import numpy as np
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import platform


SCHEMA_VERSION = "sno.cluster_manifest.v0"
DEFAULT_MODEL_ID = "mistral-small-3.1-24b-4bit"
DEFAULT_CLUSTERING_UNIT = "concept_exemplar_template_seed"
DEFAULT_EVIDENCE_CLASS = "EXPLORATORY"
SPLIT_ROLE_MAP = {
    "A": "METRIC_TRAINING",
    "B": "CALIBRATION",
    "C": "PRIMARY_EVALUATION",
    "D": "REPLICATION",
    "METRIC_TRAINING": "METRIC_TRAINING",
    "CALIBRATION": "CALIBRATION",
    "PRIMARY_EVALUATION": "PRIMARY_EVALUATION",
    "REPLICATION": "REPLICATION",
}


def stable_id(*parts: object, prefix: str) -> str:
    payload = "|".join(str(part) for part in parts)
    return f"{prefix}_{hashlib.sha256(payload.encode('utf-8')).hexdigest()[:16]}"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_split_role(split: str) -> str:
    try:
        return SPLIT_ROLE_MAP[split]
    except KeyError as exc:
        allowed = ", ".join(sorted(SPLIT_ROLE_MAP))
        raise ValueError(f"unsupported split role {split!r}; expected one of {allowed}") from exc


def ensure_generated_paths_are_ignored() -> None:
    gitignore = Path(".gitignore")
    if not gitignore.exists():
        raise RuntimeError(".gitignore is missing; refuse to write generated activation artifacts")
    text = gitignore.read_text()
    required = ["data/raw_activations/", "data/generated/", "*.npy"]
    missing = [entry for entry in required if entry not in text]
    if missing:
        raise RuntimeError(f".gitignore must ignore generated artifacts before extraction: {missing}")

class GeometryExtractor:
    def __init__(self, model_path="mlx-community/Mistral-Small-3.1-24B-Instruct-4bit", 
                 output_dir="./data/raw_activations",
                 manifest_dir="./data/manifests",
                 model_id=DEFAULT_MODEL_ID):
        ensure_generated_paths_are_ignored()
        print(f"Loading {model_path}...")
        self.model, self.tokenizer = load(model_path)
        self.model_path = model_path
        self.model_id = model_id
        self.output_dir = Path(output_dir)
        self.manifest_dir = Path(manifest_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_dir.mkdir(parents=True, exist_ok=True)
        
        self.activations = {}
        self.hooks = []
        
    def register_hooks(self, layer_indices=None):
        """Register hooks for residual stream capture"""
        if layer_indices is None:
            # Sample every 4th layer to save memory
            n_layers = len(self.model.model.layers)
            layer_indices = list(range(0, n_layers, 4))
        
        for idx in layer_indices:
            layer = self.model.model.layers[idx]
            hook = layer.register_forward_hook(
                self._make_hook(f"layer_{idx}")
            )
            self.hooks.append(hook)
        print(f"Registered hooks for layers: {layer_indices}")
        return layer_indices
    
    def _make_hook(self, name):
        def hook(module, inputs, output):
            # output is tuple, take first element, last token
            if isinstance(output, tuple):
                output = output[0]
            # Save last token activation
            self.activations[name] = output[:, -1, :].copy()
        return hook
    
    def extract_cluster(self, concept, exemplar, template, prompts, 
                       seed=42, split="A", frame_id=None):
        """Extract activations for one cluster.

        The cluster is the statistical unit. This method is exploratory until the
        backend hook semantics and metric reports are validated.
        """
        split_role = normalize_split_role(split)
        frame_id = frame_id or stable_id(
            self.model_id,
            concept,
            template,
            "resid_post_last_token",
            prefix="frame",
        )
        cluster_id = stable_id(
            concept,
            exemplar,
            template,
            seed,
            self.model_id,
            frame_id,
            prefix="cluster",
        )
        prompt_ids = [stable_id(cluster_id, idx, prompt, prefix="prompt") for idx, prompt in enumerate(prompts)]
        
        # Clear previous
        self.activations = {}
        
        # Run all prompts in cluster
        batch_acts = {k: [] for k in self.activations.keys()}
        
        for prompt in prompts:
            tokens = self.tokenizer.encode(prompt)
            tokens_mx = mx.array([tokens])
            
            # Forward pass (no generation)
            _ = self.model(tokens_mx)
            mx.eval(self.activations)
            
            # Store
            for name, act in self.activations.items():
                batch_acts.setdefault(name, []).append(
                    np.array(act[0].tolist())
                )
        
        # Save per layer
        manifest_entries = []
        for layer_name, acts in batch_acts.items():
            acts_array = np.stack(acts)  # [n_prompts, d_model]
            artifact_id = stable_id(cluster_id, layer_name, prefix="activation")
            filename = f"{artifact_id}.npy"
            filepath = self.output_dir / filename
            np.save(filepath, acts_array)
            checksum = sha256_file(filepath)
            
            manifest_entries.append({
                "schema_version": SCHEMA_VERSION,
                "cluster_id": cluster_id,
                "concept_family": concept,
                "exemplar": exemplar,
                "template_id": template,
                "seed": seed,
                "split_role": split_role,
                "prompt_ids": prompt_ids,
                "model_id": self.model_id,
                "frame_id": frame_id,
                "clustering_unit": DEFAULT_CLUSTERING_UNIT,
                "evidence_class": DEFAULT_EVIDENCE_CLASS,
                "artifacts": [
                    {
                        "artifact_id": artifact_id,
                        "artifact_kind": "activation_last_token",
                        "layer": layer_name,
                        "path": str(filepath),
                        "sha256": checksum,
                        "shape": list(acts_array.shape),
                    }
                ],
                "metadata": {
                    "model_path": self.model_path,
                    "backend": "mlx-lm",
                    "hook_surface": "layer.register_forward_hook output last token",
                    "n_prompts": len(prompts),
                    "created_at": datetime.now(timezone.utc).isoformat(),
                    "python_version": platform.python_version(),
                    "platform": platform.platform(),
                    "limitations": [
                        "exploratory extractor",
                        "hidden-state hook semantics require backend validation",
                        "not valid for H1/H2 claims without split/gate reports",
                    ],
                },
            })
        
        return manifest_entries
    
    def cleanup(self):
        for hook in self.hooks:
            hook.remove()

# Example usage for v1.2 Tier 1
if __name__ == "__main__":
    extractor = GeometryExtractor()
    layers = extractor.register_hooks()
    
    # Define clusters per v1.2
    concepts = {
        "weekday": ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"],
        "month": ["January","February","March","April","May","June",
                  "July","August","September","October","November","December"],
        "letter": [chr(65+i) for i in range(26)],  # control
    }
    
    templates = {
        "day_after": "The day after {} is",
        "month_after": "The month after {} is",
        "letter_after": "The letter after {} is"
    }
    
    all_manifest = []
    
    for concept, exemplars in concepts.items():
        template = templates.get(f"{concept}_after", "{}")
        for exemplar in exemplars[:3]:  # test with 3 first
            prompts = [template.format(exemplar)] * 5  # 5 seeds would vary
            entries = extractor.extract_cluster(
                concept=concept,
                exemplar=exemplar,
                template=f"{concept}_after",
                prompts=prompts,
                seed=42,
                split="A"
            )
            all_manifest.extend(entries)
    
    # Save manifest. Generated manifest is intentionally local until promoted as
    # a reviewed fixture.
    manifest_path = extractor.manifest_dir / "mistral_small_exploratory_manifest.json"
    with manifest_path.open("w") as f:
        json.dump(all_manifest, f, indent=2)
    
    extractor.cleanup()
    print(f"Done. Saved {len(all_manifest)} activation manifest entries to {manifest_path}.")
