from __future__ import annotations

import hashlib
import os
import tempfile
import unittest
from pathlib import Path

from neural_geometry.system_resonance_model_snapshot_attestation import (
    VERIFICATION_SCHEMA_VERSION,
    build_attestation_package,
    inspect_snapshot,
    load_json,
    validate_contract,
    validate_package,
)


ROOT = Path(__file__).resolve().parents[1]
CONSUMER_ROOT = ROOT.parent / "systems-resonance"
CONTRACT_PATH = (
    CONSUMER_ROOT
    / "protocols"
    / "neural-geometry-pythia410m-model-snapshot-attestation.v0.1.json"
)


class SystemResonanceModelSnapshotAttestationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.contract = load_json(CONTRACT_PATH)
        self.temporary = tempfile.TemporaryDirectory()
        self.temp_root = Path(self.temporary.name)
        self.cache_root = self.temp_root / "cache"
        identity = self.contract["snapshot_identity"]
        model_cache = self.cache_root / identity["cache_repo_directory"]
        blobs = model_cache / "blobs"
        snapshot = model_cache / "snapshots" / identity["revision"]
        blobs.mkdir(parents=True)
        snapshot.mkdir(parents=True)
        for index, item in enumerate(identity["exact_files"]):
            content = f"producer-fixture-{index}-{item['path']}".encode()
            digest = hashlib.sha256(content).hexdigest()
            blob_id = digest if "model_weights" in item["role"] else hashlib.sha1(content).hexdigest()
            (blobs / blob_id).write_bytes(content)
            os.symlink(Path("../../blobs") / blob_id, snapshot / item["path"])
        self.package_dir = self.temp_root / "package"

    def tearDown(self) -> None:
        self.temporary.cleanup()

    @staticmethod
    def fake_verifier(cache_root, contract, executable):
        del cache_root, executable
        identity = contract["snapshot_identity"]
        return {
            "schema_version": VERIFICATION_SCHEMA_VERSION,
            "status": "pass",
            "verifier": "huggingface_hub_cli",
            "verifier_version": "test-double",
            "repo_type": identity["repo_type"],
            "repo_id": identity["repo_id"],
            "revision": identity["revision"],
            "checked_file_count": 8,
            "fail_on_missing_files": True,
            "fail_on_extra_files": True,
            "command_template": "hf cache verify <REPO_ID> --revision <REVISION> --cache-dir <CACHE_ROOT> --fail-on-missing-files --fail-on-extra-files --format json",
            "raw_stdout_sha256": "0" * 64,
            "cache_path_persisted": False,
        }

    def test_contract_and_snapshot_inspection_preserve_e1_boundary(self) -> None:
        validation = validate_contract(
            self.contract,
            contract_path=CONTRACT_PATH,
            consumer_repo_root=CONSUMER_ROOT,
        )
        snapshot = inspect_snapshot(self.cache_root, self.contract)
        self.assertTrue(validation["valid"])
        self.assertEqual(snapshot["exact_file_count"], 8)
        self.assertFalse(snapshot["model_loaded"])
        self.assertFalse(self.contract["execution_readiness"]["g4_execution_authorized"])

    def test_package_is_atomic_exact_and_self_validating(self) -> None:
        build_attestation_package(
            repo_root=ROOT,
            consumer_repo_root=CONSUMER_ROOT,
            contract_path=CONTRACT_PATH,
            cache_root=self.cache_root,
            output_dir=self.package_dir,
            verifier=self.fake_verifier,
        )
        result = validate_package(
            package_dir=self.package_dir,
            cache_root=self.cache_root,
            contract=self.contract,
            contract_path=CONTRACT_PATH,
            consumer_repo_root=CONSUMER_ROOT,
            verifier=self.fake_verifier,
        )
        self.assertTrue(result["valid"])
        self.assertFalse(result["weights_deserialized"])
        self.assertFalse(result["g4_execution_authorized"])


if __name__ == "__main__":
    unittest.main()
