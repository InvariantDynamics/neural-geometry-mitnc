# Stage 2G Known-Geometry Metric-Training Lock Review

Date: 2026-08-02

Decision: `PASS_METRIC_TRAINING_LOCK`

Evidence class: aggregate synthetic metric-training parameter lock; not
calibration, held-out, model, or scientific evidence

## Executive conclusion

The frozen Stage 2G `METRIC_TRAINING` split was consumed exactly once after
explicit authorization and produced a valid passing aggregate lock. All 576
declared identity-frame recognition-family cases were generated and scored in
memory, contributing 53,184 unordered observed pairs. The lock freezes the
formal `PS_v1` scale, the `LGD_v1` local radius, and 19 topology-adapter
candidate values for the separately authorized calibration gate.

This result authorizes no automatic next execution. It does not establish a
passing calibration threshold, topology adapter, held-out result, model
measurement, topology claim, or scientific claim. The metric-training split
must not be regenerated or retried under this contract.

## Authorization and execution boundary

The user instruction `proceed` followed an explicit operator boundary stating
that it would authorize the Stage 2G metric-training one-shot only. Calibration,
primary, replication, and model inference remained unauthorized.

Pre-execution checks confirmed:

- the payload-free runner preflight was valid;
- the outside-Git destination was absent;
- the system reported 81% available memory pressure capacity;
- 1.1 TiB of disk space was available; and
- the full no-model path had passed 1,006 tests before execution.

## Frozen inputs and implementation identity

The execution ran from base commit
`040047afc31911fddb907de8cc4bb1d3844b4e7b` with the complete Stage 2G change
set still uncommitted. Because the aggregate lock schema does not bind a Git
commit or runner-source digest, the exact execution-time file hashes are
preserved here and must be retained in the eventual commit.

| Input | Identity |
| --- | --- |
| Stage 2G preregistration canonical SHA-256 | `5cbde3a1e731f7d66c01eae22a5b9610c554c66c19758a0fbb5d79f9b37f3826` |
| Stage 2G generator canonical SHA-256 | `0ac2f6aca4e838f70f3a598f6bed43d8ebe3b5b121f91af306db58924bfc5ea6` |
| Stage 2G analysis canonical SHA-256 | `29629b3095454976a04f5c961543375ea9f41d0db5fadccfd80a401ac4e459de` |
| Formal metric protocol canonical SHA-256 | `de241a2a32e0799ea6e9555e82d4a607a6e19d2035f7bc82bf88596c4cb5fbe1` |
| Runner source file SHA-256 | `dafb89954642425715bc4a623a617ab31c2162b3a4f3de7780fab3e41ee667d7` |
| Generator source file SHA-256 | `bbeba86330d3a9cb1762aab1fbbd97cf77a6dbfa462302318e3c7ac65e789733` |
| Analysis source file SHA-256 | `d8a59aca3354d4704b173a8065624d513f8e6ba1be2ac91035d5239c977f8fdb` |
| Preregistration validator source file SHA-256 | `afeb0f28a655c918d3252a7252cf0079b69b987eee20282bd450b8a9e62ecd7b` |

## Preserved metric-training package

The exact two-file aggregate package remains outside Git at:

`$NG_LAB_ROOT/reports/known-geometry-stage2g/metric-training-v1`

| Artifact | Identity |
| --- | --- |
| Metric-training lock ID | `stage2g_metric_training_lock_9d9e7e159ca1da6eb140` |
| Lock canonical SHA-256 | `53066503933320e47a23f9f3ce9c33a16f81ec53c0b131296b2f7bd1ebd55914` |
| `metric_training_lock.json` file SHA-256 | `824fb5ba4729dbd986ef172e709518be72ed29479595cd3c32e92add771c4f87` |
| `report_package_manifest.json` file SHA-256 | `85c2a4a21db8366c0d911b0d702046f8bd424d8b22e60adabbe13d3eaef33df9` |
| Support digest | `720bdd3d2060cd4e3e5e8143bcfa16338dcdc82771eaca2c21fac2374edc258b` |
| Topology candidate digest | `10764744760c707da87ec1056c43348e23e92f9cecc8755615208cc4e53627ac` |

The package validator confirmed the exact file set and manifest hashes without
regenerating reserved support.

## Locked aggregate parameters

| Parameter | Locked value |
| --- | ---: |
| Formal `PS_v1` scale | `0.999594074133` |
| `LGD_v1` local radius | `0.6653932671` |
| Topology candidate count | `19` |

The ordered topology-adapter candidates are:

```text
0.2456171012, 0.3569601906, 0.402089853245, 0.5150678057,
0.6659860856, 0.7653449904, 0.8272896715, 1.00694987304,
1.0660543118, 1.1139896289, 1.1999205453, 1.3421594479,
1.4415899018, 1.60896387981, 1.69480101075, 1.85589925462,
1.963150210325, 2.01037537498, 2.19997172389
```

## Runtime and leakage review

- Metric-training support was generated once in memory.
- Metric-training metric values were read only to build the aggregate lock.
- Raw geometry and per-case payloads were not persisted.
- Calibration support was not read.
- Primary and replication support were not read.
- No model was loaded and no model inference occurred.
- The exact passing package was revalidated without support recomputation.
- The metric-training split must not be rerun, refit, or regenerated.

## Claim adjudication

Supported:

- The exact Stage 2G metric-training workload completed and produced a valid
  passing parameter lock.
- The formal scale, local radius, and topology candidate set are now frozen for
  the next calibration gate.
- The aggregate package preserves the declared contract, implementation, and
  artifact lineage without committing raw or per-case data.

Not supported:

- A selected `PS_v1` decision threshold or selected topology parameter.
- Calibration success, observer-frame ranking stability, topology recovery, or
  any held-out result.
- Neural-activation, behavior, model-scale, mechanism, steering, safety,
  product, or scientific claims.
- Permission to rerun metric training or automatically execute calibration.

## Next gate

The next smallest gate is separate explicit authorization for the Stage 2G
calibration one-shot against this exact passing metric-training package.
Calibration must preserve either pass or failure, cannot regenerate metric
training, and cannot access primary or replication support.

## Safe revalidation

```sh
uv run ng-validate-known-geometry-stage2g-training-calibration-runner \
  --repo-root . \
  --metric-training-report-dir $NG_LAB_ROOT/reports/known-geometry-stage2g/metric-training-v1
```

Repository closure changes must also pass project-governance validation and the
complete no-model stage.
