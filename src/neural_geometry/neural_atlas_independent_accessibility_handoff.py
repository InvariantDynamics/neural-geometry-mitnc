from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from neural_geometry.artifact_io import (
    assert_path_outside_repo,
    load_json_object,
    write_json_object,
)
from neural_geometry.neural_atlas_bundle import (
    CONTRACT_PATH as BUNDLE_CONTRACT_PATH,
    load_neural_atlas_bundle,
)
from neural_geometry.neural_atlas_hosted_release_preregistration import (
    CONTRACT_PATH as HOSTED_PREREGISTRATION_CONTRACT_PATH,
    build_independent_accessibility_review_template,
    validate_hosted_release_preregistration_contract,
    validate_hosted_validation_receipt,
    validate_independent_accessibility_review_receipt,
)
from neural_geometry.neural_atlas_hosted_release_review import (
    CONTRACT_PATH as HOSTED_RELEASE_REVIEW_CONTRACT_PATH,
)

CONTRACT_PATH = Path(
    "protocols/product_contracts/"
    "neural_atlas_independent_accessibility_handoff_v1.json"
)
CONTRACT_SCHEMA_VERSION = (
    "sno.neural_atlas_independent_accessibility_handoff_contract.v1"
)
REPORT_SCHEMA_VERSION = "sno.neural_atlas_independent_accessibility_handoff.v1"
VALIDATION_SCHEMA_VERSION = (
    "sno.neural_atlas_independent_accessibility_handoff_validation.v1"
)
EVIDENCE_CLASS = "NEURAL_ATLAS_INDEPENDENT_ACCESSIBILITY_REVIEW_HANDOFF"
CLAIM_CLASSIFICATION = (
    "independent_reviewer_handoff_not_accessibility_release_production_or_"
    "scientific_evidence"
)
CREATED_AT = "2026-08-19T00:00:00Z"
PACKAGE_FILE_SET = (
    "bundle_manifest.json",
    "hosted_validation_receipt.json",
    "independent_accessibility_review_receipt.json",
    "independent_review_handoff.json",
    "review_brief.md",
    "review_workbook.html",
    "validation.json",
)
EXPECTED_REVIEWER_CONSTRAINTS = (
    "reviewer_did_not_author_the_neural_atlas_bundle",
    "reviewer_did_not_implement_the_hosted_release_package",
    "reviewer_records_conflicts_and_tool_versions",
)


def _json_bytes(value: dict[str, Any]) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True) + "\n").encode("utf-8")


def _json_sha256(value: dict[str, Any]) -> str:
    return hashlib.sha256(_json_bytes(value)).hexdigest()


def _text_sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def validate_independent_accessibility_handoff_contract(
    contract: dict[str, Any],
) -> dict[str, Any]:
    errors: list[str] = []
    if contract.get("schema_version") != CONTRACT_SCHEMA_VERSION:
        errors.append("contract_schema_version_mismatch")
    if contract.get("report_schema_version") != REPORT_SCHEMA_VERSION:
        errors.append("report_schema_version_mismatch")
    if contract.get("evidence_class") != EVIDENCE_CLASS:
        errors.append("evidence_class_mismatch")
    if contract.get("claim_classification") != CLAIM_CLASSIFICATION:
        errors.append("claim_classification_mismatch")
    if contract.get("bundle_contract_ref") != BUNDLE_CONTRACT_PATH.as_posix():
        errors.append("bundle_contract_ref_mismatch")
    if (
        contract.get("hosted_release_preregistration_ref")
        != HOSTED_PREREGISTRATION_CONTRACT_PATH.as_posix()
    ):
        errors.append("hosted_release_preregistration_ref_mismatch")
    if (
        contract.get("hosted_release_review_ref")
        != HOSTED_RELEASE_REVIEW_CONTRACT_PATH.as_posix()
    ):
        errors.append("hosted_release_review_ref_mismatch")
    if tuple(contract.get("package_file_set", [])) != PACKAGE_FILE_SET:
        errors.append("package_file_set_mismatch")
    if (
        tuple(contract.get("required_reviewer_constraints", []))
        != EXPECTED_REVIEWER_CONSTRAINTS
    ):
        errors.append("required_reviewer_constraints_mismatch")
    workbook = contract.get("workbook")
    if (
        not isinstance(workbook, dict)
        or workbook.get("allowed_result_statuses")
        != ["NOT_RUN", "PASS", "FAIL"]
        or workbook.get("export_filename")
        != "independent_accessibility_review_receipt.json"
        or workbook.get("offline_capable") is not True
        or workbook.get("prefilled_pass_results_allowed") is not False
    ):
        errors.append("workbook_contract_invalid")
    if (
        contract.get("production_promotion_authorized") is not False
        or contract.get("release_authorized") is not False
        or contract.get("scientific_claim_ready") is not False
        or contract.get("authority_state") != "VIEW_ONLY"
        or contract.get("raw_payloads_included") is not False
    ):
        errors.append("handoff_authority_boundary_drift")
    return {"valid": not errors, "errors": sorted(errors)}


def build_independent_accessibility_handoff(
    *,
    repo_root: Path,
    bundle_manifest: dict[str, Any],
    hosted_receipt: dict[str, Any],
    contract: dict[str, Any],
) -> dict[str, Any]:
    contract_validation = validate_independent_accessibility_handoff_contract(
        contract
    )
    if not contract_validation["valid"]:
        raise ValueError("invalid independent accessibility handoff contract")
    preregistration = load_json_object(
        repo_root / HOSTED_PREREGISTRATION_CONTRACT_PATH
    )
    if not validate_hosted_release_preregistration_contract(preregistration)[
        "valid"
    ]:
        raise ValueError("invalid hosted-release preregistration")
    hosted_validation = validate_hosted_validation_receipt(
        receipt=hosted_receipt,
        contract=preregistration,
        bundle_manifest=bundle_manifest,
    )
    if hosted_validation["accepted"] is not True:
        raise ValueError("independent review requires an accepted hosted receipt")
    template = build_independent_accessibility_review_template(
        contract=preregistration
    )
    template_validation = validate_independent_accessibility_review_receipt(
        receipt=template, contract=preregistration
    )
    if template_validation != {
        "valid": True,
        "errors": [],
        "complete": False,
        "accepted": False,
    }:
        raise ValueError("independent review template is not an exact NOT_RUN receipt")

    preview_url = str(hosted_receipt["preview_url"]).rstrip("/")
    hosted_routes = {
        row["route_id"]: row for row in hosted_receipt["route_results"]
    }
    return {
        "schema_version": REPORT_SCHEMA_VERSION,
        "report_id": "neural_atlas_independent_accessibility_handoff_v1",
        "created_at": CREATED_AT,
        "contract_ref": CONTRACT_PATH.as_posix(),
        "evidence_class": EVIDENCE_CLASS,
        "claim_classification": CLAIM_CLASSIFICATION,
        "bundle_id": bundle_manifest["bundle_id"],
        "bundle_manifest_sha256": _json_sha256(bundle_manifest),
        "hosted_receipt_sha256": _json_sha256(hosted_receipt),
        "project_id": hosted_receipt["project_id"],
        "deployment_id": hosted_receipt["deployment_id"],
        "preview_url": preview_url,
        "protection_method": hosted_receipt["protection_method"],
        "standard": template["standard"],
        "required_reviewer_constraints": contract[
            "required_reviewer_constraints"
        ],
        "environment_count": len(template["environment_results"]),
        "scenario_count": len(template["scenario_results"]),
        "routes": [
            {
                "route_id": route["route_id"],
                "href": route["href"],
                "url": f"{preview_url}/{route['href']}",
                "body_sha256": hosted_routes[route["route_id"]][
                    "body_sha256"
                ],
            }
            for route in bundle_manifest["routes"]
        ],
        "ready_for_independent_reviewer": True,
        "review_access_granted": False,
        "review_complete": False,
        "accepted": False,
        "production_promotion_authorized": False,
        "release_authorized": False,
        "scientific_claim_ready": False,
        "authority_state": "VIEW_ONLY",
        "raw_payloads_included": False,
        "recommendation": "ASSIGN_INDEPENDENT_REVIEWER_AND_GRANT_BOUNDED_ACCESS",
        "limitations": [
            "This handoff does not identify, appoint, or contact a reviewer.",
            "Protected-preview access must be granted through a separately authorized path.",
            "The workbook begins with every result NOT_RUN and cannot self-certify independence.",
            "Internal browser QA is not independent assistive-technology evidence.",
            "This handoff grants no production, release, execution, or scientific authority.",
        ],
    }


def render_review_brief(report: dict[str, Any]) -> str:
    constraints = "\n".join(
        f"- `{item}`" for item in report["required_reviewer_constraints"]
    )
    routes = "\n".join(
        f"- `{row['route_id']}`: {row['url']} · `{row['body_sha256']}`"
        for row in report["routes"]
    )
    limitations = "\n".join(f"- {item}" for item in report["limitations"])
    return f"""# Neural Atlas v1 independent accessibility review brief

Status: `READY_FOR_REVIEWER_ASSIGNMENT` · review complete: `false`

Target: `{report['preview_url']}`

Standard: `{report['standard']}`

This kit is checksum-bound to deployment `{report['deployment_id']}` and the
exact validated Neural Atlas bundle. Obtain separately authorized protected
access before opening the target. Do not test another alias or deployment.

## Reviewer independence

The reviewer must attest to all of the following:

{constraints}

## Required matrix

- Three environments: VoiceOver/Safari, NVDA/Firefox, and keyboard-only Chrome.
- Twelve scenarios per environment; 36 scenario results total.
- Record operating-system, browser, and assistive-technology versions.
- Record every failure and finding. A completed negative review is valid evidence.
- Export the completed JSON receipt from `review_workbook.html`.

## Bound routes

{routes}

## Return artifact

Return only `independent_accessibility_review_receipt.json`. The product intake
will validate its identity, independence attestations, complete matrix,
findings ledger, result semantics, and authority boundary before updating any
gate.

## Limitations

{limitations}
"""


def _script_json(value: dict[str, Any]) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).replace(
        "</", "<\\/"
    )


def render_review_workbook(
    *, report: dict[str, Any], receipt_template: dict[str, Any]
) -> str:
    document = _WORKBOOK_HTML.replace("__HANDOFF_JSON__", _script_json(report))
    return document.replace("__RECEIPT_TEMPLATE_JSON__", _script_json(receipt_template))


_WORKBOOK_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; img-src data:; base-uri 'none'; form-action 'none'; frame-ancestors 'none'">
  <title>Neural Atlas v1 — Independent accessibility review</title>
  <style>
    :root{color-scheme:dark;--bg:#08100f;--panel:#101a18;--line:#30433f;--text:#e8f2ef;--muted:#a7b9b4;--accent:#7ee0c1;--danger:#ff9d92;--focus:#ffd369}
    *{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:15px/1.5 ui-monospace,SFMono-Regular,Menlo,monospace}a{color:var(--accent)}
    .skip{position:absolute;left:1rem;top:-5rem;background:var(--focus);color:#111;padding:.65rem;z-index:5}.skip:focus{top:1rem}
    header{position:sticky;top:0;z-index:3;background:#08100ff2;border-bottom:1px solid var(--line);padding:1rem 4vw;display:flex;gap:1rem;justify-content:space-between;align-items:center}.tag{color:var(--accent);font-weight:700}.state{color:var(--focus)}
    main{width:min(1500px,94vw);margin:2rem auto 5rem}.intro{max-width:80ch}.panel{background:var(--panel);border:1px solid var(--line);padding:1rem;margin:1rem 0}h1{font-size:clamp(1.6rem,4vw,3rem);line-height:1.05}h2{margin-top:0}h3{color:var(--accent)}
    label{display:grid;gap:.3rem;color:var(--muted)}input,select,textarea,button{font:inherit;color:var(--text);background:#08110f;border:1px solid #4b655f;padding:.55rem}textarea{min-height:5rem;resize:vertical}button{cursor:pointer;border-color:var(--accent)}button:hover{background:#18332c}button:focus-visible,a:focus-visible,input:focus-visible,select:focus-visible,textarea:focus-visible{outline:3px solid var(--focus);outline-offset:2px}
    .grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:1rem}.table-wrap{overflow:auto;border:1px solid var(--line)}table{border-collapse:collapse;width:100%;min-width:900px}th,td{border-bottom:1px solid var(--line);padding:.6rem;text-align:left;vertical-align:top}th{position:sticky;top:0;background:#13201d}.route-list{display:grid;gap:.5rem}.route-list div,.attestation span{min-width:0;overflow-wrap:anywhere}.attestation{display:flex;gap:.7rem;align-items:flex-start;color:var(--text)}.attestation input{margin-top:.25rem;flex:0 0 auto}.actions{position:sticky;bottom:0;background:#08100ff2;border-top:1px solid var(--line);padding:1rem 4vw;display:flex;gap:1rem;align-items:center}.status{margin:0;color:var(--muted)}.error{color:var(--danger)}.success{color:var(--accent)}.finding{display:grid;grid-template-columns:1fr 1fr 1fr 1fr 2fr auto;gap:.5rem;margin:.5rem 0}.muted{color:var(--muted)}
    @media(max-width:760px){header{position:static;align-items:flex-start;flex-direction:column}.finding{grid-template-columns:1fr}.actions{position:static;flex-direction:column;align-items:stretch}main{width:94vw}table{min-width:760px}}
    @media(prefers-reduced-motion:reduce){*{scroll-behavior:auto!important}}
  </style>
</head>
<body>
  <a class="skip" href="#review-main">Skip to review form</a>
  <header><span class="tag">NEURAL ATLAS · INDEPENDENT REVIEW</span><span class="state">NOT RUN · VIEW ONLY</span></header>
  <main id="review-main" tabindex="-1">
    <section class="intro" aria-labelledby="title"><p class="muted">Checksum-bound reviewer workbook</p><h1 id="title">Accessibility evidence, recorded without prefilled success.</h1><p>This offline workbook exports one machine-validated receipt. It does not grant access, release authority, or scientific authority.</p></section>
    <section class="panel" aria-labelledby="target-heading"><h2 id="target-heading">Bound protected preview</h2><p><a id="preview-link" target="_blank" rel="noreferrer">Open exact preview</a></p><div id="routes" class="route-list"></div></section>
    <section class="panel" aria-labelledby="identity-heading"><h2 id="identity-heading">Reviewer identity</h2><div class="grid"><label>Reviewer ID<input id="reviewer-id" autocomplete="off"></label><label>Reviewer organization<input id="reviewer-org" autocomplete="organization"></label><label>Completed at<input id="completed-at" type="datetime-local"></label></div><h3>Independence attestations</h3><div id="attestations"></div></section>
    <section class="panel" aria-labelledby="environment-heading"><h2 id="environment-heading">Environment verification</h2><p class="muted">Record exact versions and the aggregate result for every required environment.</p><div class="table-wrap"><table><thead><tr><th>Environment</th><th>Operating system</th><th>Browser</th><th>Assistive technology</th><th>Result</th></tr></thead><tbody id="environment-rows"></tbody></table></div></section>
    <section class="panel" aria-labelledby="scenario-heading"><h2 id="scenario-heading">Scenario matrix</h2><p class="muted">Every failure requires a note. Preserve failures; do not convert them to NOT_RUN.</p><div class="table-wrap"><table><thead><tr><th>Environment</th><th>Scenario</th><th>Result</th><th>Notes</th></tr></thead><tbody id="scenario-rows"></tbody></table></div></section>
    <section class="panel" aria-labelledby="findings-heading"><h2 id="findings-heading">Findings ledger</h2><p class="muted">Critical and serious findings prevent acceptance but remain valid completed evidence.</p><div id="findings"></div><button id="add-finding" type="button">Add finding</button></section>
  </main>
  <div class="actions"><button id="export" type="button">Export completed receipt</button><p id="export-status" class="status" role="status" aria-live="polite">All results begin NOT_RUN.</p></div>
  <script>
    const handoff=__HANDOFF_JSON__;
    const template=__RECEIPT_TEMPLATE_JSON__;
    const statuses=['NOT_RUN','PASS','FAIL'];
    const severities=['CRITICAL','SERIOUS','MODERATE','MINOR'];
    const preview=document.getElementById('preview-link');preview.href=handoff.preview_url;preview.textContent=handoff.preview_url;
    const make=(tag,attrs={},text='')=>{const node=document.createElement(tag);Object.entries(attrs).forEach(([key,value])=>node.setAttribute(key,value));node.textContent=text;return node};
    const select=(values,id,attrs={})=>{const node=make('select',{id,...attrs});values.forEach(value=>node.append(make('option',{value},value)));return node};
    handoff.routes.forEach(route=>{const row=make('div');const link=make('a',{href:route.url,target:'_blank',rel:'noreferrer'},route.route_id+' · '+route.href);row.append(link,make('span',{class:'muted'},' · '+route.body_sha256));document.getElementById('routes').append(row)});
    Object.keys(template.independence_attestations).forEach(key=>{const label=make('label',{class:'attestation'});const input=make('input',{type:'checkbox','data-attestation':key});label.append(input,make('span',{},key));document.getElementById('attestations').append(label)});
    template.environment_results.forEach(row=>{const tr=make('tr',{'data-environment':row.environment_id});const identity=make('td',{},row.environment_id);const os=make('td');os.append(make('span',{},row.operating_system+' '),make('input',{'data-field':'operating_system_version','aria-label':row.environment_id+' operating system version'}));const browser=make('td');browser.append(make('span',{},row.browser+' '),make('input',{'data-field':'browser_version','aria-label':row.environment_id+' browser version'}));const at=make('td');at.append(make('span',{},row.assistive_technology+' '),make('input',{'data-field':'assistive_technology_version','aria-label':row.environment_id+' assistive technology version'}));const result=make('td');result.append(select(statuses,row.environment_id+'-environment-status'));tr.append(identity,os,browser,at,result);document.getElementById('environment-rows').append(tr)});
    template.scenario_results.forEach((row,index)=>{const tr=make('tr',{'data-scenario-index':String(index)});tr.append(make('td',{},row.environment_id),make('td',{},row.scenario_id));const result=make('td');result.append(select(statuses,'scenario-status-'+index));const notes=make('td');notes.append(make('textarea',{id:'scenario-notes-'+index,'aria-label':row.environment_id+' '+row.scenario_id+' notes'}));tr.append(result,notes);document.getElementById('scenario-rows').append(tr)});
    let findingSequence=0;
    function addFinding(){const index=findingSequence++;const row=make('div',{class:'finding','data-finding':String(index)});row.append(make('input',{'data-field':'finding_id',placeholder:'Finding ID','aria-label':'Finding ID'}),select(template.environment_results.map(item=>item.environment_id),'finding-environment-'+index,{'data-field':'environment_id'}),select([...new Set(template.scenario_results.map(item=>item.scenario_id))],'finding-scenario-'+index,{'data-field':'scenario_id'}),select(severities,'finding-severity-'+index,{'data-field':'severity'}),make('input',{'data-field':'disposition',placeholder:'Disposition','aria-label':'Finding disposition'}));const remove=make('button',{type:'button'},'Remove');remove.addEventListener('click',()=>row.remove());row.append(remove);document.getElementById('findings').append(row)}
    document.getElementById('add-finding').addEventListener('click',addFinding);
    const value=id=>document.getElementById(id).value.trim();
    function completeReceipt(){const problems=[];const receipt=structuredClone(template);receipt.status='COMPLETE';receipt.reviewer_id=value('reviewer-id');receipt.reviewer_organization=value('reviewer-org');const completed=value('completed-at');receipt.completed_at=completed?new Date(completed).toISOString():null;if(!receipt.reviewer_id||!receipt.reviewer_organization||!receipt.completed_at)problems.push('Complete reviewer identity and timestamp.');Object.keys(receipt.independence_attestations).forEach(key=>{const checked=document.querySelector('[data-attestation="'+key+'"]')?.checked===true;receipt.independence_attestations[key]=checked;if(!checked)problems.push('All independence attestations are required.')});receipt.environment_results.forEach(row=>{const tr=document.querySelector('[data-environment="'+row.environment_id+'"]');['operating_system_version','browser_version','assistive_technology_version'].forEach(field=>{row[field]=tr.querySelector('[data-field="'+field+'"]').value.trim();if(!row[field])problems.push('Record every environment version.')});row.status=value(row.environment_id+'-environment-status');if(row.status==='NOT_RUN')problems.push('Complete every environment result.')});receipt.scenario_results.forEach((row,index)=>{row.status=value('scenario-status-'+index);row.notes=value('scenario-notes-'+index)||null;if(row.status==='NOT_RUN')problems.push('Complete all 36 scenario results.');if(row.status==='FAIL'&&!row.notes)problems.push('Every failed scenario requires notes.')});receipt.findings=[...document.querySelectorAll('.finding')].map(row=>({finding_id:row.querySelector('[data-field="finding_id"]').value.trim(),environment_id:row.querySelector('[data-field="environment_id"]').value,scenario_id:row.querySelector('[data-field="scenario_id"]').value,severity:row.querySelector('[data-field="severity"]').value,disposition:row.querySelector('[data-field="disposition"]').value.trim()}));if(receipt.findings.some(item=>!item.finding_id||!item.disposition))problems.push('Every finding requires an ID and disposition.');receipt.critical_finding_count=receipt.findings.filter(item=>item.severity==='CRITICAL').length;receipt.serious_finding_count=receipt.findings.filter(item=>item.severity==='SERIOUS').length;receipt.review_complete=problems.length===0;receipt.accepted=receipt.review_complete&&receipt.environment_results.every(row=>row.status==='PASS')&&receipt.scenario_results.every(row=>row.status==='PASS')&&receipt.critical_finding_count===0&&receipt.serious_finding_count===0;return {receipt,problems:[...new Set(problems)]}}
    document.getElementById('export').addEventListener('click',()=>{const {receipt,problems}=completeReceipt();const status=document.getElementById('export-status');if(problems.length){status.className='status error';status.textContent=problems.join(' ');return}const blob=new Blob([JSON.stringify(receipt,null,2)+'\\n'],{type:'application/json'});const url=URL.createObjectURL(blob);const link=make('a',{href:url,download:'independent_accessibility_review_receipt.json'});document.body.append(link);link.click();link.remove();URL.revokeObjectURL(url);status.className='status success';status.textContent=receipt.accepted?'Completed PASS receipt exported.':'Completed negative receipt exported; remediation is required.'});
  </script>
</body>
</html>
"""


def _validation_receipt(
    *,
    report: dict[str, Any],
    brief: str,
    workbook: str,
    bundle_manifest: dict[str, Any],
    hosted_receipt: dict[str, Any],
    receipt_template: dict[str, Any],
    repo_root: Path,
    contract: dict[str, Any],
) -> dict[str, Any]:
    expected_report = build_independent_accessibility_handoff(
        repo_root=repo_root,
        bundle_manifest=bundle_manifest,
        hosted_receipt=hosted_receipt,
        contract=contract,
    )
    valid = (
        report == expected_report
        and brief == render_review_brief(report)
        and workbook
        == render_review_workbook(
            report=report, receipt_template=receipt_template
        )
        and report["ready_for_independent_reviewer"] is True
        and report["review_complete"] is False
        and report["release_authorized"] is False
    )
    return {
        "schema_version": VALIDATION_SCHEMA_VERSION,
        "created_at": CREATED_AT,
        "content_sha256": {
            "bundle_manifest.json": _json_sha256(bundle_manifest),
            "hosted_validation_receipt.json": _json_sha256(hosted_receipt),
            "independent_accessibility_review_receipt.json": _json_sha256(
                receipt_template
            ),
            "independent_review_handoff.json": _json_sha256(report),
            "review_brief.md": _text_sha256(brief),
            "review_workbook.html": _text_sha256(workbook),
        },
        "valid": valid,
        "review_complete": False,
        "release_authorized": False,
        "scientific_claim_ready": False,
    }


def write_independent_accessibility_handoff_package(
    *,
    repo_root: Path,
    bundle_dir: Path,
    hosted_receipt_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    assert_path_outside_repo(output_dir, repo_root)
    if output_dir.exists():
        if not output_dir.is_dir() or any(output_dir.iterdir()):
            raise ValueError("independent review handoff output must be absent or empty")
    bundle_manifest = load_neural_atlas_bundle(
        repo_root=repo_root, bundle_dir=bundle_dir
    )
    hosted_receipt = load_json_object(hosted_receipt_path)
    contract = load_json_object(repo_root / CONTRACT_PATH)
    preregistration = load_json_object(
        repo_root / HOSTED_PREREGISTRATION_CONTRACT_PATH
    )
    receipt_template = build_independent_accessibility_review_template(
        contract=preregistration
    )
    report = build_independent_accessibility_handoff(
        repo_root=repo_root,
        bundle_manifest=bundle_manifest,
        hosted_receipt=hosted_receipt,
        contract=contract,
    )
    brief = render_review_brief(report)
    workbook = render_review_workbook(
        report=report, receipt_template=receipt_template
    )
    validation = _validation_receipt(
        report=report,
        brief=brief,
        workbook=workbook,
        bundle_manifest=bundle_manifest,
        hosted_receipt=hosted_receipt,
        receipt_template=receipt_template,
        repo_root=repo_root,
        contract=contract,
    )
    if validation["valid"] is not True:
        raise ValueError("refuse to write invalid independent review handoff")
    write_json_object(output_dir / "bundle_manifest.json", bundle_manifest)
    write_json_object(
        output_dir / "hosted_validation_receipt.json", hosted_receipt
    )
    write_json_object(
        output_dir / "independent_accessibility_review_receipt.json",
        receipt_template,
    )
    write_json_object(output_dir / "independent_review_handoff.json", report)
    (output_dir / "review_brief.md").write_text(brief)
    (output_dir / "review_workbook.html").write_text(workbook)
    write_json_object(output_dir / "validation.json", validation)
    return report


def load_independent_accessibility_handoff_package(
    *, repo_root: Path, bundle_dir: Path, package_dir: Path
) -> dict[str, Any]:
    if not package_dir.is_dir():
        raise ValueError("independent review handoff package is missing")
    paths = list(package_dir.iterdir())
    if {path.name for path in paths} != set(PACKAGE_FILE_SET):
        raise ValueError("independent review handoff package file set mismatch")
    if any(not path.is_file() or path.is_symlink() for path in paths):
        raise ValueError("independent review handoff contains unsafe paths")
    packaged_bundle_manifest = load_json_object(
        package_dir / "bundle_manifest.json"
    )
    bundle_manifest = load_neural_atlas_bundle(
        repo_root=repo_root, bundle_dir=bundle_dir
    )
    if packaged_bundle_manifest != bundle_manifest:
        raise ValueError("independent review handoff bundle manifest drift")
    hosted_receipt = load_json_object(
        package_dir / "hosted_validation_receipt.json"
    )
    receipt_template = load_json_object(
        package_dir / "independent_accessibility_review_receipt.json"
    )
    report = load_json_object(package_dir / "independent_review_handoff.json")
    brief = (package_dir / "review_brief.md").read_text()
    workbook = (package_dir / "review_workbook.html").read_text()
    validation = load_json_object(package_dir / "validation.json")
    contract = load_json_object(repo_root / CONTRACT_PATH)
    expected = build_independent_accessibility_handoff(
        repo_root=repo_root,
        bundle_manifest=bundle_manifest,
        hosted_receipt=hosted_receipt,
        contract=contract,
    )
    expected_template = build_independent_accessibility_review_template(
        contract=load_json_object(repo_root / HOSTED_PREREGISTRATION_CONTRACT_PATH)
    )
    expected_validation = _validation_receipt(
        report=report,
        brief=brief,
        workbook=workbook,
        bundle_manifest=bundle_manifest,
        hosted_receipt=hosted_receipt,
        receipt_template=receipt_template,
        repo_root=repo_root,
        contract=contract,
    )
    if report != expected:
        raise ValueError("independent review handoff report drift")
    if receipt_template != expected_template:
        raise ValueError("independent review receipt template drift")
    if brief != render_review_brief(report):
        raise ValueError("independent review brief drift")
    if workbook != render_review_workbook(
        report=report, receipt_template=receipt_template
    ):
        raise ValueError("independent review workbook drift")
    if validation != expected_validation or validation.get("valid") is not True:
        raise ValueError("independent review handoff validation drift")
    return report
