from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from neural_geometry.artifact_io import (
    assert_path_outside_repo,
    load_json_object,
    write_json_object,
)

CONTRACT_PATH = Path("protocols/product_contracts/neural_atlas_bundle_v1.json")
CONTRACT_SCHEMA_VERSION = "sno.neural_atlas_bundle_contract.v1"
BUNDLE_SCHEMA_VERSION = "sno.neural_atlas_bundle.v1"
VALIDATION_SCHEMA_VERSION = "sno.neural_atlas_bundle_validation.v1"
EVIDENCE_CLASS = "NEURAL_ATLAS_STATIC_PRODUCT_BUNDLE"
CLAIM_CLASSIFICATION = (
    "static_product_bundle_not_measurement_model_scientific_or_release_evidence"
)
CREATED_AT = "2026-08-07T00:00:00Z"
SURFACE_IDS = (
    "evidence_cockpit",
    "frame_shadow",
    "atlas_tomology",
    "reconstruction_playback",
)
SURFACE_FILES = {
    "evidence_cockpit": "evidence_cockpit.html",
    "frame_shadow": "frame_shadow.html",
    "atlas_tomology": "atlas_tomology.html",
    "reconstruction_playback": "reconstruction_playback.html",
}
DEFAULT_ROUTE_BY_SURFACE = {
    "evidence_cockpit": "evidence",
    "frame_shadow": "frames",
    "atlas_tomology": "atlas",
    "reconstruction_playback": "reconstruction",
}
SWITCHABLE_ROUTES_BY_SURFACE = {
    "frame_shadow": ("frames", "shadows"),
    "atlas_tomology": ("atlas", "tomology"),
}
PACKAGE_FILE_SET = (
    "atlas_tomology.html",
    "evidence_cockpit.html",
    "frame_shadow.html",
    "index.html",
    "manifest.json",
    "reconstruction_playback.html",
    "validation.json",
)
DIGEST_RE = re.compile(r"^[0-9a-f]{64}$")
EXTERNAL_RESOURCE_RE = re.compile(
    r"(?:src|href)\s*=\s*[\"'](?:https?:)?//|url\(\s*[\"']?(?:https?:)?//",
    re.IGNORECASE,
)


def _string_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, str) and item]


def _dict_list(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, dict)]


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _json_bytes(value: dict[str, Any]) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True) + "\n").encode("utf-8")


def validate_neural_atlas_bundle_contract(contract: dict[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    if contract.get("schema_version") != CONTRACT_SCHEMA_VERSION:
        errors.append("contract_schema_version_mismatch")
    if contract.get("bundle_schema_version") != BUNDLE_SCHEMA_VERSION:
        errors.append("bundle_schema_version_mismatch")
    if contract.get("evidence_class") != EVIDENCE_CLASS:
        errors.append("evidence_class_mismatch")
    if contract.get("claim_classification") != CLAIM_CLASSIFICATION:
        errors.append("claim_classification_mismatch")
    if contract.get("scientific_claim_ready") is not False:
        errors.append("scientific_claim_authority_must_be_false")
    if contract.get("authority_state") != "VIEW_ONLY":
        errors.append("authority_state_must_be_view_only")
    if contract.get("raw_payloads_included") is not False:
        errors.append("raw_payloads_must_be_excluded")
    if contract.get("browser_network_access") is not False:
        errors.append("browser_network_access_must_be_false")
    if tuple(_string_list(contract.get("package_file_set"))) != PACKAGE_FILE_SET:
        errors.append("package_file_set_mismatch")
    if contract.get("accessibility_requirements") != {
        "document_language": "en",
        "main_landmark_id": "neural-atlas-main",
        "main_landmark_programmatically_focusable": True,
        "navigation_accessible_name": "Neural Atlas bundle navigation",
        "reduced_motion_policy": True,
        "responsive_viewports": [390, 1024, 1280],
        "route_status_live_region": True,
        "skip_link": True,
        "visible_focus_indicator": True,
    }:
        errors.append("accessibility_requirements_invalid")
    if contract.get("platform_shell_requirements") != {
        "collapsed_mode_rail_width_px": 56,
        "context_bar": True,
        "evidence_posture_rail": True,
        "expanded_mode_rail_width_px": 224,
        "lens_controls_authority": "VIEW_ONLY_PRESENTATIONAL_FILTER",
        "observer_lattice_claim_label": (
            "INTERFACE_ROUTE_TOPOLOGY_NOT_MEASURED_NEURAL_GEOMETRY"
        ),
        "observer_lattice_text_equivalent": True,
        "responsive_bottom_dock_viewport_px": 800,
    }:
        errors.append("platform_shell_requirements_invalid")

    routes = _dict_list(contract.get("required_routes"))
    expected_screens = (
        "Overview",
        "Frames",
        "Atlas",
        "Shadows",
        "Tomology",
        "Reconstruction",
        "Evidence",
    )
    if (
        len(routes) != 7
        or tuple(str(route.get("screen")) for route in routes) != expected_screens
        or len({route.get("route_id") for route in routes}) != 7
        or len({route.get("href") for route in routes}) != 7
    ):
        errors.append("required_routes_invalid")
    else:
        allowed_surfaces = set(SURFACE_IDS) | {"bundle_shell"}
        if any(route.get("surface_id") not in allowed_surfaces for route in routes):
            errors.append("route_surface_invalid")
        if any(
            not isinstance(route.get("href"), str)
            or "://" in str(route.get("href"))
            or str(route.get("href")).startswith("/")
            for route in routes
        ):
            errors.append("route_href_invalid")

    snapshots = contract.get("source_snapshot_sha256")
    if not isinstance(snapshots, dict) or set(snapshots) != set(SURFACE_IDS):
        errors.append("source_snapshot_set_invalid")
    elif any(
        not isinstance(value, str) or not DIGEST_RE.fullmatch(value)
        for value in snapshots.values()
    ):
        errors.append("source_snapshot_digest_invalid")

    budgets = contract.get("performance_budgets")
    if not isinstance(budgets, dict) or any(
        not isinstance(budgets.get(key), int) or budgets[key] <= 0
        for key in (
            "maximum_shell_html_bytes",
            "maximum_surface_overhead_bytes",
            "maximum_total_bundle_html_bytes",
        )
    ):
        errors.append("performance_budget_invalid")
    return {"valid": not errors, "errors": sorted(errors)}


ROUTE_ICONS = {
    "overview": '<path d="M4 4h6v6H4zM14 4h6v6h-6zM4 14h6v6H4zM14 14h6v6h-6z"/>',
    "frames": '<path d="M4 5h7v14H4zM13 5h7v14h-7zM7.5 9v6M16.5 9v6"/>',
    "atlas": '<circle cx="12" cy="12" r="8"/><path d="M4 12h16M12 4c3 3 3 13 0 16M12 4c-3 3-3 13 0 16"/>',
    "shadows": '<circle cx="9" cy="9" r="4"/><path d="M12 12l7 7M15 15h4v4"/>',
    "tomology": '<path d="M4 7h16M4 12h16M4 17h16M8 4v16M16 4v16"/>',
    "reconstruction": '<path d="M5 17l4-5 3 2 4-7 3 3M5 20h14M5 4v16"/>',
    "evidence": '<path d="M6 3h9l4 4v14H6zM15 3v5h4M9 12h7M9 16h7"/>',
}


def _route_icon(route_id: str) -> str:
    return (
        '<svg class="bundle-route-icon" viewBox="0 0 24 24" aria-hidden="true" '
        'fill="none" stroke="currentColor" stroke-width="1.5" '
        'stroke-linecap="round" stroke-linejoin="round">'
        + ROUTE_ICONS[route_id]
        + "</svg>"
    )


def _bundle_navigation(routes: list[dict[str, Any]], *, active_route: str) -> str:
    active_screen = next(
        str(route["screen"])
        for route in routes
        if route.get("route_id") == active_route
    )
    links = "".join(
        '<a class="bundle-mode-link" data-bundle-route="{route_id}" '
        'href="{href}"{current}>{icon}<span class="bundle-nav-label">'
        '{screen}</span><span class="bundle-nav-index">{index:02d}</span></a>'.format(
            route_id=route["route_id"],
            href=route["href"],
            screen=route["screen"],
            icon=_route_icon(str(route["route_id"])),
            index=index,
            current=' aria-current="page"' if route["route_id"] == active_route else "",
        )
        for index, route in enumerate(routes, start=1)
    )
    return (
        '<a class="bundle-skip-link" href="#neural-atlas-main" '
        'onclick="document.querySelector(\'main\').focus()">'
        "Skip to main content</a>"
        '<div class="neural-atlas-platform-shell" data-neural-atlas-bundle="v1">'
        '<div class="bundle-mode-rail">'
        '<a class="bundle-home" href="index.html" aria-label="Neural Atlas overview">'
        '<svg viewBox="0 0 32 32" aria-hidden="true"><circle cx="16" cy="16" r="4"/>'
        '<circle cx="16" cy="16" r="10"/><path d="M16 2v4M16 26v4M2 16h4M26 16h4"/></svg>'
        '<span><b>HORIZON</b><small>NEURAL ATLAS</small></span></a>'
        f'<nav aria-label="Neural Atlas bundle navigation">{links}</nav>'
        '<div class="bundle-rail-state"><i></i><span>STATIC SYSTEM</span></div></div>'
        '<div class="bundle-context-bar" role="banner">'
        '<div class="bundle-context-origin"><span>NEURAL ATLAS</span>'
        f'<strong id="neural-atlas-context-screen">{active_screen}</strong></div>'
        '<div class="bundle-scope"><span>WORKSPACE</span><strong>HORIZON GEOMETRY LAB</strong></div>'
        '<div class="bundle-scope"><span>ARTIFACT</span><strong>STATIC v1</strong></div>'
        '<div class="bundle-scope"><span>OBSERVER</span><strong>DECLARED FRAMES</strong></div>'
        '<div class="bundle-scope"><span>SPLIT</span><strong>CONTRACT_ONLY</strong></div>'
        '<div class="bundle-context-authority"><i></i><span>AUTHORITY</span><strong>VIEW_ONLY</strong></div>'
        "</div></div>"
        '<p class="bundle-route-status" id="neural-atlas-route-status" '
        f'role="status" aria-live="polite" aria-atomic="true">Current view: {active_screen}</p>'
    )


def _bundle_style() -> str:
    return """<style id="neural-atlas-bundle-style">
.bundle-skip-link{position:fixed;top:7px;left:66px;z-index:2147483647;padding:9px 12px;border:2px solid #3a80ff;background:#050a10;color:#f4f8ff;font:700 11px/1.2 ui-monospace,SFMono-Regular,Menlo,monospace;transform:translateY(-160%);transition:transform .12s ease}.bundle-skip-link:focus-visible{transform:translateY(0);outline:2px solid #fff;outline-offset:2px}.bundle-route-status{position:absolute!important;width:1px!important;height:1px!important;padding:0!important;margin:-1px!important;overflow:hidden!important;clip:rect(0,0,0,0)!important;white-space:nowrap!important;border:0!important}body{padding:42px 0 0 56px!important}.neural-atlas-platform-shell{--bundle-bg:#050a10;--bundle-panel:#08111e;--bundle-panel2:#0c1826;--bundle-line:#173456;--bundle-text:#cfe0f5;--bundle-muted:#718daf;--bundle-blue:#3a80ff;--bundle-amber:#f0920c;--bundle-green:#35d39a;position:relative;z-index:2147483000;color:var(--bundle-text);font:10px/1.2 ui-monospace,SFMono-Regular,Menlo,monospace}.neural-atlas-platform-shell *{box-sizing:border-box}.neural-atlas-platform-shell a{color:inherit;text-decoration:none}.bundle-mode-rail{position:fixed!important;z-index:2147483002;inset:0 auto 0 0;width:56px!important;padding:0!important;border:0!important;border-right:1px solid var(--bundle-line)!important;background:rgba(5,10,16,.985)!important;overflow:hidden;transition:width .18s ease,box-shadow .18s ease}.bundle-mode-rail:hover,.bundle-mode-rail:focus-within{width:224px!important;box-shadow:18px 0 48px rgba(0,0,0,.42)}.bundle-home{height:56px;display:flex;align-items:center;gap:12px;padding:0 16px;border-bottom:1px solid var(--bundle-line);white-space:nowrap}.bundle-home>svg{width:24px;min-width:24px;fill:none;stroke:var(--bundle-blue);stroke-width:1.25}.bundle-home span{display:grid;gap:2px;opacity:0;transform:translateX(-4px);transition:.16s ease}.bundle-mode-rail:hover .bundle-home span,.bundle-mode-rail:focus-within .bundle-home span{opacity:1;transform:none}.bundle-home b{font:750 10px/1 ui-sans-serif,system-ui,sans-serif;letter-spacing:.18em}.bundle-home small{color:var(--bundle-muted);font:650 8px/1 ui-monospace,monospace;letter-spacing:.12em}.bundle-mode-rail nav{display:grid!important;gap:2px!important;margin:11px 7px!important;min-width:0!important}.bundle-mode-link{width:42px!important;height:42px;display:grid!important;grid-template-columns:42px 1fr auto;align-items:center;padding:0!important;border:1px solid transparent!important;color:var(--bundle-muted)!important;white-space:nowrap;position:relative}.bundle-mode-rail:hover .bundle-mode-link,.bundle-mode-rail:focus-within .bundle-mode-link{width:208px!important}.bundle-mode-link:before{content:"";position:absolute;left:-8px;top:7px;bottom:7px;width:2px;background:transparent}.bundle-mode-link:hover,.bundle-mode-link[aria-current=page]{border-color:#183657!important;background:#0c1928!important;color:var(--bundle-text)!important}.bundle-mode-link[aria-current=page]:before{background:var(--bundle-blue);box-shadow:0 0 12px var(--bundle-blue)}.bundle-route-icon{width:18px;height:18px;margin-left:11px;overflow:visible}.bundle-nav-label{opacity:0;transform:translateX(-4px);transition:.16s ease;font-weight:700;letter-spacing:.03em}.bundle-nav-index{padding-right:10px;opacity:0;color:#4f6682;font-size:8px}.bundle-mode-rail:hover .bundle-nav-label,.bundle-mode-rail:hover .bundle-nav-index,.bundle-mode-rail:focus-within .bundle-nav-label,.bundle-mode-rail:focus-within .bundle-nav-index{opacity:1;transform:none}.bundle-rail-state{position:absolute;left:0;right:0;bottom:0;height:42px;display:flex;gap:15px;align-items:center;padding:0 21px;border-top:1px solid var(--bundle-line);color:var(--bundle-muted);white-space:nowrap}.bundle-rail-state i,.bundle-context-authority i{width:6px;height:6px;min-width:6px;border-radius:50%;background:var(--bundle-green);box-shadow:0 0 10px rgba(53,211,154,.7)}.bundle-rail-state span{opacity:0}.bundle-mode-rail:hover .bundle-rail-state span,.bundle-mode-rail:focus-within .bundle-rail-state span{opacity:1}.bundle-context-bar{position:fixed!important;z-index:2147483001;top:0;right:0;left:56px;height:42px;display:grid!important;grid-template-columns:minmax(145px,1fr) repeat(4,minmax(108px,auto)) auto;align-items:stretch;padding:0!important;border:0!important;border-bottom:1px solid var(--bundle-line)!important;background:rgba(5,10,16,.96)!important;backdrop-filter:blur(12px)}.bundle-context-origin,.bundle-scope,.bundle-context-authority{min-width:0;display:flex;align-items:center;gap:8px;padding:0 12px;border-right:1px solid #10263f}.bundle-context-origin span,.bundle-scope span,.bundle-context-authority span{color:#5d7695;font-size:7px;letter-spacing:.12em}.bundle-context-origin strong,.bundle-scope strong,.bundle-context-authority strong{overflow:hidden;text-overflow:ellipsis;white-space:nowrap;font-size:8px;letter-spacing:.06em}.bundle-context-origin span{color:var(--bundle-blue)}.bundle-context-authority{border-right:0;color:var(--bundle-amber)}.neural-atlas-platform-shell a:focus-visible,.route-card:focus-visible,.instrument-link:focus-visible,.lattice-node:focus-visible{outline:2px solid #74a9ff!important;outline-offset:2px!important}#neural-atlas-main:focus{outline:none}@media(max-width:1180px){.bundle-context-bar{grid-template-columns:minmax(150px,1fr) repeat(2,minmax(104px,auto)) auto}.bundle-scope:nth-of-type(3),.bundle-scope:nth-of-type(4){display:none}}@media(max-width:800px){html,body{max-width:100%;min-width:0!important;overflow-x:hidden}body{padding:42px 0 60px!important}.bundle-skip-link{left:8px}.bundle-mode-rail,.bundle-mode-rail:hover,.bundle-mode-rail:focus-within{inset:auto 0 0 0!important;width:100%!important;height:58px!important;overflow-x:auto;overflow-y:hidden;box-shadow:0 -14px 40px rgba(0,0,0,.35)}.bundle-home,.bundle-rail-state{display:none}.bundle-mode-rail nav{height:58px;display:grid!important;grid-template-columns:repeat(7,minmax(54px,1fr));gap:0!important;margin:0!important}.bundle-mode-link{width:auto!important;height:58px;display:grid!important;grid-template-columns:1fr!important;place-items:center;padding:0!important;border:0!important;border-right:1px solid #10263f!important}.bundle-mode-link:before{left:10px;right:10px;top:auto;bottom:0;width:auto;height:2px}.bundle-route-icon{margin:0;width:19px;height:19px}.bundle-nav-label,.bundle-nav-index{display:none}.bundle-context-bar{left:0;grid-template-columns:minmax(145px,1fr) auto}.bundle-scope{display:none!important}.bundle-context-origin,.bundle-context-authority{padding:0 10px}.app-grid,.shell{display:block!important;min-height:0!important}.app-grid>.sidebar,.shell>.sidebar,.shell>aside:first-child{display:none!important}.app-grid>main,.shell>main,main{width:100%;max-width:100%;padding:12px!important}.app-grid>.inspector,.shell>.inspector,.inspector{width:100%;max-width:100%;border:0!important;border-top:1px solid var(--line,#233840)!important;padding:14px!important}.context-bar{grid-template-columns:minmax(0,1fr)!important;gap:10px!important}.context,.context-bar,.context-state,.instrument-title,.instrument-head,.instrument-header,.case-head,.panel>header,.panel-head,.section-head{align-items:flex-start!important;flex-wrap:wrap!important}.hero,.routes,.boundary,.state-deck,.ledger-grid,.profiles,.pattern-grid,.frame-pair,.selector-bar,.metric-grid,.coverage-grid,.patch-counts,.atlas-telemetry,.atlas-telemetry dl{grid-template-columns:minmax(0,1fr)!important}.boundary div{border-right:0!important;border-bottom:1px solid var(--line,#233840)}.boundary div:last-child{border-bottom:0}.atlas-stage{min-height:420px!important}.table-wrap,details,.panel-body,.comparison-grid,.shadow-grid,.topology-grid,.matrix-head,.matrix-row{width:100%;max-width:100%;overflow-x:auto}.comparison-grid{grid-template-columns:110px minmax(180px,1fr) minmax(180px,1fr)!important}.shadow-grid,.topology-grid{grid-template-columns:120px repeat(var(--frame-count),minmax(140px,1fr))!important}.matrix-head,.matrix-row{grid-template-columns:130px repeat(3,minmax(110px,1fr))!important}.contribution-row,.transition-row,.registry-row,.candidate-row,.playback-strip,.compare-row{grid-template-columns:minmax(0,1fr)!important}.candidate-row>*,.playback-strip>*,.contribution-row>*,.transition-row>*,.registry-row>*{min-width:0;max-width:100%}.playback-strip{gap:10px!important}.playback-strip em{display:none}select{width:100%;min-width:0!important}.status-rail,footer{max-width:100%;flex-wrap:wrap}.status-rail span,footer span{min-width:0;overflow-wrap:anywhere}svg{max-width:100%;height:auto}pre,code,dd{overflow-wrap:anywhere;word-break:break-word}}@media print{body{padding:0!important}.neural-atlas-platform-shell,.bundle-skip-link,.bundle-route-status{display:none!important}}@media(prefers-reduced-motion:reduce){.bundle-skip-link,.bundle-mode-rail,.bundle-home span,.bundle-nav-label{transition:none!important}.neural-atlas-platform-shell *{scroll-behavior:auto!important;animation:none!important;transition-duration:.001ms!important}}
@media(max-width:800px){.bundle-mode-rail:hover .bundle-mode-link,.bundle-mode-rail:focus-within .bundle-mode-link{width:auto!important}}
</style>"""


def _bundle_route_script(surface_id: str, routes: list[dict[str, Any]]) -> str:
    targets = SWITCHABLE_ROUTES_BY_SURFACE.get(surface_id, ())
    target_json = json.dumps(targets, separators=(",", ":"))
    labels_json = json.dumps(
        {str(route["route_id"]): str(route["screen"]) for route in routes},
        separators=(",", ":"),
    )
    fallback_json = json.dumps(DEFAULT_ROUTE_BY_SURFACE[surface_id])
    return f"""<script id="neural-atlas-bundle-routing">(()=>{{const allowed={target_json};const labels={labels_json};const fallback={fallback_json};const activate=()=>{{const requested=location.hash.slice(1);const route=labels[requested]?requested:fallback;document.querySelectorAll('[data-bundle-route]').forEach(link=>{{const active=link.dataset.bundleRoute===route;if(active)link.setAttribute('aria-current','page');else link.removeAttribute('aria-current')}});if(allowed.includes(route)){{const control=document.querySelector(`[data-instrument="${{route}}"]`);if(control)control.click()}}if(route==='evidence'){{const evidence=document.querySelector('aside[aria-live="polite"],.inspector[aria-live="polite"]');if(evidence)evidence.scrollIntoView({{block:'start'}})}}const status=document.getElementById('neural-atlas-route-status');if(status)status.textContent=`Current view: ${{labels[route]}}`;const contextScreen=document.getElementById('neural-atlas-context-screen');if(contextScreen)contextScreen.textContent=labels[route];const main=document.getElementById('neural-atlas-main');if(main)main.dataset.bundleScreen=route;document.title=`${{labels[route]}} — Neural Atlas v1`}};addEventListener('hashchange',activate);activate()}})();</script>"""


def _bind_main_landmark(content: str) -> str:
    main_match = re.search(r"<main(?:\s[^>]*)?>", content, re.IGNORECASE)
    if not main_match:
        raise ValueError("surface main landmark missing")
    opening = main_match.group(0)
    if re.search(r"\bid\s*=", opening, re.IGNORECASE) and (
        'id="neural-atlas-main"' not in opening
    ):
        raise ValueError("surface main landmark already has an incompatible id")
    if 'id="neural-atlas-main"' not in opening:
        opening = opening[:-1] + ' id="neural-atlas-main">'
    if not re.search(r"\btabindex\s*=", opening, re.IGNORECASE):
        opening = opening[:-1] + ' tabindex="-1">'
    return content[: main_match.start()] + opening + content[main_match.end() :]


def wrap_surface_for_bundle(
    html: str,
    *,
    surface_id: str,
    routes: list[dict[str, Any]],
) -> str:
    if surface_id not in SURFACE_IDS:
        raise ValueError(f"unknown Neural Atlas surface: {surface_id}")
    if "data-neural-atlas-bundle=" in html:
        raise ValueError("surface already contains bundle navigation")
    active_route = DEFAULT_ROUTE_BY_SURFACE[surface_id]
    content = html.replace("</head>", _bundle_style() + "</head>", 1)
    content = _bind_main_landmark(content)
    for route_id in SWITCHABLE_ROUTES_BY_SURFACE.get(surface_id, ()):
        marker = f'data-instrument="{route_id}"'
        content = content.replace(
            marker,
            f'{marker} onclick="location.hash=\'{route_id}\'"',
            1,
        )
    body_match = re.search(r"<body(?:\s[^>]*)?>", content, re.IGNORECASE)
    if not body_match:
        raise ValueError("surface body element missing")
    insert_at = body_match.end()
    content = (
        content[:insert_at]
        + _bundle_navigation(routes, active_route=active_route)
        + content[insert_at:]
    )
    body_close = content.lower().rfind("</body>")
    if body_close < 0:
        raise ValueError("surface closing body element missing")
    return (
        content[:body_close]
        + _bundle_route_script(surface_id, routes)
        + content[body_close:]
    )


def render_neural_atlas_bundle_index(contract: dict[str, Any]) -> str:
    routes = _dict_list(contract.get("required_routes"))
    route_by_id = {str(route["route_id"]): route for route in routes}
    route_cards = "".join(
        f'''<a class="instrument-link" data-screen="{route["screen"]}" href="{route["href"]}"><span>{index:02d}</span>{_route_icon(str(route["route_id"]))}<div><strong>{route["screen"]}</strong><small>{route["surface_id"].replace("_", " ")}</small></div><b>↗</b></a>'''
        for index, route in enumerate(routes, start=1)
    )
    node_specs = (
        ("overview", 331, 244, "core-route evidence-route workflow-route"),
        ("frames", 331, 34, "evidence-route"),
        ("atlas", 596, 135, "workflow-route"),
        ("tomology", 621, 375, "workflow-route"),
        ("evidence", 331, 484, "evidence-route"),
        ("reconstruction", 38, 375, "evidence-route workflow-route"),
        ("shadows", 63, 135, "evidence-route"),
    )
    node_subtitles = {
        "overview": "ROUTE ORCHESTRATION",
        "frames": "OBSERVER COMPARISON",
        "atlas": "FAMILY × LAYER",
        "shadows": "PATTERN REGISTRY",
        "tomology": "TRANSITION SLICES",
        "reconstruction": "PLAYBACK ONLY",
        "evidence": "PROVENANCE + LIMITS",
    }
    lattice_nodes = "".join(
        f'''<a class="lattice-node {classes}" data-lattice-route="{route_id}" href="{route_by_id[route_id]["href"]}" transform="translate({x} {y})"><rect width="158" height="72" rx="2"/><circle cx="18" cy="18" r="3"/><text class="lattice-index" x="32" y="21">{index:02d}</text><text class="lattice-name" x="16" y="44">{route_by_id[route_id]["screen"].upper()}</text><text class="lattice-subtitle" x="16" y="59">{node_subtitles[route_id]}</text></a>'''
        for index, (route_id, x, y, classes) in enumerate(node_specs, start=1)
    )
    equivalent_rows = "".join(
        f'''<tr><td>{index:02d}</td><th scope="row"><a href="{route["href"]}">{route["screen"]}</a></th><td>{node_subtitles[str(route["route_id"])].replace(" × ", " by ").title()}</td><td>{route["surface_id"].replace("_", " ")}</td></tr>'''
        for index, route in enumerate(routes, start=1)
    )
    navigation = _bundle_navigation(routes, active_route="overview")
    return f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; img-src data:; base-uri 'none'; form-action 'none'"><title>Neural Atlas v1 — Static workspace</title>
<style>:root{{--atlas-bg:#050a10;--atlas-panel:#08111e;--atlas-panel2:#0c1826;--atlas-panel3:#101f30;--atlas-line:#173456;--atlas-line2:#24507d;--atlas-text:#cfe0f5;--atlas-muted:#718daf;--atlas-blue:#3a80ff;--atlas-cyan:#4cc9ff;--atlas-amber:#f0920c;--atlas-green:#35d39a;--atlas-red:#f06464;--atlas-mono:ui-monospace,SFMono-Regular,Menlo,monospace;--atlas-sans:Inter,Manrope,ui-sans-serif,system-ui,sans-serif}}*{{box-sizing:border-box}}body{{margin:0;background:var(--atlas-bg);color:var(--atlas-text);font:13px/1.45 var(--atlas-sans)}}body:before{{content:"";position:fixed;inset:42px 0 0 56px;pointer-events:none;background:linear-gradient(rgba(58,128,255,.035) 1px,transparent 1px),linear-gradient(90deg,rgba(58,128,255,.035) 1px,transparent 1px);background-size:32px 32px;mask-image:linear-gradient(to bottom,black,transparent 88%)}}.atlas-overview{{position:relative;width:100%;max-width:1600px;margin:0 auto;padding:24px 28px 48px}}.overview-kicker,.panel-kicker,.workbench-version,.lattice-claim,.lens-control button,.lattice-status,.evidence-posture,.instrument-link span,.instrument-link small,.instrument-link b,.boundary-ledger dt,.boundary-ledger dd,.atlas-footer,.lattice-equivalent{{font-family:var(--atlas-mono)}}.overview-head{{display:grid;grid-template-columns:minmax(0,1fr) auto;align-items:end;gap:24px;margin-bottom:18px}}.overview-kicker,.panel-kicker{{display:inline-flex;align-items:center;gap:8px;color:var(--atlas-blue);font-size:8px;font-weight:750;letter-spacing:.15em;text-transform:uppercase}}.overview-kicker:before,.panel-kicker:before{{content:"";width:18px;height:1px;background:currentColor}}h1{{margin:7px 0 4px;font-size:clamp(25px,3vw,39px);line-height:1;letter-spacing:-.035em}}.overview-head p{{max-width:760px;margin:0;color:var(--atlas-muted)}}.workbench-version{{display:grid;grid-template-columns:auto auto;gap:6px 14px;padding:11px 13px;border:1px solid var(--atlas-line);background:rgba(8,17,30,.75);font-size:8px}}.workbench-version span{{color:var(--atlas-muted)}}.workbench-version strong{{color:var(--atlas-amber)}}.atlas-command-grid{{display:grid;grid-template-columns:minmax(0,1fr) 258px;border:1px solid var(--atlas-line);background:rgba(8,17,30,.88);box-shadow:0 24px 80px rgba(0,0,0,.28)}}.lattice-panel{{min-width:0;border-right:1px solid var(--atlas-line)}}.lattice-toolbar{{min-height:58px;display:flex;justify-content:space-between;align-items:center;gap:18px;padding:11px 14px;border-bottom:1px solid var(--atlas-line)}}.lattice-toolbar h2,.posture-head h2,.instrument-head h2{{margin:3px 0 0;font-size:14px;letter-spacing:.01em}}.lens-control{{display:flex;gap:3px;padding:3px;border:1px solid var(--atlas-line);background:#050b13}}.lens-control button{{min-height:29px;padding:0 10px;border:1px solid transparent;background:transparent;color:var(--atlas-muted);font-size:8px;cursor:pointer}}.lens-control button:hover,.lens-control button[aria-pressed=true]{{color:var(--atlas-text);border-color:var(--atlas-line2);background:var(--atlas-panel3)}}.lattice-stage{{position:relative;min-height:570px;overflow:hidden;background:radial-gradient(circle at 50% 50%,rgba(58,128,255,.13),transparent 33%),linear-gradient(135deg,rgba(76,201,255,.02),transparent 50%)}}.lattice-stage:before,.lattice-stage:after{{content:"";position:absolute;pointer-events:none;border:1px solid rgba(58,128,255,.12);border-radius:50%;left:50%;top:50%;transform:translate(-50%,-50%)}}.lattice-stage:before{{width:54%;aspect-ratio:1}}.lattice-stage:after{{width:88%;aspect-ratio:1}}.lattice-claim{{position:absolute;z-index:2;top:14px;left:14px;display:flex;align-items:center;gap:8px;padding:6px 8px;border:1px solid #604818;background:rgba(30,22,7,.86);color:var(--atlas-amber);font-size:7px;letter-spacing:.08em}}.lattice-claim i{{width:5px;height:5px;background:currentColor}}.lattice-canvas{{position:relative;z-index:1;display:block;width:100%;height:auto;min-height:570px}}.lattice-ring{{fill:none;stroke:rgba(58,128,255,.17);stroke-width:1}}.lattice-ring.dashed{{stroke-dasharray:2 8}}.lattice-axis{{stroke:rgba(58,128,255,.14);stroke-width:1;stroke-dasharray:2 6}}.lattice-connection{{fill:none;stroke:#24507d;stroke-width:1.3;vector-effect:non-scaling-stroke}}.lattice-connection.semantic{{stroke:var(--atlas-cyan);stroke-dasharray:4 9;opacity:.58}}.lattice-pulse{{fill:var(--atlas-blue);filter:url(#lattice-glow);animation:latticePulse 3.2s ease-in-out infinite;transform-origin:center}}.lattice-node{{color:var(--atlas-text);transition:opacity .2s ease,filter .2s ease}}.lattice-node rect{{fill:rgba(8,17,30,.94);stroke:#244a72;stroke-width:1;vector-effect:non-scaling-stroke}}.lattice-node circle{{fill:var(--atlas-blue);filter:url(#lattice-glow)}}.lattice-node text{{pointer-events:none}}.lattice-index{{fill:#5f7b9e;font:700 8px var(--atlas-mono)}}.lattice-name{{fill:var(--atlas-text);font:750 12px var(--atlas-sans);letter-spacing:.04em}}.lattice-subtitle{{fill:#6682a5;font:650 7px var(--atlas-mono);letter-spacing:.08em}}.lattice-node:hover rect,.lattice-node:focus rect{{stroke:var(--atlas-cyan);fill:#0d1d2e;filter:url(#lattice-glow)}}.lattice-node:hover .lattice-name,.lattice-node:focus .lattice-name{{fill:#fff}}.lattice-node.core-route rect{{stroke:var(--atlas-blue);fill:#0d2036}}.lattice-stage[data-lens=evidence] .lattice-node:not(.evidence-route),.lattice-stage[data-lens=workflow] .lattice-node:not(.workflow-route):not(.core-route){{opacity:.2}}.lattice-stage[data-lens=evidence] .lattice-node.evidence-route rect{{stroke:var(--atlas-amber)}}.lattice-stage[data-lens=workflow] .lattice-node.workflow-route rect{{stroke:var(--atlas-cyan)}}.lattice-stage[data-lens=evidence] .lattice-connection:not(.semantic){{opacity:.17}}.lattice-stage[data-lens=workflow] .lattice-connection.semantic{{opacity:.12}}.lattice-status{{position:absolute;z-index:2;left:14px;bottom:12px;padding:6px 8px;background:rgba(5,10,16,.82);border-left:2px solid var(--atlas-blue);color:var(--atlas-muted);font-size:8px}}.lattice-equivalent{{margin:0;border-top:1px solid var(--atlas-line);background:#07101b;font-size:9px}}.lattice-equivalent summary{{padding:10px 14px;cursor:pointer;color:var(--atlas-muted)}}.lattice-equivalent table{{width:100%;border-collapse:collapse}}.lattice-equivalent th,.lattice-equivalent td{{padding:8px 12px;border-top:1px solid var(--atlas-line);text-align:left}}.lattice-equivalent th{{font-weight:700}}.lattice-equivalent a{{color:var(--atlas-cyan)}}.evidence-posture{{min-width:0;background:rgba(5,10,16,.76)}}.posture-head{{padding:14px;border-bottom:1px solid var(--atlas-line)}}.posture-head p{{margin:5px 0 0;color:var(--atlas-muted);font-size:9px}}.posture-stack{{display:grid}}.posture-state{{position:relative;padding:14px;border-bottom:1px solid var(--atlas-line)}}.posture-state:before{{content:"";position:absolute;left:0;top:13px;bottom:13px;width:2px;background:var(--atlas-green)}}.posture-state.guard:before{{background:var(--atlas-amber)}}.posture-state span,.posture-state strong,.posture-state small{{display:block}}.posture-state span{{color:var(--atlas-muted);font-size:7px;letter-spacing:.11em}}.posture-state strong{{margin:5px 0 3px;font-size:10px;letter-spacing:.03em}}.posture-state small{{color:#6682a5;font-size:8px;line-height:1.5}}.review-reset{{margin:14px;padding:12px;border:1px solid #604818;background:#181307;color:#d6a554;font-size:8px;line-height:1.55}}.review-reset strong{{display:block;margin-bottom:4px;color:var(--atlas-amber);letter-spacing:.08em}}.authority-note{{margin:14px;padding-top:12px;border-top:1px solid var(--atlas-line);color:var(--atlas-muted);font-size:8px;line-height:1.6}}.authority-note strong{{color:var(--atlas-text)}}.instrument-section{{margin-top:18px;border:1px solid var(--atlas-line);background:rgba(8,17,30,.78)}}.instrument-head{{display:flex;justify-content:space-between;align-items:end;gap:20px;padding:12px 14px;border-bottom:1px solid var(--atlas-line)}}.instrument-head p{{margin:0;color:var(--atlas-muted);font:8px var(--atlas-mono)}}.instrument-dock{{display:grid;grid-template-columns:repeat(7,minmax(112px,1fr))}}.instrument-link{{position:relative;min-width:0;min-height:86px;display:grid;grid-template-columns:20px 1fr;grid-template-rows:20px 1fr;gap:8px;padding:11px;border-right:1px solid var(--atlas-line);color:var(--atlas-text);text-decoration:none}}.instrument-link:last-child{{border-right:0}}.instrument-link>span{{color:#547091;font-size:7px}}.instrument-link .bundle-route-icon{{width:15px;height:15px;margin:0;color:var(--atlas-blue);justify-self:end}}.instrument-link div{{grid-column:1/-1;min-width:0}}.instrument-link strong,.instrument-link small{{display:block}}.instrument-link strong{{font-size:10px}}.instrument-link small{{margin-top:3px;color:var(--atlas-muted);font-size:7px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}}.instrument-link b{{position:absolute;right:9px;bottom:7px;color:#55769e;font-size:9px}}.instrument-link:hover{{background:#0d1d2e;box-shadow:inset 0 -2px 0 var(--atlas-blue)}}.boundary-ledger{{display:grid;grid-template-columns:1.4fr repeat(3,1fr);margin:18px 0 0;border:1px solid var(--atlas-line);background:rgba(8,17,30,.64)}}.boundary-ledger div{{padding:11px 13px;border-right:1px solid var(--atlas-line)}}.boundary-ledger div:last-child{{border-right:0}}.boundary-ledger dt{{color:var(--atlas-muted);font-size:7px;letter-spacing:.1em}}.boundary-ledger dd{{margin:5px 0 0;font-size:8px;overflow-wrap:anywhere}}.boundary-ledger .stop{{color:var(--atlas-amber)}}.atlas-footer{{display:flex;justify-content:space-between;gap:20px;margin-top:12px;color:#587190;font-size:8px}}.atlas-footer strong{{color:var(--atlas-red)}}@keyframes latticePulse{{0%,100%{{opacity:.35;transform:scale(.7)}}50%{{opacity:1;transform:scale(1.25)}}}}@media(max-width:1080px){{.atlas-command-grid{{grid-template-columns:minmax(0,1fr) 220px}}.instrument-dock{{grid-template-columns:repeat(4,1fr)}}.instrument-link{{border-bottom:1px solid var(--atlas-line)}}}}@media(max-width:800px){{body:before{{inset:42px 0 58px}}.atlas-overview{{padding:14px 12px 32px!important}}.overview-head{{grid-template-columns:1fr}}.workbench-version{{justify-self:start}}.atlas-command-grid{{grid-template-columns:1fr}}.lattice-panel{{border-right:0}}.lattice-toolbar{{align-items:flex-start;flex-direction:column}}.lens-control{{width:100%;overflow:auto}}.lens-control button{{flex:1;white-space:nowrap}}.lattice-stage{{min-height:410px}}.lattice-canvas{{min-width:620px;min-height:410px;transform:translateX(-105px)}}.evidence-posture{{border-top:1px solid var(--atlas-line)}}.instrument-dock{{grid-template-columns:repeat(2,1fr)}}.instrument-link{{border-right:1px solid var(--atlas-line)}}.boundary-ledger{{grid-template-columns:1fr}}.boundary-ledger div{{border-right:0;border-bottom:1px solid var(--atlas-line)}}.atlas-footer{{display:grid}}}}@media(prefers-reduced-motion:reduce){{.lattice-pulse{{animation:none}}}}</style>{_bundle_style()}</head>
<body>{navigation}<main class="atlas-overview" id="neural-atlas-main" tabindex="-1" data-bundle-screen="overview"><header class="overview-head"><div><span class="overview-kicker">Horizon Geometry Lab · Observer workbench</span><h1>Neural Atlas</h1><p>A high-resolution command surface for moving between declared observer frames, structural patterns, transition slices, reconstruction playback, and their evidence boundaries.</p></div><div class="workbench-version" aria-label="Interface version and bundle authority"><span>INTERFACE</span><strong>PLATFORM SHELL 01</strong><span>EVIDENCE</span><strong>STATIC v1</strong></div></header><section class="atlas-command-grid" aria-label="Neural Atlas observer command center"><article class="lattice-panel"><header class="lattice-toolbar"><div><span class="panel-kicker">Primary visual system</span><h2>Observer Lattice</h2></div><div class="lens-control" role="group" aria-label="Observer Lattice presentation lens" data-lens-authority="VIEW_ONLY_PRESENTATIONAL_FILTER"><button type="button" data-lens-mode="observer" aria-pressed="true">Observer lattice</button><button type="button" data-lens-mode="evidence" aria-pressed="false">Evidence boundary</button><button type="button" data-lens-mode="workflow" aria-pressed="false">Workflow path</button></div></header><div class="lattice-stage" data-lens="observer"><div class="lattice-claim" data-claim-label="INTERFACE_ROUTE_TOPOLOGY_NOT_MEASURED_NEURAL_GEOMETRY"><i></i>INTERFACE ROUTE TOPOLOGY · NOT MEASURED NEURAL GEOMETRY</div><svg class="lattice-canvas" viewBox="0 0 820 580" role="img" aria-labelledby="lattice-title lattice-description"><title id="lattice-title">Observer Lattice route map</title><desc id="lattice-description">Seven linked interface routes. Frames pairs with Shadows, Atlas pairs with Tomology, and Reconstruction pairs with Evidence around the Overview route. This is navigation topology, not measured neural geometry.</desc><defs><filter id="lattice-glow" x="-300%" y="-300%" width="700%" height="700%"><feGaussianBlur stdDeviation="3" result="blur"/><feMerge><feMergeNode in="blur"/><feMergeNode in="SourceGraphic"/></feMerge></filter><radialGradient id="lattice-core"><stop offset="0" stop-color="#3a80ff" stop-opacity=".28"/><stop offset="1" stop-color="#3a80ff" stop-opacity="0"/></radialGradient></defs><circle cx="410" cy="280" r="225" class="lattice-ring"/><circle cx="410" cy="280" r="156" class="lattice-ring dashed"/><path class="lattice-axis" d="M410 18V556M128 280H692M210 80L610 480M610 80L210 480"/><g aria-hidden="true"><path class="lattice-connection" d="M410 280L410 106M410 280L675 171M410 280L700 411M410 280L410 520M410 280L117 411M410 280L142 171"/><path class="lattice-connection semantic" d="M410 106Q212 65 142 171M675 171Q775 280 700 411M117 411Q210 540 410 520"/><circle class="lattice-pulse" cx="410" cy="178" r="3"/><circle class="lattice-pulse" cx="574" cy="280" r="3" style="animation-delay:.8s"/><circle class="lattice-pulse" cx="246" cy="280" r="3" style="animation-delay:1.6s"/></g>{lattice_nodes}</svg><p class="lattice-status" id="lattice-lens-status" role="status" aria-live="polite">Lens: Observer lattice · all seven declared routes visible</p></div><details class="lattice-equivalent"><summary>Text and table equivalent for the Observer Lattice</summary><table><thead><tr><th>Node</th><th scope="col">Route</th><th scope="col">Interface role</th><th scope="col">Source surface</th></tr></thead><tbody>{equivalent_rows}</tbody></table></details></article><aside class="evidence-posture" aria-label="Evidence posture"><header class="posture-head"><span class="panel-kicker">Evidence posture</span><h2>Bounded by construction</h2><p>Bundle-level state, never a scientific upgrade.</p></header><div class="posture-stack"><div class="posture-state"><span>BUNDLE</span><strong>VALIDATED STATIC v1</strong><small>Exact-regeneration contract</small></div><div class="posture-state"><span>NETWORK</span><strong>OFFLINE</strong><small>No browser network access</small></div><div class="posture-state"><span>PAYLOADS</span><strong>METADATA ONLY</strong><small>No raw model payloads</small></div><div class="posture-state guard"><span>AUTHORITY</span><strong>VIEW_ONLY</strong><small>No execute or steering surface</small></div></div><div class="review-reset" data-review-binding="new-receipt-required"><strong>REVIEW BINDING RESET</strong>Any changed bundle digest requires a new protected preview and independent review receipt.</div><p class="authority-note"><strong>Presentation lenses change emphasis only.</strong> They do not rank, recompute, infer, or promote evidence.</p></aside></section><section class="instrument-section"><header class="instrument-head"><div><span class="panel-kicker">Instrument dock</span><h2>Seven observer views</h2></div><p>Exact local routes · immutable source snapshots</p></header><div class="instrument-dock">{route_cards}</div></section><dl class="boundary-ledger"><div><dt>EVIDENCE CLASS</dt><dd>{EVIDENCE_CLASS}</dd></div><div><dt>SCIENTIFIC CLAIM</dt><dd class="stop">NOT READY</dd></div><div><dt>EXECUTION</dt><dd class="stop">NOT AUTHORIZED</dd></div><div><dt>RELEASE</dt><dd class="stop">NOT AUTHORIZED</dd></div></dl><footer class="atlas-footer"><span>Static product-acceptance artifact · observer frames are interfaces, not ground truth.</span><strong>No live acquisition, steering, optimization, retry, or production endpoint.</strong></footer></main><script id="neural-atlas-overview-lenses">(()=>{{const stage=document.querySelector('.lattice-stage');const status=document.getElementById('lattice-lens-status');const labels={{observer:'Observer lattice · all seven declared routes visible',evidence:'Evidence boundary · provenance-adjacent routes emphasized',workflow:'Workflow path · inspection sequence emphasized'}};document.querySelectorAll('[data-lens-mode]').forEach(button=>button.addEventListener('click',()=>{{const mode=button.dataset.lensMode;stage.dataset.lens=mode;document.querySelectorAll('[data-lens-mode]').forEach(candidate=>candidate.setAttribute('aria-pressed',String(candidate===button)));status.textContent=`Lens: ${{labels[mode]}}`;}}));}})();</script></body></html>'''


def build_neural_atlas_bundle(
    *, contract: dict[str, Any], surfaces: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    validation = validate_neural_atlas_bundle_contract(contract)
    if not validation["valid"]:
        raise ValueError(
            "invalid Neural Atlas bundle contract: " + ", ".join(validation["errors"])
        )
    if set(surfaces) != set(SURFACE_IDS):
        raise ValueError("Neural Atlas bundle surface set mismatch")
    routes = _dict_list(contract["required_routes"])
    source_digests = {
        surface_id: _sha256_text(str(surfaces[surface_id].get("html")))
        for surface_id in SURFACE_IDS
    }
    if source_digests != contract["source_snapshot_sha256"]:
        raise ValueError("Neural Atlas bundle source snapshot drift")
    html_files = {"index.html": render_neural_atlas_bundle_index(contract)}
    for surface_id, file_name in SURFACE_FILES.items():
        html_files[file_name] = wrap_surface_for_bundle(
            str(surfaces[surface_id]["html"]),
            surface_id=surface_id,
            routes=routes,
        )
    manifest = {
        "schema_version": BUNDLE_SCHEMA_VERSION,
        "bundle_id": contract["bundle_id"],
        "created_at": CREATED_AT,
        "contract_ref": CONTRACT_PATH.as_posix(),
        "evidence_class": EVIDENCE_CLASS,
        "claim_classification": CLAIM_CLASSIFICATION,
        "scientific_claim_ready": False,
        "authority_state": "VIEW_ONLY",
        "raw_payloads_included": False,
        "browser_network_access_required": False,
        "routes": routes,
        "source_snapshot_sha256": source_digests,
        "html_sha256": {
            name: _sha256_text(content) for name, content in sorted(html_files.items())
        },
    }
    return {"html_files": html_files, "manifest": manifest}


def validate_neural_atlas_bundle(
    *,
    contract: dict[str, Any],
    surfaces: dict[str, dict[str, Any]],
    bundle: dict[str, Any],
) -> dict[str, Any]:
    errors: list[str] = []
    try:
        expected = build_neural_atlas_bundle(contract=contract, surfaces=surfaces)
    except ValueError as exc:
        return {"valid": False, "errors": [str(exc)]}
    if bundle != expected:
        errors.append("bundle_not_exact_regeneration")
    html_files = bundle.get("html_files")
    if not isinstance(html_files, dict):
        errors.append("bundle_html_files_missing")
        html_files = {}
    routes = _dict_list(contract.get("required_routes"))
    for route in routes:
        href = str(route["href"])
        file_name = href.split("#", 1)[0]
        if file_name not in html_files:
            errors.append(f"route_target_missing:{route['route_id']}")
    for name, content in html_files.items():
        if not isinstance(content, str):
            errors.append(f"html_content_invalid:{name}")
            continue
        lower = content.lower()
        if EXTERNAL_RESOURCE_RE.search(content):
            errors.append(f"external_resource_detected:{name}")
        if any(token in lower for token in ("fetch(", "xmlhttprequest", "<iframe", "<embed")):
            errors.append(f"offline_boundary_violation:{name}")
        if "content-security-policy" not in lower:
            errors.append(f"content_security_policy_missing:{name}")
        if "neural atlas bundle navigation" not in lower:
            errors.append(f"bundle_navigation_missing:{name}")
        accessibility_markers = (
            '<html lang="en"',
            '<a class="bundle-skip-link" href="#neural-atlas-main"',
            'id="neural-atlas-main"',
            'tabindex="-1"',
            'id="neural-atlas-route-status"',
            "onclick=\"document.queryselector('main').focus()\"",
            'role="status"',
            'aria-live="polite"',
            ":focus-visible",
            "prefers-reduced-motion",
            "@media(max-width:800px)",
        )
        for marker in accessibility_markers:
            if marker not in lower:
                errors.append(f"accessibility_marker_missing:{name}:{marker}")
        platform_shell_markers = (
            'class="neural-atlas-platform-shell"',
            'class="bundle-mode-rail"',
            'class="bundle-context-bar"',
            'class="bundle-context-authority"',
            'class="bundle-route-icon"',
            "body{padding:42px 0 0 56px!important}",
            "@media(max-width:800px)",
            "grid-template-columns:repeat(7,minmax(54px,1fr))",
        )
        for marker in platform_shell_markers:
            if marker not in lower:
                errors.append(f"platform_shell_marker_missing:{name}:{marker}")
        if name == "index.html":
            overview_markers = (
                'class="atlas-command-grid"',
                'class="lattice-stage" data-lens="observer"',
                'data-claim-label="interface_route_topology_not_measured_neural_geometry"',
                'aria-label="observer lattice presentation lens"',
                "view_only_presentational_filter",
                "text and table equivalent for the observer lattice",
                'class="evidence-posture"',
                'data-review-binding="new-receipt-required"',
            )
            for marker in overview_markers:
                if marker not in lower:
                    errors.append(f"overview_marker_missing:{marker}")
        if lower.count('id="neural-atlas-main"') != 1:
            errors.append(f"main_landmark_count_invalid:{name}")
        for route in routes:
            if f'href="{route["href"]}"' not in content:
                errors.append(f"route_link_missing:{name}:{route['route_id']}")

    budgets = contract["performance_budgets"]
    html_bytes = {
        name: len(str(content).encode("utf-8")) for name, content in html_files.items()
    }
    if html_bytes.get("index.html", 0) > budgets["maximum_shell_html_bytes"]:
        errors.append("shell_html_budget_exceeded")
    for surface_id, file_name in SURFACE_FILES.items():
        source_size = len(str(surfaces[surface_id]["html"]).encode("utf-8"))
        if html_bytes.get(file_name, 0) - source_size > budgets["maximum_surface_overhead_bytes"]:
            errors.append(f"surface_overhead_budget_exceeded:{surface_id}")
    total_bytes = sum(html_bytes.values())
    if total_bytes > budgets["maximum_total_bundle_html_bytes"]:
        errors.append("total_bundle_html_budget_exceeded")
    return {
        "valid": not errors,
        "errors": sorted(set(errors)),
        "route_count": len(routes),
        "screen_count": len({route.get("screen") for route in routes}),
        "html_bytes": html_bytes,
        "total_html_bytes": total_bytes,
        "accessibility_document_count": len(html_files),
        "responsive_viewports": contract["accessibility_requirements"][
            "responsive_viewports"
        ],
        "scientific_claim_ready": False,
        "authority_state": "VIEW_ONLY",
    }


def _validation_receipt(
    *, contract: dict[str, Any], surfaces: dict[str, dict[str, Any]], bundle: dict[str, Any]
) -> dict[str, Any]:
    result = validate_neural_atlas_bundle(
        contract=contract,
        surfaces=surfaces,
        bundle=bundle,
    )
    return {
        "schema_version": VALIDATION_SCHEMA_VERSION,
        "created_at": CREATED_AT,
        "bundle_id": contract["bundle_id"],
        "bundle_validation": result,
        "manifest_sha256": hashlib.sha256(_json_bytes(bundle["manifest"])).hexdigest(),
        "valid": result["valid"],
        "scientific_claim_ready": False,
        "authority_state": "VIEW_ONLY",
    }


def write_neural_atlas_bundle(*, repo_root: Path, output_dir: Path) -> dict[str, Any]:
    assert_path_outside_repo(output_dir, repo_root)
    if output_dir.exists():
        if not output_dir.is_dir() or any(output_dir.iterdir()):
            raise ValueError("Neural Atlas bundle output directory must be absent or empty")
    else:
        output_dir.mkdir(parents=True)
    from neural_geometry.neural_atlas_product_proof import collect_product_proof_surfaces

    contract = load_json_object(repo_root / CONTRACT_PATH)
    surfaces = collect_product_proof_surfaces(repo_root=repo_root)
    bundle = build_neural_atlas_bundle(contract=contract, surfaces=surfaces)
    receipt = _validation_receipt(contract=contract, surfaces=surfaces, bundle=bundle)
    if receipt["valid"] is not True:
        raise ValueError("refuse to write invalid Neural Atlas bundle")
    for name, content in bundle["html_files"].items():
        (output_dir / name).write_text(content)
    write_json_object(output_dir / "manifest.json", bundle["manifest"])
    write_json_object(output_dir / "validation.json", receipt)
    return bundle["manifest"]


def load_neural_atlas_bundle(*, repo_root: Path, bundle_dir: Path) -> dict[str, Any]:
    if not bundle_dir.is_dir():
        raise ValueError("Neural Atlas bundle directory is missing")
    paths = list(bundle_dir.iterdir())
    if {path.name for path in paths} != set(PACKAGE_FILE_SET):
        raise ValueError("Neural Atlas bundle file set mismatch")
    if any(path.is_symlink() or not path.is_file() for path in paths):
        raise ValueError("Neural Atlas bundle contains unsafe paths")
    from neural_geometry.neural_atlas_product_proof import collect_product_proof_surfaces

    contract = load_json_object(repo_root / CONTRACT_PATH)
    surfaces = collect_product_proof_surfaces(repo_root=repo_root)
    bundle = {
        "html_files": {
            name: (bundle_dir / name).read_text()
            for name in PACKAGE_FILE_SET
            if name.endswith(".html")
        },
        "manifest": load_json_object(bundle_dir / "manifest.json"),
    }
    receipt = load_json_object(bundle_dir / "validation.json")
    expected_receipt = _validation_receipt(
        contract=contract,
        surfaces=surfaces,
        bundle=bundle,
    )
    if receipt != expected_receipt or receipt.get("valid") is not True:
        raise ValueError("Neural Atlas bundle validation receipt is stale or invalid")
    if bundle != build_neural_atlas_bundle(contract=contract, surfaces=surfaces):
        raise ValueError("Neural Atlas bundle content is not exact regeneration")
    return bundle["manifest"]
