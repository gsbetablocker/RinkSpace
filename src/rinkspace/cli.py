from __future__ import annotations
import argparse
import importlib.metadata
import json
import shutil
import sys
from pathlib import Path
import numpy as np
from . import __version__
from .io import dump_json, load_json


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rinkspace", description="RinkSpace tested starter utilities; see README for implemented scope.")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("model", help="Native-core structure tools; this slice does not run fitting")
    model_sub = p.add_subparsers(dest="model_command", required=True)
    m = model_sub.add_parser("import-d78", help="One-time unfitted structural seed import; original files unchanged")
    m.add_argument("--model", required=True); m.add_argument("--relations", required=True); m.add_argument("--out", required=True)
    m = model_sub.add_parser("preview", help="Render explicitly incomplete structure through the built native core")
    m.add_argument("--scene", required=True); m.add_argument("--library", required=True); m.add_argument("--out", required=True)
    m = model_sub.add_parser("import-state", help="Import complete frozen d78 state; no fit")
    m.add_argument("--model", required=True); m.add_argument("--complete-state"); m.add_argument("--scope", required=True)
    m.add_argument("--library", required=True); m.add_argument("--out", required=True)
    m.add_argument("--source-binding"); m.add_argument("--shot")
    m.add_argument("--unverified-replay", action="store_true", help="Explicit replay only; never a fit input")
    p = sub.add_parser("ptz-repair-print", help="Fit and audit independent PTZ candidates against stationary ink")
    p.add_argument("job", type=Path)
    p.add_argument("--parent", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--stage", choices=["solve", "validate", "compare", "screen", "report"], required=True)
    p.add_argument("--profile", choices=["regional", "conservative"], default="regional",
                   help="Constraints for solve and validate. Use the same profile for both stages.")
    p.add_argument("--sample", help="Folder of previously collected judgments, only used by report")
    p.add_argument("--alternative", help="Second audited run on the identical frozen input")
    p.add_argument("--workers", type=int, default=4)
    p = sub.add_parser("ptz-review", help="Audit a frozen PTZ export and compare review queues")
    p.add_argument("job", type=Path)
    p.add_argument("--output", required=True)
    p.add_argument("--stage", choices=["evidence", "control", "queue", "guides", "desk", "timing",
                                       "reread", "adjudicate", "ring-frames", "ring-track", "ring-queue",
                                       "ring-counter", "material-frames", "material-support", "material-queue",
                                       "return-frames", "return-queue"], required=True)
    p.add_argument("--parent", help="Frozen comparison for an independent veto audit")
    p.add_argument("--arm", choices=["existing", "fresh"], default="existing")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--sessions", type=Path, nargs="+")
    p.add_argument("--sample", help="Matched sample folder under this review output (desk or timing)")
    p.add_argument("--post", action="store_true", help="Use the second half of a paired review sample")
    p = sub.add_parser("ptz-reconstruct", help="Reconstruct a programme from confirmed camera assignments")
    p.add_argument("job", type=Path)
    p.add_argument("--output", help="Run directory name under the programme's data root")
    p.add_argument("--programme", help="Select a programme in an event batch manifest")
    p.add_argument("--ring-houses", nargs="+", help="Paint groups for an isolated ring-trial replay")
    p.add_argument("--from-navigation", help="Reuse source masks and cross-programme feature matches only")
    p.add_argument("--mount", help="Repeat a stage for all shots of one installation")
    p.add_argument("--use-registered", action="store_true",
                   help="Also fit the target's archived source measurements at close (not its camera)")
    p.add_argument("--source-ice", action="store_true",
                   help="Supplement the final fit with validated native columns on shallow ice")
    p.add_argument("--calibrate-head", action="store_true",
                   help="Use supported depth pairs, zoom extrapolation checks and native motion at close")
    p.add_argument("--marking-depth-mm", type=float, default=0.,
                   help="Trial optical depth of all ice markings at close. Physical contact stays at zero")
    p.add_argument("--stage", default="all", choices=(
        "all", "masks", "bank", "track", "match", "seed", "preview", "read", "recover", "side", "panels",
        "packets", "fit", "verify", "refine", "ink", "confirm", "groups", "close", "stabilize", "replay", "video", "report",
        "visual", "compare", "benchmark", "reference", "freeze", "cold", "loop", "auto", "batch", "batch-report",
        "ring-audit", "ring-report", "ring-trial", "transfer-check", "motion-trial", "material-geometry",
        "calibration-trial", "motion-tracks", "recover-motion", "motion-verify", "motion-video", "register",
        "sightlines-scan", "sightlines-fit", "sightlines-verify", "sightlines-video",
        "sightlines-balance", "sightlines-balance-video",
        "sightlines-contact", "sightlines-contact-video",
        "ground-tracks", "ground-baseline", "ground-fit", "ground-protect", "ground-audit",
        "trajectory-refine", "trajectory-video"))
    p.add_argument("--ground-reference", type=Path, help="Frozen camera manifest for a metric replay")
    p.add_argument("--ground-motion", type=Path, help="Read-only motion for sampling locations")
    p.add_argument("--ground-refit", nargs="+", help="Only allow local control changes in these shots")
    p.add_argument("--trial-id", default="joint", help="Isolated experiment output name")
    p.add_argument("--sightline-reference", help="Verified source solution in motion_recovery")
    p.add_argument("--sightline-motif", help="Coloured advertising motif with a closed outer outline")
    p.add_argument("--sightline-panels", nargs="+", help="Neighbouring print edges for scale and pan checks")
    p.add_argument("--contact-lines", nargs=2, help="Visible wide stripes bracketing the skate region at a cut")
    p.add_argument("--geometry-reference", help="Same-field batch ring-audit tag for material-geometry")
    p.add_argument("--calibration-baseline", help="Material-geometry trial name for calibration-trial")
    p.add_argument("--motion-profile", choices=("standard", "spatial"), default="standard")
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--shot")
    for command, source, help_text in (
            ("ptz-continuity", "review", "Track interrupted ice markings on repeated native profiles"),
            ("ptz-junctions", "continuity", "Resolve crossing paint from four visible arms"),
            ("ptz-crossview", "junctions", "Check the same ice stations across programmes"),
            ("ptz-lanes", "crossview", "Trace long-line alarms to measured paint and original source rows"),
            ("ptz-contours", "lanes", "Read outside rims and painted goal arcs on native exposures"),
            ("ptz-offsets", "contours", "Compare synchronous material offsets across native views"),
            ("ptz-depth", "offsets", "Check camera height, rail and ice depth on native exposures"),
            ("ptz-sweep", "depth", "Match same-shot sweeps and isolate mount versus lens effects")):
        p = sub.add_parser(command, help=help_text)
        for key in ("spec", source, "out"):
            p.add_argument("--"+key, type=Path, required=True)
        if command not in ("ptz-offsets", "ptz-depth", "ptz-sweep"):
            p.add_argument("--focus", action="append", help="Programme/shot to report separately from transfer cases")
        p.add_argument("--workers", type=int, default=4)
        operation = "compare" if command in ("ptz-offsets", "ptz-sweep") else "fit"
        stages = ("all", "read", "report") if command == "ptz-depth" else ("all", "read", operation, "report")
        p.add_argument("--stage", choices=stages, default="all")
        p.add_argument("--resume", action="store_true")
    p = sub.add_parser("ptz-arc-review", help="Verify historical automatic readings against complete arcs and straight lines")
    for key in ("spec", "segments", "out"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--stage", choices=("all", "read", "fit", "report"), default="all")
    p.add_argument("--resume", action="store_true")
    p = sub.add_parser("ptz-segments", help="Trace ambiguous ice markings across native exposures and refit PTZ")
    for key in ("spec", "policy", "identity", "out"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--stage", choices=("all", "read", "fit", "report"), default="all")
    p.add_argument("--resume", action="store_true")
    p = sub.add_parser("ptz-identity", help="Check visible materials, reread conflicting stripes and refit PTZ")
    for key in ("spec", "policy", "guard", "out"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--stage", choices=("all", "read", "fit", "report"), default="all")
    p.add_argument("--resume", action="store_true")
    p = sub.add_parser("ptz-guard", help="Check picture borders and constrain local PTZ regressions")
    for key in ("spec", "direction", "out"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--stage", choices=("all", "read", "fit", "report"), default="all")
    p.add_argument("--resume", action="store_true")
    p = sub.add_parser("ptz-direction", help="Trace horizontal constraints and compare PTZ with source edge tracks")
    for key in ("spec", "revision", "out"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--stage", choices=("all", "read", "fit", "report"), default="all")
    p.add_argument("--scope", choices=("spikes", "all"), default="spikes")
    p.add_argument("--resume", action="store_true")
    p = sub.add_parser("ptz-revise", help="Reread paired boundaries, write separate packets and refit PTZ")
    p.add_argument("--spec", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--stage", choices=("all", "reference", "repair", "fit", "report"), default="all")
    p.add_argument("--programme")
    p.add_argument("--shot")
    p.add_argument("--resume", action="store_true")
    p = sub.add_parser("ptz-quality", help="Check source pixels, observation quality and visibility against a PTZ audit")
    for key in ("spec", "audit", "out"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--stage", choices=("all", "sample", "classify", "report"), default="all")
    p.add_argument("--cases", type=Path, help="Read only during reporting, after classification")
    p.add_argument("--compare", type=Path, help="Optional immutable camera candidates to replay against supported pixels")
    p.add_argument("--programme")
    p.add_argument("--shot")
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--resume", action="store_true")
    p = sub.add_parser("ptz-optics", help="Profile pupil motion, lens distortion and near/far weights")
    for key in ("spec", "experiment", "evidence", "out"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--stage", choices=("all", "normals", "fit", "replay", "report"), default="all")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--resume", action="store_true")
    p = sub.add_parser("ptz-evidence", help="Check ring material edges and screen shared camera seeds")
    p.add_argument("--spec", required=True, type=Path)
    p.add_argument("--experiment", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--stage", choices=("all", "sample", "direct", "screen", "refit", "report"), default="all")
    p = sub.add_parser("ptz-storage", help="Inspect the configured event QA disk usage (read-only by default)")
    p.add_argument("--compact", action="store_true", help="Use transparent NTFS compression and verify SHA-256")
    p.add_argument("--inherit", action="store_true", help="Enable NTFS compression for future QA files")
    p.add_argument("--min-mib", type=float, default=1, help="Minimum size of a QA array or CSV to compress")
    p.add_argument("--workers", type=int, default=3)
    p = sub.add_parser("storage", help="Data-volume disk audit, NTFS compression, NPZ dedup, and safe cache GC")
    p.add_argument("--data-root", type=Path, help="Override configured data root")
    p.add_argument("--project-root", type=Path, help="Override project root")
    storage_sub = p.add_subparsers(dest="storage_action", required=True)
    sp = storage_sub.add_parser("report", help="Read-only breakdown of data-volume disk usage and free space")
    sp.add_argument("--top", type=int, default=12)
    sp = storage_sub.add_parser("inherit", help="Enable NTFS compression inheritance on future files")
    sp.add_argument("--target", default="events", help="Subdirectory relative to data root (default: events)")
    sp = storage_sub.add_parser("compact", help="In-place SHA-256-verified NTFS compression (dry-run without --apply)")
    sp.add_argument("--target", default="events")
    sp.add_argument("--min-mib", type=float, default=1.0)
    sp.add_argument("--max-mib", type=float, default=2048.0)
    sp.add_argument("--min-age-hours", type=float, default=2.0)
    sp.add_argument("--workers", type=int, default=4)
    sp.add_argument("--apply", action="store_true")
    sp = storage_sub.add_parser("dedup", help="Hardlink identical NPZ files under events/*/programmes/ (dry-run without --apply)")
    sp.add_argument("--min-mib", type=float, default=1.0)
    sp.add_argument("--min-age-hours", type=float, default=2.0)
    sp.add_argument("--workers", type=int, default=4)
    sp.add_argument("--apply", action="store_true")
    sp = storage_sub.add_parser("gc", help="Reclaim rebuildable caches safely (dry-run without --apply)")
    sp.add_argument("--apply", action="store_true")
    sp.add_argument("--max-results3d-gib", type=float)
    sp.add_argument("--keep-reviews", type=int, default=2)
    sp.add_argument("--keep-skins", type=int, default=2)
    sp.add_argument("--min-age-hours", type=float, default=2.0)
    sp.add_argument("--frame-cache-hours", type=float, default=0.0)
    sp.add_argument("--tmp-hours", type=float, default=24.0)
    sp.add_argument("--prune-crops", action="store_true", help="Also prune crops.npz when newer camera_prior.npz exists")
    from .archive_vault import CATEGORIES
    for command, description in (
        ("archive", "Pack derived trials or a topic and verify each remote ZIP (default dry-run)"),
        ("fetch", "Restore a verified archive, programme or relative path without overwriting files"),
        ("maintain", "Run low-traffic storage inspection and incremental backup (default dry-run)"),
    ):
        sp = storage_sub.add_parser(command, help=description)
        sp.add_argument("--remote", help="rclone remote name (default gdrive_vault)")
        sp.add_argument("--tpslimit", type=float)
        mode = sp.add_mutually_exclusive_group()
        mode.add_argument("--dry-run", action="store_true")
        if command != "fetch":
            mode.add_argument("--apply", action="store_true", help="Upload, verify, journal and retire eligible files")
            sp.add_argument("--volume-gib", type=float, help="ZIP volume limit in GiB (1–4, default 2)")
        if command != "maintain":
            sp.add_argument("--programme")
            sp.add_argument("--event")
            sp.add_argument("--path", "--topic", help="Relative path under the data root")
        if command == "archive":
            sp.add_argument("--category", choices=CATEGORIES)
            mode.add_argument("--upload-only", action="store_true", help="Keep all files after verification")
            sp.add_argument("--remove-indexes", action="store_true", help="Also retire small JSON/CSV files")
        elif command == "fetch":
            sp.add_argument("--id", "--archive-id", dest="archive_id")
        else:
            sp.add_argument("--keep-reviews", type=int, default=2)
            sp.add_argument("--review-days", type=float, default=2, help="Quiet days for old reviews (default 2)")
            sp.add_argument("--trial-days", type=float, default=7, help="Quiet days for inactive trials (default 7)")
            sp.add_argument("--max-archive-gib", type=float, default=20.0,
                            help="ZIP upload budget per inspection including backup (default 20 GiB, 0 unlimited)")
            sp.add_argument("--growth-gib", type=float, default=5)
    p = sub.add_parser("ptz-experiment", help="Compare field and camera hypotheses in an isolated data directory")
    p.add_argument("--max-new-npz-gib", type=float, help="Limit net growth of experiment NPZ files in GiB")
    p.add_argument("--spec", required=True, type=Path)
    p.add_argument("--grid", action="append", type=Path,
                   help="Repeat for registered full programmes on a common rink to compare paired circles")
    p.add_argument("--joint-from", type=Path,
                   help="Use a completed multi-grid comparison to resolve stripe identities and iterate the joint fit")
    p.add_argument("--balance-from", type=Path,
                   help="Balance native verticals and cross-view rings from a completed --joint-from fit")
    p.add_argument("--shift-from", type=Path,
                   help="Refine lateral camera alignment and reread ice alerts from a completed balance comparison")
    p.add_argument("--depth-from", type=Path,
                   help="Fit relative depth on a completed lateral comparison, then audit persistent ice identities")
    p.add_argument("--reconcile-from", type=Path,
                   help="Recheck main-view rings and shared ice marks from a completed depth experiment")
    p.add_argument("--oblique-from", type=Path,
                   help="Protect simultaneous side-view contrasts and verify low-angle paint from a reconciled fit")
    p.add_argument("--faceoff-from", type=Path,
                   help="Jointly refine one faceoff circle and cameras from a completed oblique experiment")
    p.add_argument("--faceoff", help="Exact measured faceoff centreline label in the shared field")
    p.add_argument("--circle-view", action="append",
                   help="For --stage circles repeat for a stripe, house outer, middle and optional inner")
    p.add_argument("--circle-control", action="append", metavar="HOUSE",
                   help="Another house for matching directions (repeatable for circles, exactly one for metric)")
    p.add_argument("--lane-pair", nargs=2, metavar=("LOW", "HIGH"),
                   help="For --stage scale, two longitudinal ice markings bracketing the measured house")
    p.add_argument("--line-controls", type=Path, help="Line identities and native calibration archive")
    p.add_argument("--line-from", type=Path, help="Previous faceoff fit used for line measurements")
    p.add_argument("--line-recipe", type=Path, help="Joint native line, circle and PTZ refinement recipe")
    p.add_argument("--house-fit", type=Path, help="Fit one shared painted house with continuous PTZ, then verify transfer")
    p.add_argument("--house-radius", action="append", choices=("inner", "middle", "outer"),
                   help="With --house-fit --stage compare only release these radii, repeatable")
    p.add_argument("--grazing", type=Path, help="Weak ice and relative depth audit of a verified line trial")
    p.add_argument("--line-identity", type=Path, help="Prior programme identity audit under the configured data root")
    p.add_argument("--circle-from", type=Path,
                   help="Fit a common stripe and house from a verified scale comparison under this faceoff output")
    p.add_argument("--circle-prior", choices=("standard", "conservative"),
                   help="Damping for the shared field, mount and PTZ updates with --circle-from")
    p.add_argument("--view", action="append", metavar="PROGRAMME/PTS", default=[],
                   help="Also show this exact original exposure in a multi-grid comparison")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--stage", choices=("all", "normals", "fit", "replay", "compare", "circles", "scale", "metric", "lines", "grazing",
                                       "aperture", "opening-joint", "house-separation", "house-local", "house-blue",
                                       "house-anchors", "house-support", "house-step", "house-depth", "house-corners",
                                       "house-identity", "house-zoom", "house-edge-motion", "house-arc-scale",
                                       "house-convergence", "house-transverse", "house-panel", "house-panel-joint",
                                       "house-panel-motion", "house-panel-recovery",
                                       "house-panel-blur",
                                       "house-panel-depth",
                                       "house-focal-transfer",
                                       "house-rig-balance",
                                       "house-panel-height",
                                       "house-panel-sweep",
                                       "house-motion-steps",
                                       "house-motion-repair",
                                       "house-exposure-clock",
                                       "house-lens-depth",
                                       "house-ring-scale",
                                       "house-ice-contact",
                                       "house-ring-controls",
                                       "house-ring-transfer",
                                       "cache-check", "cache-trim",
                                       "cache-restore"), default="all")
    p.add_argument("--workers", type=int, default=4)
    p = sub.add_parser("ptz-audit", help="Read-only native exposure and camera audit")
    p.add_argument("--job", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path, help="New directory under the configured data root")
    p.add_argument("--programme")
    p.add_argument("--shot")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--stage", choices=("all", "geometry", "pixels", "report"), default="all")
    p.add_argument("--cases", type=Path, help="Optional historical checks used only by the report")
    p = sub.add_parser("prepare", help="Compile current immutable observations and scope")
    p.add_argument("--input", required=True); p.add_argument("--scope", required=True)
    p.add_argument("--shots", required=True); p.add_argument("--out", required=True)
    p.add_argument("--library", help="Current native core; required for ice/board fixed junctions")
    p = sub.add_parser("review", help="Complete native-PTS replay using the same compiled forward; no fit")
    p.add_argument("--prepared", required=True); p.add_argument("--state", required=True); p.add_argument("--assets", required=True)
    p.add_argument("--shots", required=True); p.add_argument("--library", required=True); p.add_argument("--out", required=True)
    p.add_argument("--compare")
    m = model_sub.add_parser("preview-curling", help="Native curling/Lane structure with explicit drawing-support semantics; no fit")
    m.add_argument("--scene", required=True); m.add_argument("--library", required=True); m.add_argument("--out", required=True)
    m = model_sub.add_parser("preview-field", help="Native M1-M5 field geometry review; no fit")
    m.add_argument("--scene", required=True); m.add_argument("--library", required=True); m.add_argument("--out", required=True)
    m = model_sub.add_parser("import-ad-assets", help="Import explicitly selected existing advertisement source records; no fit")
    m.add_argument("--input", required=True); m.add_argument("--out", required=True)
    m = model_sub.add_parser("preview-ad-assets", help="Review original advertisement pixels and native-sampled templates; no fit")
    m.add_argument("--assets", required=True); m.add_argument("--library", required=True); m.add_argument("--out", required=True)
    m = model_sub.add_parser("rebuild-glyphs", help="Rebuild user-confirmed printed text from native source pixels; no scene fit")
    m.add_argument("--input", required=True); m.add_argument("--library", required=True); m.add_argument("--out", required=True)
    m = model_sub.add_parser("preview-print-installation", help="Same native print, continuous board and motion camera; no fit")
    m.add_argument("--scene", required=True); m.add_argument("--assets", required=True); m.add_argument("--instance", required=True)
    m.add_argument("--camera", required=True)
    frame_input = m.add_mutually_exclusive_group(required=True)
    frame_input.add_argument("--frame", help="Unverified image preview; not a source-PTS validation")
    frame_input.add_argument("--source-video", help="Decode the registered video at its native PTS")
    m.add_argument("--scope", help="Current source/shot scope, required with --source-video")
    m.add_argument("--pts", required=True, type=int)
    m.add_argument("--library", required=True); m.add_argument("--out", required=True)
    sub.add_parser("doctor", help="Report environment and FFmpeg availability")
    p = sub.add_parser("serve", help="Start the local source-frame and rink-plane workbench")
    p.add_argument("--root", default="."); p.add_argument("--port", type=int, default=8765)
    p.add_argument("--open", action="store_true")
    p = sub.add_parser("point-editor", help="Start the local frame-by-frame calibration point editor")
    p.add_argument("--dataset", required=True); p.add_argument("--port", type=int, default=48180)
    p.add_argument("--open", action="store_true")
    p = sub.add_parser("probe", help="Audit metadata; packets are not decoded frames")
    p.add_argument("video"); p.add_argument("--packets", action="store_true"); p.add_argument("--out", required=True)
    p = sub.add_parser("index", help="Build complete decoded PTS index (may be slow)")
    p.add_argument("video"); p.add_argument("--out", required=True); p.add_argument("--timeout", type=float, default=1800)
    p = sub.add_parser("broadcast-survey", help="Index a full broadcast, save BGR thumbnails and screen for cuts")
    p.add_argument("video", type=Path)
    p.add_argument("--out", type=Path, required=True, help="Empty survey directory on the data volume")
    p.add_argument("--thumbs-format", choices=("npy", "jpeg", "none"), default="npy",
                   help="Thumbnail storage format ('jpeg' saves ~30x disk space; 'none' keeps CSV/shots only)")
    p.add_argument("--jpeg-quality", type=int, default=85, help="JPEG quality when --thumbs-format jpeg")
    p = sub.add_parser("rink-bundle", help="Refit a rounded rink from a native-UV observation archive")
    p.add_argument("observations", type=Path)
    p.add_argument("--out", type=Path, required=True, help="New solution NPZ under the data root")
    p = sub.add_parser("sample", help="Extract a source-PTS-preserving short sample")
    p.add_argument("video"); p.add_argument("--out", required=True); p.add_argument("--start", type=float, required=True)
    p.add_argument("--duration", type=float, required=True); p.add_argument("--every-n", type=int, default=1)
    p.add_argument("--width", type=int, default=960)
    p = sub.add_parser("register-window", help="Candidate-only LK/SIFT trial, with a supplied ice mask")
    p.add_argument("--samples", required=True); p.add_argument("--mask", required=True); p.add_argument("--out", required=True)
    p.add_argument("--method", choices=["adjacent-lk", "direct-sift"], default="adjacent-lk")
    p = sub.add_parser("fit-map", help="Fit supplied control points and audit separate checks; no auto-acceptance")
    p.add_argument("points_json"); p.add_argument("--out", required=True)
    p = sub.add_parser("kinematics", help="Local-polynomial derivative of pre-mapped contacts")
    p.add_argument("contacts_json"); p.add_argument("--plane", required=True); p.add_argument("--out", required=True)
    p = sub.add_parser("demo", help="Run synthetic-only geometry/kinematics/mosaic demo")
    p.add_argument("--out", default="outputs/synthetic_demo")
    from .local_refinement import add_parser as add_local_refine
    add_local_refine(sub)
    p = sub.add_parser("body-refine", help="Run declarative C2 local coupled body+skate window refinement batches")
    p.add_argument("--registration", type=Path, required=True)
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--base-motion", type=Path, required=True)
    p.add_argument("--spec", type=Path, required=True)
    p.add_argument("--batch", type=str, required=True, help="Batch ID, comma-separated IDs, or 'all'")
    p.add_argument("--masks-dir", type=Path, default=None)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--device", type=str, default="cuda")
    p = sub.add_parser("programme-analytics", help="Generate single-programme 3D kinematics JSON and offline HTML report")
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--motion", type=Path, help="Explicit motion NPZ, requires --events")
    source.add_argument("--public-index", type=Path, help="Published results JSON, requires --programme-id")
    p.add_argument("--events", type=Path, help="Annotations for --motion")
    p.add_argument("--camera-registration", type=Path, default=None)
    p.add_argument("--bundle", type=Path, default=None)
    p.add_argument("--programme-id", type=str, default=None)
    p.add_argument("--judges-side-y-sign", type=int, choices=(-1, 0, 1), default=None)
    p.add_argument("--output-dir", type=Path, required=True)
    from . import programme_db
    programme_db.add_parser(sub)
    from . import web_release
    web_release.add_parser(sub)
    args = parser.parse_args(argv)
    if args.command == "programme-analytics" and argv is None:
        from .experiment_runner import local_cli
        return local_cli("rinkspace", sys.argv[1:], lambda: _dispatch(args))
    return _dispatch(args)


def _dispatch(args: argparse.Namespace) -> int:
    try:
        if args.command == "local-refine":
            from .local_refinement import run
            return run(args)
        if args.command == "web-release":
            from .web_release import run
            return run(args)
        if args.command == "programme-db":
            from .programme_db import run
            return run(args)
        if args.command == "model":
            if args.model_command == "import-d78":
                from .compat.d78_geometry import import_d78
                result = import_d78(args.model, args.relations, args.out)
            elif args.model_command == "import-ad-assets":
                from .session.ad_assets import import_assets
                result = import_assets(args.input, args.out)
            elif args.model_command == "preview-ad-assets":
                from .session.ad_review import render
                result = render(args.assets, args.library, args.out)
            elif args.model_command == "rebuild-glyphs":
                from .session.glyph_rebuild import rebuild
                result = rebuild(args.input, args.library, args.out)
            elif args.model_command == "preview-print-installation":
                from .session.print_installation import render
                result = render(args.scene,args.assets,args.instance,args.camera,args.frame,args.pts,args.library,args.out,
                                source_video_path=args.source_video,scope_path=args.scope)
            elif args.model_command == "preview-field":
                from .session.field_preview import render
                result = render(args.scene, args.library, args.out)
            elif args.model_command == "preview-curling":
                from .session.curling_preview import render
                result = render(args.scene, args.library, args.out)
            elif args.model_command == "import-state":
                from .compat.d78_state import import_d78_state
                path = import_d78_state(args.model, args.out, args.scope, args.library, args.complete_state, shot_id=args.shot,
                                        source_binding_path=args.source_binding, allow_unverified_replay=args.unverified_replay)
                result = {"state_path": str(path), "fit_executed": False, "purpose": "frozen_d78_replay"}
            else:
                from .session.core_preview import preview
                result = preview(args.scene, args.library, args.out)
            print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
            return 0
        if args.command == "ptz-repair-print":
            if args.stage in ("screen","report"):
                from .review import ptz_print_results as results
                return results.run(args) if args.stage=="screen" else results.report(args)
            if args.stage == "compare":
                from .review.ptz_print_validation import compare
                return compare(args)
            from .session.ptz_print_repair import run
            return run(args)
        if args.command == "ptz-review":
            from .review import ptz_review_audit as audit
            if args.post and not args.sample:
                raise ValueError("--post needs --sample")
            if args.sample:
                from .review.ptz_review_sample import run
                return run(args)
            if args.stage == "ring-frames":
                from .review.ptz_review_tracking import run
                return run(args)
            if args.stage in ("ring-track", "ring-queue"):
                from .review.ptz_review_tracked import run
                return run(args)
            if args.stage == "ring-counter":
                from .review.ptz_review_counterproof import run
                return run(args)
            if args.stage == "material-frames":
                from .review.ptz_review_materials import run
                return run(args)
            if args.stage in ("return-frames", "return-queue"):
                from .review.ptz_review_returns import run
                return run(args)
            if args.stage in ("material-support", "material-queue"):
                from .review.ptz_review_cost import run
                return run(args)
            if args.stage == "reread":
                from .review.ptz_review_reread import run
                return run(args)
            if args.stage == "adjudicate":
                from .review.ptz_review_decisions import run
                return run(args)
            if args.stage == "control":
                from .review.ptz_acceptance import benchmark
                return benchmark(args.job.parent / audit.read(args.job)["benchmark"], args.workers,
                                 destination=audit.root(args.job, args.output)/"control")
            if args.stage == "evidence":
                audit.acquire(args.job, args.output, args.arm, args.workers)
                return 0
            if args.stage == "guides":
                from .review.ptz_review_guides import run
            elif args.stage == "queue":
                from .review.ptz_review_queue import run
            else:
                from .review.ptz_review_desk import run
            return run(args)
        if args.command == "ptz-reconstruct":
            if args.stage.startswith("sightlines-"):
                from .session import ptz_sightlines
                return ptz_sightlines.run(args)
            if args.stage in ("trajectory-refine", "trajectory-video"):
                from .review import ptz_trajectory_refine
                return ptz_trajectory_refine.run(args)
            if args.stage in ("ground-tracks", "ground-baseline", "ground-fit", "ground-protect", "ground-audit"):
                from .review import ptz_ground_motion
                return ptz_ground_motion.run(args)
            if args.stage in ("motion-verify", "motion-video"):
                from .review import ptz_motion_recovery
                return ptz_motion_recovery.run(args)
            if args.stage in ("motion-tracks", "recover-motion"):
                from .session import ptz_motion_recovery
                return ptz_motion_recovery.run(args)
            if args.stage == "ring-trial":
                from .review.ptz_ring_trials import run_trial
                return run_trial(args)
            if args.ring_houses:
                raise ValueError("--ring-houses requires ring-trial")
            if args.stage == "ring-audit":
                from .review.ptz_ring_audit import run
                return run(args)
            if args.stage == "motion-trial":
                from .review import ptz_motion_report, ptz_motion_trial
                return ptz_motion_trial.run(args) or ptz_motion_report.run(args)
            if args.stage == "material-geometry":
                from .review.ptz_material_report import run
                return run(args)
            if args.stage == "calibration-trial":
                from .review.ptz_calibration_trial import run
                return run(args)
            if args.stage == "transfer-check":
                from .review.ptz_transfer_check import run
                return run(args)
            if args.stage == "ring-report":
                from .review.ptz_ring_model import run
                return run(args)
            from .session.ptz_reconstruct import run
            return run(args)
        if args.command == "ptz-sweep":
            from .session.ptz_sweep import run
            return run(args)
        if args.command == "ptz-depth":
            from .session.ptz_depth import run
            return run(args)
        if args.command == "ptz-offsets":
            from .session.ptz_offsets import run
            return run(args)
        if args.command == "ptz-contours":
            from .session.ptz_contours import run
            return run(args)
        if args.command == "ptz-lanes":
            from .session.ptz_lanes import run
            return run(args)
        if args.command == "ptz-crossview":
            from .session.ptz_crossview import run
            return run(args)
        if args.command == "ptz-junctions":
            from .session.ptz_junctions import run
            return run(args)
        if args.command == "ptz-continuity":
            from .session.ptz_continuity import run
            return run(args)
        if args.command == "ptz-arc-review":
            from .session.ptz_arc_review import run
            return run(args)
        if args.command == "ptz-segments":
            from .session.ptz_segments import run
            return run(args)
        if args.command == "ptz-identity":
            from .session.ptz_identity import run
            return run(args)
        if args.command == "ptz-guard":
            from .session.ptz_guard import run
            return run(args)
        if args.command == "ptz-direction":
            from .session.ptz_direction import run
            return run(args)
        if args.command == "ptz-revise":
            from .session.ptz_revision import run
            return run(args)
        if args.command == "ptz-quality":
            from .review.ptz_quality import run
            return run(args)
        if args.command == "ptz-optics":
            from .session.ptz_optics import run
            return run(args)
        if args.command == "ptz-evidence":
            from .review.ptz_evidence import run
            return run(args)
        if args.command == "ptz-storage":
            from .ptz_storage import run
            return run(args)
        if args.command == "storage":
            from .data_storage import run
            result = run(args)
            print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
            return 2 if result.get("errors") else 0
        if args.command == "ptz-experiment":
            from .ptz_storage import experiment
            if args.stage == "house-identity":
                from .review.ptz_material_audit import run
            elif args.stage == "house-zoom":
                from .session.ptz_zoom_fit import run
            elif args.stage == "house-edge-motion":
                from .session.ptz_edge_motion import run
            elif args.stage == "house-arc-scale":
                from .session.ptz_arc_scale import run
            elif args.stage == "house-convergence":
                from .session.ptz_convergence import run
            elif args.stage == "house-transverse":
                from .session.ptz_transverse import run
            elif args.stage == "house-panel":
                from .session.ptz_panel_shape import run
            elif args.stage == "house-panel-joint":
                from .session.ptz_panel_join import run
            elif args.stage == "house-panel-motion":
                from .session.ptz_panel_motion import run
            elif args.stage == "house-panel-recovery":
                from .session.ptz_panel_recovery import run
            elif args.stage == "house-panel-blur":
                from .session.ptz_panel_blur import run
            elif args.stage == "house-panel-depth":
                from .session.ptz_panel_depth import run
            elif args.stage == "house-focal-transfer":
                from .session.ptz_focal_transfer import run
            elif args.stage == "house-rig-balance":
                from .review.ptz_rig_balance import run
            elif args.stage == "house-panel-height":
                from .session.ptz_panel_height import run
            elif args.stage == "house-panel-sweep":
                from .session.ptz_panel_sweep import run
            elif args.stage == "house-motion-steps":
                from .review.ptz_motion_steps import run
            elif args.stage == "house-motion-repair":
                from .session.ptz_curve_repair import run_motion_repair as run
            elif args.stage == "house-exposure-clock":
                from .session.ptz_exposure_clock import run
            elif args.stage == "house-lens-depth":
                from .session.ptz_lens_depth import run
            elif args.stage == "house-ring-scale":
                from .session.ptz_ring_scale import run
            elif args.stage == "house-ice-contact":
                from .session.ptz_ice_contact import run
            elif args.stage == "house-ring-controls":
                from .session.ptz_ring_controls import run
            elif args.stage == "house-ring-transfer":
                from .session.ptz_ring_transfer import run
            elif args.stage == "house-corners":
                from .review.ptz_house_corners import run
            elif args.stage == "house-depth":
                from .review.ptz_house_depth import run
            elif args.stage == "house-step":
                from .session.ptz_house_step import run
            elif args.stage == "house-support":
                from .session.ptz_house_support import run
            elif args.stage == "house-anchors":
                from .review.ptz_house_anchors import run
            elif args.stage == "house-blue":
                from .review.ptz_house_blue import run
            elif args.stage == "house-local":
                from .review.ptz_house_profile import run
            else:
                from .session.ptz_experiment import run
            with experiment(args):
                return run(args)
        if args.command == "ptz-audit":
            from .review.ptz_audit import run
            return run(args)
        if args.command == "prepare":
            from dataclasses import asdict
            from .session.prepare import prepare
            from .core.native import NativeCore
            core = NativeCore(args.library) if args.library else None
            result = asdict(prepare(args.input, args.scope, args.shots, args.out, core=core))
            print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
            return 0
        if args.command == "review":
            from .review.render import render
            receipt = render(args.prepared, args.state, args.assets, args.shots, args.library, args.out, args.compare)
            print(json.dumps({"review_path": receipt.review_path, "scope_status": receipt.review["scope_status"],
                              "fit_executed": False, "artifacts": receipt.review["artifacts"]}, ensure_ascii=False, indent=2))
            return 0
        if args.command == "serve":
            from .web import serve
            serve(args.root, args.port, args.open)
            return 0
        if args.command == "point-editor":
            from .point_editor import serve_point_editor
            serve_point_editor(args.dataset, args.port, args.open)
            return 0
        if args.command == "doctor":
            packages = {}
            for name in ("numpy", "opencv-python-headless", "opencv-python", "Pillow", "pytest", "scipy", "av"):
                try: packages[name] = importlib.metadata.version(name)
                except importlib.metadata.PackageNotFoundError: packages[name] = None
            result = {"rinkspace": __version__, "python": sys.version, "ffmpeg": shutil.which("ffmpeg"),
                      "ffprobe": shutil.which("ffprobe"), "packages": packages,
                      "runtime_scope": "Local CPU source-PTS workbench; heuristic masks/shots and local registration; no model weights or cloud calls"}
        elif args.command == "probe":
            from .media import probe
            result = probe(args.video, args.packets); dump_json(args.out, result)
        elif args.command == "index":
            from .media import index_frames
            result = index_frames(args.video, args.out, args.timeout)
        elif args.command == "broadcast-survey":
            from .broadcast_survey import run
            result = run(args.video, args.out, thumbs_format=args.thumbs_format, jpeg_quality=args.jpeg_quality)
        elif args.command == "rink-bundle":
            from .rink_bundle import refit_archive
            result = refit_archive(args.observations, args.out)
        elif args.command == "sample":
            from .media import sample_window
            r = sample_window(args.video, args.out, args.start, args.duration, args.every_n, args.width)
            result = {"out": args.out, "samples": len(r["samples"]), "source_sha256": r["source_sha256"]}
        elif args.command == "register-window":
            from .seed import register_window
            result = register_window(args.samples, args.mask, args.out, args.method)
        elif args.command == "fit-map":
            from .geometry import fit_homography, heldout_audit
            d = load_json(args.points_json)
            h, inliers = fit_homography(d["train_src"], d["train_dst"], d.get("threshold_dst", 3.0))
            audit = heldout_audit(h, d["train_src"], d["train_ids"], d["check_src"], d["check_dst"], d["check_ids"])
            result = {"matrix": h.tolist(), "matrix_direction": "H_destination_from_source",
                      "geometry_level": "projective", "status": "candidate", "train_inliers": inliers.tolist(), "heldout": audit}
            dump_json(args.out, result)
        elif args.command == "kinematics":
            from .geometry import PlaneMap
            from .motion import kinematics, window_sensitivity
            c = load_json(args.plane)
            plane = PlaneMap(np.asarray(c["matrix"]), c["level"], c["unit"], map_id=c["map_id"])
            rows = load_json(args.contacts_json)
            result = {"kinematics": kinematics(rows, plane), "sensitivity": window_sensitivity(rows, plane)}
            dump_json(args.out, result)
        elif args.command == "body-refine":
            repo_root = str(Path(__file__).resolve().parents[2])
            if repo_root not in sys.path:
                sys.path.insert(0, repo_root)
            from calibration.program_tracking.body_tracking.coupled_local_refiner import run_refinement_batches
            result = run_refinement_batches(
                args.registration,
                args.bundle,
                args.base_motion,
                args.spec,
                args.batch,
                args.output_dir,
                masks_dir=args.masks_dir,
                device=args.device,
            )
        elif args.command == "programme-analytics":
            try:
                from .programme_analytics import compute_report_from_files
            except ModuleNotFoundError as exc:
                if exc.name != "scipy":
                    raise
                raise RuntimeError('Reports require SciPy. Run python -m pip install -e ".[reports]"') from exc
            from .programme_report_html import render_report_html
            sign = args.judges_side_y_sign
            if args.public_index:
                if not args.programme_id or args.events or args.bundle or args.camera_registration:
                    raise ValueError("Use --public-index with --programme-id and no other input files")
                from .public_results import public_result
                selected = public_result(args.public_index, args.programme_id)
                args.motion, args.events = selected.motion, selected.events
            elif args.events is None:
                raise ValueError("--motion requires --events")
            elif sign is None:
                sign = -1  # Preserve the existing explicit-file default.
            rep = compute_report_from_files(
                args.motion,
                events_json=args.events,
                camera_reg_json=args.camera_registration,
                bundle_npz=args.bundle,
                programme_id=args.programme_id,
                judges_side_y_sign=sign or None,
            )
            if args.public_index:
                provenance = rep["provenance"]
                if (provenance["parameter_sha256"] != selected.record["sha256"]
                        or provenance["input_sha256"]["events"] != selected.events_sha256):
                    raise ValueError("Public inputs changed while generating the report")
            args.output_dir.mkdir(parents=True, exist_ok=True)
            json_out = args.output_dir / "analysis_report.json"
            html_out = args.output_dir / "report.html"
            json_out.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
            html_out.write_text(render_report_html(rep), encoding="utf-8")
            result = {
                "programme_id": rep["provenance"]["programme_id"],
                "duration_s": rep["provenance"]["duration_s"],
                "report_json": str(json_out),
                "report_html": str(html_out),
            }
        else:
            from .demo import synthetic_demo
            result = synthetic_demo(args.out)
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        return 0
    except (RuntimeError, ValueError, OSError, KeyError) as exc:
        print(f"RinkSpace: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
