#!/usr/bin/env python3
"""Lean 4 / Mathlib / InfraFormalization Docker wrapper & verification CLI.

Zero host dependencies (pure Python 3 stdlib). Works identically:
  1. Inside `wolfram-physics-lean:local`:
     docker run --rm -v "$PWD:/workspace" wolfram-physics-lean:local \
       python3 /workspace/scripts/lean_check.py <subcommand> ...
  2. Directly on the host (auto-wraps Docker for check/build/axioms/info,
     runs search-infra locally against resources/repos/InfraFormalization):
     python3 scripts/lean_check.py <subcommand> ...

Subcommands:
  check <file.lean>                 Type-check a Lean file quickly (<10s)
  build [targets...]                Run `lake build` in formal/
  axioms <file.lean> [Thm ...]      Verify axioms (strictly fails on sorryAx or custom axioms)
  search-infra <pattern>            Search InfraFormalization's 1,758 theorems (2,920 decls)
  info                              Show toolchain, image, and workspace status
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

DEFAULT_IMAGE = os.environ.get("WOLFRAM_LEAN_IMAGE", "discrete-spacetime-lean:v1")
REPO_ROOT = Path(__file__).resolve().parent.parent
STANDARD_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}
NATIVE_DECIDE_AXIOMS = {"Lean.ofReduceBool", "Lean.trustCompiler"}

AXIOM_LINE_RE = re.compile(
    r"^'([^']+)'\s+(depends on axioms:\s*\[([^\]]*)\]|does not depend on any axioms)\s*$",
    re.MULTILINE | re.DOTALL,
)
SORRY_WARN_RE = re.compile(r"declaration uses ['`\"]sorry['`\"]", re.IGNORECASE)


def in_lean_container() -> bool:
    return (
        shutil.which("lean") is not None
        and shutil.which("lake") is not None
        and Path("/opt/infra-formalization/lean").is_dir()
    )


def translate_path_for_container(raw_path: str) -> str:
    """Translate a host path inside REPO_ROOT to its /workspace/... path."""
    if raw_path.startswith("/workspace/") or raw_path == "/workspace":
        return raw_path
    p = Path(raw_path)
    abs_p = p if p.is_absolute() else (Path.cwd() / p).resolve()
    try:
        rel = abs_p.relative_to(REPO_ROOT.resolve())
        return str(Path("/workspace") / rel)
    except ValueError:
        return raw_path


def build_docker_cmd(image: str, forwarded_args: list[str]) -> list[str]:
    return [
        "docker",
        "run",
        "--rm",
        "-v",
        f"{REPO_ROOT}:/workspace",
        "-w",
        "/workspace",
        image,
        "python3",
        "/workspace/scripts/lean_check.py",
        *forwarded_args,
    ]


def maybe_delegate_to_docker(args: argparse.Namespace, subcommand: str) -> int | None:
    """If running on the host for a Lean-requiring subcommand, run inside Docker."""
    if in_lean_container():
        return None

    forwarded: list[str] = []
    if getattr(args, "project_dir", None):
        forwarded.extend(["--project-dir", translate_path_for_container(args.project_dir)])
    forwarded.append(subcommand)

    if subcommand == "check":
        forwarded.append(translate_path_for_container(args.file))
        if args.allow_sorry:
            forwarded.append("--allow-sorry")
        if args.check_axioms:
            forwarded.append("--check-axioms")
        if args.forbid_native_decide:
            forwarded.append("--forbid-native-decide")
        if args.json:
            forwarded.append("--json")
    elif subcommand == "build":
        forwarded.extend(args.targets)
        if args.allow_sorry:
            forwarded.append("--allow-sorry")
        if args.json:
            forwarded.append("--json")
    elif subcommand == "axioms":
        forwarded.append(translate_path_for_container(args.file))
        forwarded.extend(args.theorems)
        if args.forbid_native_decide:
            forwarded.append("--forbid-native-decide")
        if args.json:
            forwarded.append("--json")
    elif subcommand == "info":
        if args.json:
            forwarded.append("--json")

    cmd = build_docker_cmd(args.image, forwarded)
    if args.print_docker:
        print(shlex.join(cmd))
        return 0

    proc = subprocess.run(cmd)
    return proc.returncode


def resolve_project_dir(raw: str | None) -> Path:
    if raw:
        p = Path(raw)
        return p if p.is_absolute() else (Path.cwd() / p).resolve()
    return (REPO_ROOT / "formal").resolve()


def resolve_lean_file(raw: str, project_dir: Path) -> Path:
    p = Path(raw)
    if p.is_absolute() and p.exists():
        return p.resolve()
    for candidate in (Path.cwd() / p, REPO_ROOT / p, project_dir / p):
        if candidate.exists():
            return candidate.resolve()
    return (Path.cwd() / p).resolve()


def file_to_module_name(lean_file: Path, project_dir: Path) -> str | None:
    """If lean_file lives under project_dir as Foo/Bar.lean, return 'Foo.Bar'."""
    try:
        rel = lean_file.resolve().relative_to(project_dir.resolve())
    except ValueError:
        return None
    if rel.suffix != ".lean":
        return None
    parts = list(rel.with_suffix("").parts)
    if not parts or any(part.startswith(".") for part in parts):
        return None
    return ".".join(parts)


def is_native_decide_axiom(ax: str) -> bool:
    return (
        ax in NATIVE_DECIDE_AXIOMS
        or "native_decide" in ax
        or "._native." in ax
    )


def parse_axiom_output(text: str) -> dict[str, list[str]]:
    parsed: dict[str, list[str]] = {}
    for m in AXIOM_LINE_RE.finditer(text):
        name = m.group(1).strip()
        raw_list = m.group(3)
        if raw_list is None:
            parsed[name] = []
        else:
            parsed[name] = [
                a.strip()
                for a in raw_list.replace("\n", " ").split(",")
                if a.strip()
            ]
    return parsed


def classify_axioms(axioms: list[str], forbid_native_decide: bool = False) -> tuple[str, bool, list[str]]:
    """Return (status, ok, notes).

    - PROVED: axioms subset of {propext, Classical.choice, Quot.sound} -> ok=True
    - PROVED-WITH-NATIVE-DECIDE: uses Lean.ofReduceBool / Lean.trustCompiler / native_decide
      -> transparently flagged; ok = not forbid_native_decide
    - BROKEN: uses sorryAx -> ok=False (always fails)
    - UNEXPECTED-AXIOM: any other axiom -> ok=False (always fails)
    """
    ax_set = set(axioms)
    notes: list[str] = []

    if "sorryAx" in ax_set:
        notes.append("depends on sorryAx")
        return "BROKEN", False, notes

    non_standard = sorted(ax_set - STANDARD_AXIOMS)
    native_axs = [a for a in non_standard if is_native_decide_axiom(a)]
    unexpected_axs = [a for a in non_standard if not is_native_decide_axiom(a)]

    if unexpected_axs:
        notes.append(f"unexpected non-standard axiom(s): {', '.join(unexpected_axs)}")
        return "UNEXPECTED-AXIOM", False, notes

    if native_axs:
        notes.append(f"uses native_decide / compiler trust: {', '.join(native_axs)}")
        return "PROVED-WITH-NATIVE-DECIDE", (not forbid_native_decide), notes

    return "PROVED", True, notes


def run_lake(project_dir: Path, lake_args: list[str]) -> tuple[int, str, str, float]:
    t0 = time.monotonic()
    proc = subprocess.run(
        ["lake", *lake_args],
        cwd=str(project_dir),
        capture_output=True,
        text=True,
    )
    elapsed = time.monotonic() - t0
    return proc.returncode, proc.stdout, proc.stderr, elapsed


def audit_module_axioms(
    project_dir: Path,
    lean_file: Path,
    theorems: list[str],
    forbid_native_decide: bool,
) -> tuple[dict, int]:
    """Run axiom verification for specific theorems or all theorems in lean_file."""
    t0 = time.monotonic()
    module_name = file_to_module_name(lean_file, project_dir)
    combined_build_out = ""

    if module_name is not None:
        rc, out, err, _ = run_lake(project_dir, ["build", module_name])
        combined_build_out = (out + "\n" + err).strip()
        if rc != 0:
            elapsed = time.monotonic() - t0
            return {
                "ok": False,
                "file": str(lean_file),
                "module": module_name,
                "elapsed_s": round(elapsed, 3),
                "error": f"lake build {module_name} failed (exit {rc})",
                "output": combined_build_out,
                "results": [],
            }, 1

    with tempfile.NamedTemporaryFile(
        mode="w",
        suffix=".lean",
        prefix="lean_axiom_audit_",
        dir="/tmp",
        delete=False,
    ) as tf:
        tmp_path = Path(tf.name)
        if module_name is not None and theorems:
            tf.write(f"import {module_name}\n\n")
            for thm in theorems:
                tf.write(f"#print axioms {thm}\n")
        elif module_name is not None and not theorems:
            # Inspect every theorem declared in `module_name` via O(|module|) moduleData lookup
            tf.write("import Lean.Elab.Command\n")
            tf.write("import Lean.Util.CollectAxioms\n")
            tf.write(f"import {module_name}\n\n")
            tf.write(
                f"""open Lean Elab Command in
#eval show CommandElabM Unit from do
  let env ← getEnv
  let targetMod : Name := `{module_name}
  let some idx := env.getModuleIdx? targetMod
    | throwError "module not loaded: {{targetMod}}"
  let modData := env.header.moduleData[idx.toNat]!
  let mut thms : Array Name := #[]
  for n in modData.constNames do
    if let some (.thmInfo _) := env.find? n then
      if !n.isInternal && !n.isInternalDetail then
        let skip := match n with
          | .str _ s => s.startsWith "_" || s.startsWith "proof_" || s.startsWith "match_" || s.startsWith "eq_"
          | _ => false
        if !skip then
          thms := thms.push n
  let sorted := thms.qsort (fun a b => a.toString < b.toString)
  for n in sorted do
    let axs ← liftCoreM (Lean.collectAxioms n)
    if axs.isEmpty then
      IO.println s!"'{{n}}' does not depend on any axioms"
    else
      let listStr := ", ".intercalate (axs.toList.map toString)
      IO.println s!"'{{n}}' depends on axioms: [{{listStr}}]"
"""
            )
        else:
            # Standalone file outside formal/: copy contents and append #print axioms
            source = lean_file.read_text(encoding="utf-8")
            tf.write(source)
            tf.write("\n\n")
            if theorems:
                for thm in theorems:
                    tf.write(f"#print axioms {thm}\n")
            else:
                # Fallback regex discovery for standalone files
                discovered = re.findall(
                    r"^\s*(?:private\s+|protected\s+)?(?:theorem|lemma)\s+([A-Za-z_][A-Za-z0-9_.']*)",
                    source,
                    re.MULTILINE,
                )
                for thm in discovered:
                    tf.write(f"#print axioms {thm}\n")

    try:
        rc, out, err, _ = run_lake(project_dir, ["env", "lean", str(tmp_path)])
    finally:
        tmp_path.unlink(missing_ok=True)

    elapsed = time.monotonic() - t0
    combined = (out + "\n" + err).strip()
    parsed = parse_axiom_output(combined)

    results = []
    all_ok = rc == 0

    if theorems:
        for thm in theorems:
            if thm in parsed:
                axs = parsed[thm]
                status, ok, notes = classify_axioms(axs, forbid_native_decide=forbid_native_decide)
                results.append(
                    {
                        "theorem": thm,
                        "status": status,
                        "ok": ok,
                        "axioms": axs,
                        "notes": notes,
                    }
                )
                if not ok:
                    all_ok = False
            else:
                results.append(
                    {
                        "theorem": thm,
                        "status": "MISSING",
                        "ok": False,
                        "axioms": [],
                        "notes": ["theorem not found or failed to print axioms"],
                    }
                )
                all_ok = False
    else:
        if not parsed:
            all_ok = False
        for thm, axs in sorted(parsed.items()):
            status, ok, notes = classify_axioms(axs, forbid_native_decide=forbid_native_decide)
            results.append(
                {
                    "theorem": thm,
                    "status": status,
                    "ok": ok,
                    "axioms": axs,
                    "notes": notes,
                }
            )
            if not ok:
                all_ok = False

    if SORRY_WARN_RE.search(combined_build_out) or SORRY_WARN_RE.search(combined):
        all_ok = False

    payload = {
        "ok": all_ok,
        "file": str(lean_file),
        "module": module_name,
        "elapsed_s": round(elapsed, 3),
        "forbid_native_decide": forbid_native_decide,
        "results": results,
        "raw_output": combined if not all_ok else "",
    }
    return payload, (0 if all_ok else 1)


def print_axiom_report(payload: dict) -> None:
    mod_label = payload.get("module") or payload.get("file")
    print(f"Axiom audit: {mod_label} ({payload['elapsed_s']:.2f}s)")
    if payload.get("error"):
        print(f"  ERROR: {payload['error']}")
        if payload.get("output"):
            print(payload["output"])
        return

    results = payload.get("results", [])
    if not results:
        print("  FAIL: no theorems audited.")
        if payload.get("raw_output"):
            print(payload["raw_output"])
        return

    for row in results:
        axs = ", ".join(row["axioms"]) if row["axioms"] else "(none)"
        badge = row["status"]
        note_str = f" — {'; '.join(row['notes'])}" if row["notes"] else ""
        print(f"  [{badge}] {row['theorem']}: [{axs}]{note_str}")

    if not payload["ok"] and payload.get("raw_output"):
        print("\nLean output:")
        print(payload["raw_output"])

    summary = "PASS" if payload["ok"] else "FAIL"
    n_proved = sum(1 for r in results if r["status"] == "PROVED")
    n_native = sum(1 for r in results if r["status"] == "PROVED-WITH-NATIVE-DECIDE")
    n_bad = sum(1 for r in results if not r["ok"])
    print(
        f"Summary: {summary} | total={len(results)} proved={n_proved} "
        f"native_decide={n_native} failed={n_bad}"
    )


def cmd_check(args: argparse.Namespace) -> int:
    delegated = maybe_delegate_to_docker(args, "check")
    if delegated is not None:
        return delegated

    project_dir = resolve_project_dir(args.project_dir)
    lean_file = resolve_lean_file(args.file, project_dir)
    if not lean_file.exists():
        print(f"ERROR: Lean file not found: {lean_file}", file=sys.stderr)
        return 2

    rc, out, err, elapsed = run_lake(project_dir, ["env", "lean", str(lean_file)])
    combined = "\n".join(s for s in (out.strip(), err.strip()) if s)
    has_sorry_warn = bool(SORRY_WARN_RE.search(combined))

    inline_axioms = parse_axiom_output(combined)
    inline_results = []
    axioms_ok = True
    for thm, axs in sorted(inline_axioms.items()):
        status, ok, notes = classify_axioms(axs, forbid_native_decide=args.forbid_native_decide)
        inline_results.append(
            {"theorem": thm, "status": status, "ok": ok, "axioms": axs, "notes": notes}
        )
        if not ok:
            axioms_ok = False

    ok = (rc == 0) and (args.allow_sorry or not has_sorry_warn) and axioms_ok

    full_audit = None
    if ok and args.check_axioms:
        full_audit, audit_rc = audit_module_axioms(
            project_dir, lean_file, [], forbid_native_decide=args.forbid_native_decide
        )
        if audit_rc != 0:
            ok = False

    payload = {
        "ok": ok,
        "file": str(lean_file),
        "elapsed_s": round(elapsed, 3),
        "exit_code": rc,
        "has_sorry_warning": has_sorry_warn,
        "inline_axioms": inline_results,
        "full_axiom_audit": full_audit,
        "output": combined,
    }

    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        status_str = "PASS" if ok else "FAIL"
        print(f"[{status_str}] check {lean_file} ({elapsed:.2f}s)")
        if has_sorry_warn and not args.allow_sorry:
            print("  ERROR: declaration uses 'sorry' (strict failure; pass --allow-sorry to inspect drafts)")
        if combined:
            print(combined)
        if inline_results:
            print("Inline #print axioms check:")
            for row in inline_results:
                axs = ", ".join(row["axioms"]) if row["axioms"] else "(none)"
                note_str = f" — {'; '.join(row['notes'])}" if row["notes"] else ""
                print(f"  [{row['status']}] {row['theorem']}: [{axs}]{note_str}")
        if full_audit is not None:
            print()
            print_axiom_report(full_audit)

    return 0 if ok else 1


def cmd_build(args: argparse.Namespace) -> int:
    delegated = maybe_delegate_to_docker(args, "build")
    if delegated is not None:
        return delegated

    project_dir = resolve_project_dir(args.project_dir)
    rc, out, err, elapsed = run_lake(project_dir, ["build", *args.targets])
    combined = "\n".join(s for s in (out.strip(), err.strip()) if s)
    has_sorry_warn = bool(SORRY_WARN_RE.search(combined))
    ok = (rc == 0) and (args.allow_sorry or not has_sorry_warn)

    payload = {
        "ok": ok,
        "project_dir": str(project_dir),
        "targets": args.targets,
        "elapsed_s": round(elapsed, 3),
        "exit_code": rc,
        "has_sorry_warning": has_sorry_warn,
        "output": combined,
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        status_str = "PASS" if ok else "FAIL"
        target_label = " ".join(args.targets) if args.targets else "(default targets)"
        print(f"[{status_str}] lake build {target_label} ({elapsed:.2f}s)")
        if has_sorry_warn and not args.allow_sorry:
            print("  ERROR: build emitted 'declaration uses sorry' warning")
        if combined:
            print(combined)
    return 0 if ok else 1


def cmd_axioms(args: argparse.Namespace) -> int:
    delegated = maybe_delegate_to_docker(args, "axioms")
    if delegated is not None:
        return delegated

    project_dir = resolve_project_dir(args.project_dir)
    lean_file = resolve_lean_file(args.file, project_dir)
    if not lean_file.exists():
        print(f"ERROR: Lean file not found: {lean_file}", file=sys.stderr)
        return 2

    payload, rc = audit_module_axioms(
        project_dir,
        lean_file,
        args.theorems,
        forbid_native_decide=args.forbid_native_decide,
    )
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print_axiom_report(payload)
    return rc


def find_inventory_path() -> Path | None:
    candidates = [
        Path(os.environ.get("LEAN_INVENTORY_PATH", "")),
        REPO_ROOT / "resources/repos/InfraFormalization/results/lean_inventory.tsv",
        Path("/opt/infra-formalization/results/lean_inventory.tsv"),
    ]
    for p in candidates:
        if str(p) and p.is_file():
            return p
    return None


def find_infra_source_dir() -> Path | None:
    candidates = [
        REPO_ROOT / "resources/repos/InfraFormalization/lean/InfraFormalization",
        Path("/opt/infra-formalization/lean/InfraFormalization"),
    ]
    for p in candidates:
        if p.is_dir():
            return p
    return None


def cmd_search_infra(args: argparse.Namespace) -> int:
    try:
        rx = re.compile(args.pattern, re.IGNORECASE)
    except re.error as exc:
        print(f"ERROR: invalid regex {args.pattern!r}: {exc}", file=sys.stderr)
        return 2

    if args.source:
        src_dir = find_infra_source_dir()
        if src_dir is None:
            print("ERROR: InfraFormalization Lean sources not found.", file=sys.stderr)
            return 2
        hits = []
        for lean_path in sorted(src_dir.rglob("*.lean")):
            rel = str(lean_path.relative_to(src_dir))
            if args.module and args.module.lower() not in rel.lower():
                continue
            for lineno, line in enumerate(
                lean_path.read_text(encoding="utf-8", errors="replace").splitlines(), 1
            ):
                if rx.search(line):
                    hits.append({"file": rel, "line": lineno, "text": line.strip()})
                    if len(hits) >= args.limit:
                        break
            if len(hits) >= args.limit:
                break
        if args.json:
            print(json.dumps({"pattern": args.pattern, "mode": "source", "hits": hits}, indent=2))
        else:
            print(f"InfraFormalization source matches for /{args.pattern}/i (showing {len(hits)}, limit {args.limit}):")
            for h in hits:
                print(f"  {h['file']}:{h['line']}: {h['text']}")
        return 0

    inv_path = find_inventory_path()
    if inv_path is None:
        print("ERROR: InfraFormalization lean_inventory.tsv not found.", file=sys.stderr)
        return 2

    matches = []
    total_decls = 0
    total_theorems = 0
    for line in inv_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        cols = line.split("\t")
        if len(cols) < 4:
            continue
        kind, name, module, status = cols[0], cols[1], cols[2], cols[3]
        flags = cols[4] if len(cols) > 4 else ""
        deps = cols[5] if len(cols) > 5 else ""

        total_decls += 1
        if kind == "theorem":
            total_theorems += 1

        if args.kind != "all" and kind != args.kind:
            continue
        if args.module and args.module.lower() not in module.lower():
            continue
        if args.status != "all":
            if args.status in ("proved", "clean") and status != "clean":
                continue
            if args.status == "native" and status != "native":
                continue

        haystack = f"{name}\t{module}\t{deps}"
        if rx.search(haystack):
            matches.append(
                {
                    "kind": kind,
                    "name": name,
                    "module": module,
                    "status": status or "-",
                    "flags": flags,
                }
            )

    shown = matches[: args.limit]
    if args.json:
        print(
            json.dumps(
                {
                    "pattern": args.pattern,
                    "inventory": str(inv_path),
                    "total_declarations": total_decls,
                    "total_theorems": total_theorems,
                    "total_matches": len(matches),
                    "shown": shown,
                },
                indent=2,
            )
        )
    else:
        print(
            f"InfraFormalization inventory ({total_theorems} theorems / {total_decls} decls) — "
            f"{len(matches)} match(es) for /{args.pattern}/i (showing {len(shown)}):"
        )
        for m in shown:
            st_raw = m["status"]
            if st_raw == "clean":
                st = "PROVED"
            elif st_raw == "native":
                st = "NATIVE-DECIDE"
            else:
                st = m["kind"].upper()
            flag_str = f" [{m['flags']}]" if m["flags"] else ""
            print(f"  [{st}] {m['module']} :: {m['name']}{flag_str}")
    return 0


def cmd_info(args: argparse.Namespace) -> int:
    delegated = maybe_delegate_to_docker(args, "info")
    if delegated is not None:
        return delegated

    project_dir = resolve_project_dir(args.project_dir)
    lean_ver = subprocess.run(["lean", "--version"], capture_output=True, text=True).stdout.strip()
    lake_ver = subprocess.run(["lake", "--version"], capture_output=True, text=True).stdout.strip()
    inv_path = find_inventory_path()
    thm_total = thm_proved = thm_native = 0
    if inv_path:
        for line in inv_path.read_text(encoding="utf-8").splitlines():
            cols = line.split("\t")
            if len(cols) >= 4 and cols[0] == "theorem":
                thm_total += 1
                if cols[3] == "clean":
                    thm_proved += 1
                elif cols[3] == "native":
                    thm_native += 1

    payload = {
        "in_container": in_lean_container(),
        "lean_version": lean_ver,
        "lake_version": lake_ver,
        "infra_dir": os.environ.get("LEAN_INFRA_DIR", "/opt/infra-formalization/lean"),
        "project_dir": str(project_dir),
        "project_exists": (project_dir / "lakefile.toml").is_file(),
        "infra_theorems": {
            "total": thm_total,
            "proved": thm_proved,
            "native_decide": thm_native,
        },
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(f"Lean:  {lean_ver}")
        print(f"Lake:  {lake_ver}")
        print(f"Infra: {payload['infra_dir']} ({thm_total} theorems: {thm_proved} PROVED, {thm_native} PROVED-WITH-NATIVE-DECIDE)")
        print(f"Work:  {project_dir} (lakefile.toml present: {payload['project_exists']})")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="lean_check.py",
        description="Zero-host-install Lean 4 / Mathlib / InfraFormalization verification CLI.",
    )
    p.add_argument(
        "--image",
        default=DEFAULT_IMAGE,
        help=f"Docker image tag when invoked from host (default: {DEFAULT_IMAGE}).",
    )
    p.add_argument(
        "--project-dir",
        default=None,
        help="Path to Lake project directory (default: <repo>/formal).",
    )
    p.add_argument(
        "--print-docker",
        action="store_true",
        help="When invoked on host, print the exact docker run command without executing it.",
    )

    sub = p.add_subparsers(dest="subcommand", required=True)

    p_check = sub.add_parser("check", help="Type-check a single Lean file via `lake env lean`.")
    p_check.add_argument("file", help="Path to .lean file.")
    p_check.add_argument("--allow-sorry", action="store_true", help="Do not fail on sorry warnings (for drafting statements).")
    p_check.add_argument("--check-axioms", action="store_true", help="Also run full module axiom audit after checking.")
    p_check.add_argument("--forbid-native-decide", action="store_true", help="Fail if Lean.ofReduceBool / native_decide is used.")
    p_check.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    p_check.set_defaults(func=cmd_check)

    p_build = sub.add_parser("build", help="Run `lake build` in formal/.")
    p_build.add_argument("targets", nargs="*", help="Optional Lake targets (e.g. WolframGauge.SmokeTest).")
    p_build.add_argument("--allow-sorry", action="store_true", help="Do not fail on sorry warnings.")
    p_build.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    p_build.set_defaults(func=cmd_build)

    p_axioms = sub.add_parser(
        "axioms",
        help="Audit theorem axioms (strictly fails on sorryAx or unexpected non-standard axioms).",
    )
    p_axioms.add_argument("file", help="Path to .lean file (e.g. formal/WolframGauge/SmokeTest.lean).")
    p_axioms.add_argument(
        "theorems",
        nargs="*",
        help="Fully qualified theorem name(s). Omit to audit every theorem declared in the file.",
    )
    p_axioms.add_argument(
        "--forbid-native-decide",
        action="store_true",
        help="Also fail (exit 1) if a theorem depends on Lean.ofReduceBool / Lean.trustCompiler / native_decide.",
    )
    p_axioms.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    p_axioms.set_defaults(func=cmd_axioms)

    p_search = sub.add_parser(
        "search-infra",
        help="Search InfraFormalization's 1,758 theorems (2,920 declarations) or .lean sources.",
    )
    p_search.add_argument("pattern", help="Case-insensitive regex pattern.")
    p_search.add_argument(
        "--kind",
        default="all",
        choices=["all", "theorem", "def", "propdef", "structure", "inductive", "axiom", "opaque"],
        help="Filter inventory declarations by kind (default: all).",
    )
    p_search.add_argument("--module", default=None, help="Filter by module substring (e.g. DiscreteGaugeField, Knill).")
    p_search.add_argument(
        "--status",
        default="all",
        choices=["all", "proved", "clean", "native"],
        help="Filter theorem proof status in inventory (default: all).",
    )
    p_search.add_argument("--limit", type=int, default=30, help="Maximum hits to display (default: 30).")
    p_search.add_argument("--source", action="store_true", help="Grep InfraFormalization .lean source files instead of inventory.")
    p_search.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    p_search.set_defaults(func=cmd_search_infra)

    p_info = sub.add_parser("info", help="Print Lean/Lake/InfraFormalization toolchain info.")
    p_info.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    p_info.set_defaults(func=cmd_info)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
