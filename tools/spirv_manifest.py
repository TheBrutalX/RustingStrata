#!/usr/bin/env python3
"""CPU-only freshness check for the committed Vulkan SPIR-V artifacts (issue #87).

The committed `.spv` files came from an unidentified older `glslc`/shaderc toolchain. Available
compilers do not reproduce their bytes, and regenerating them regresses `vulkan_type_matrix`, so
byte-exact regeneration is not a usable merge gate. This tool instead records a reviewed provenance
contract in `src/vulkan/spv/manifest.json`: for each direct `*.comp` root, the raw SHA-256 of that
root and of its full recursive literal-include closure, plus the SHA-256 of the committed `.spv`.
A `*_nofp64.spv`, `*_nofp16.spv` or `gemm_f_mm_f16.spv` variant of an existing root is recorded
with its define (NO_FP64, NO_FP16 or F16_ACC) and its own artifact hash (upstream's `gen_spirv.sh`
generates those for devices without shaderFloat64/shaderFloat16 and the f16 accumulator).

It never invokes a compiler or a GPU and never writes a `.spv` file. `update` bootstraps the manifest
from the tree as it stands; `check` fails closed if any source, include, artifact, generator recipe
or inventory entry differs. Manifest refreshes must be explicit and reviewed beside artifact
changes: this is a source/artifact correspondence check, not proof of semantic equivalence.

    python3 tools/spirv_manifest.py check [--root DIR]
    python3 tools/spirv_manifest.py update [--root DIR]
"""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

VERSION = 1
SHADER_DIR = "src/vulkan/shaders"
SPV_DIR = "src/vulkan/spv"
MANIFEST = "src/vulkan/spv/manifest.json"
GENERATOR = "tools/gen_spirv.sh"
# Upstream generates extra artifacts per selected shader with `-DNO_FP64` (NO_FP64), `-DNO_FP16`
# (NO_FP16, plus NO_FP64 for the double-using kernels) and `-DF16_ACC` (gemm_f_mm_f16). A variant
# is not an orphan: the manifest records its root and define.
VARIANT_SUFFIXES = {
    "_nofp64": "NO_FP64",
    "_nofp16": "NO_FP16",
    "_f16": "F16_ACC",
}
# Backwards-compatible aliases for the original single-variant manifest.
VARIANT_SUFFIX = "_nofp64"
VARIANT_DEFINE = "NO_FP64"


def variant_info(stem):
    """The `.comp` stem and define a generated variant's artifact stem maps to, or (None, None)."""
    for suffix, define in VARIANT_SUFFIXES.items():
        if stem.endswith(suffix):
            return stem[: -len(suffix)], define
    return None, None


def variant_root(stem):
    """The `.comp` stem a generated variant is built from, or None."""
    return variant_info(stem)[0]

INCLUDE_RE = re.compile(r"^\s*#\s*include\b(.*)$")
QUOTED_RE = re.compile(r'^\s*"([^"\r\n]+)"')
ANGLE_RE = re.compile(r"^\s*<([^>\r\n]+)>")


class ManifestError(Exception):
    """An unresolvable shader dependency or an unusable tree."""


def sha256_file(path):
    """SHA-256 of the raw bytes of ``path`` (no normalization, no decoding)."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _within(path, parent):
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def parse_include(line):
    """Return the target of a literal ``#include`` line, or fail closed.

    Anything that is not a quoted or angle-bracketed literal (macros, concatenations,
    empty directives) is rejected: silently dropping a dependency would make the manifest
    unsound. The generator (tools/gen_spirv.sh) runs from the shader directory, so both
    literal forms are resolved the same way there.
    """
    match = INCLUDE_RE.match(line)
    if not match:
        raise ManifestError(f"not an include directive: {line!r}")
    quoted = QUOTED_RE.match(match.group(1))
    if quoted:
        return quoted.group(1)
    angled = ANGLE_RE.match(match.group(1))
    if angled:
        return angled.group(1)
    raise ManifestError(f"unsupported dynamic include: {line.strip()!r}")


def source_closure(source_path, shader_base):
    """Map every source in the recursive include closure of ``source_path`` to its hash.

    Keys are POSIX paths relative to ``shader_base``. An include is resolved relative to the
    including file first, then to the shader directory (the generator's working directory).
    Missing, out-of-tree and dynamic includes are errors; a visited set makes this deterministic
    and detects cycles instead of looping forever.
    """
    base = Path(shader_base).resolve()
    result = {}

    def visit(path, chain):
        resolved = Path(path).resolve()
        if not resolved.is_file():
            raise ManifestError(f"missing source {resolved}")
        if not _within(resolved, base):
            raise ManifestError(f"out-of-tree source {resolved}")
        rel = resolved.relative_to(base).as_posix()
        # Check the active chain first: a file already in `result` via a different
        # branch is a legitimate repeated include (DAG), but a file in `chain` is a
        # real cycle on the current path. Reversing these two turns the cycle error
        # into an unreachable dedupe return.
        if rel in chain:
            raise ManifestError(f"include cycle: {' -> '.join(chain + [rel])}")
        if rel in result:
            return
        data = resolved.read_bytes()
        result[rel] = hashlib.sha256(data).hexdigest()
        for line in data.decode("utf-8", errors="replace").splitlines():
            if not INCLUDE_RE.match(line):
                continue
            target = parse_include(line)
            found = None
            for candidate in (resolved.parent / target, base / target):
                candidate = candidate.resolve()
                if not _within(candidate, base):
                    raise ManifestError(f"{rel}: out-of-tree include {target!r}")
                if candidate.is_file():
                    found = candidate
                    break
            if found is None:
                raise ManifestError(f"{rel}: missing include {target!r}")
            visit(found, chain + [rel])

    visit(source_path, [])
    return result


def direct_files(directory, suffix):
    """Sorted names of the direct ``*suffix`` files of a directory (not recursive)."""
    if not directory.is_dir():
        return []
    return sorted(p.name for p in directory.iterdir() if p.is_file() and p.name.endswith(suffix))


def build_manifest(root):
    """Build a manifest from the current tree. Reads `.spv`; never writes one."""
    root = Path(root)
    shaders = root / SHADER_DIR
    artifacts = root / SPV_DIR
    generator = root / GENERATOR
    if not shaders.is_dir():
        raise ManifestError(f"missing shader directory {shaders}")
    if not artifacts.is_dir():
        raise ManifestError(f"missing SPIR-V directory {artifacts}")
    if not generator.is_file():
        raise ManifestError(f"missing generator recipe {generator}")

    modules = {}
    for name in direct_files(shaders, ".comp"):
        stem = name[: -len(".comp")]
        sources = source_closure(shaders / name, shaders)
        artifact = artifacts / (stem + ".spv")
        if not artifact.is_file():
            raise ManifestError(f"missing committed SPIR-V for {name}: {artifact}")
        modules[stem] = {
            "root": name,
            "sources": sources,
            "spv_sha256": sha256_file(artifact),
        }
    # Generated variants share their root's include closure but have their own artifact and define.
    for artifact_name in direct_files(artifacts, ".spv"):
        stem = artifact_name[: -len(".spv")]
        base, define = variant_info(stem)
        if base is None or stem in modules or not (shaders / (base + ".comp")).is_file():
            continue
        sources = source_closure(shaders / (base + ".comp"), shaders)
        modules[stem] = {
            "root": base + ".comp",
            "define": define,
            "sources": sources,
            "spv_sha256": sha256_file(artifacts / artifact_name),
        }
    return {
        "version": VERSION,
        "generator": GENERATOR,
        "generator_sha256": sha256_file(generator),
        "shader_dir": SHADER_DIR,
        "spv_dir": SPV_DIR,
        "modules": modules,
    }


def write_manifest(root):
    """Explicitly (re)write the manifest. This is the only file this tool creates."""
    root = Path(root)
    manifest = build_manifest(root)
    path = root / MANIFEST
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def check(root):
    """Return a list of freshness problems; an empty list means the tree is fresh.

    This function is deliberately pure: no compiler, GPU, network or writes. Callers can use
    it from tests with a temporary tree.
    """
    root = Path(root)
    errors = []
    path = root / MANIFEST
    if not path.is_file():
        return [f"missing {MANIFEST}: run `python3 tools/spirv_manifest.py update` and review the diff"]
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        return [f"cannot read {MANIFEST}: {e}"]
    if not isinstance(manifest, dict):
        return [f"{MANIFEST}: expected a JSON object"]
    if manifest.get("version") != VERSION:
        return [f"{MANIFEST}: version {manifest.get('version')!r} != {VERSION}"]

    generator = root / GENERATOR
    if not generator.is_file():
        errors.append(f"missing generator recipe {GENERATOR}")
    else:
        recorded = manifest.get("generator_sha256")
        actual = sha256_file(generator)
        if recorded != actual:
            errors.append(
                f"{GENERATOR}: sha256 {actual} != recorded {recorded}; "
                "refresh the manifest explicitly after reviewing the recipe change"
            )
    for key, expected in (("generator", GENERATOR), ("shader_dir", SHADER_DIR), ("spv_dir", SPV_DIR)):
        if manifest.get(key) != expected:
            errors.append(f"{MANIFEST}: {key} {manifest.get(key)!r} != {expected!r}")

    modules = manifest.get("modules")
    if not isinstance(modules, dict):
        errors.append(f"{MANIFEST}: modules is not a JSON object")
        return errors

    shaders = root / SHADER_DIR
    artifacts = root / SPV_DIR
    if not shaders.is_dir():
        errors.append(f"missing shader directory {SHADER_DIR}")
    if not artifacts.is_dir():
        errors.append(f"missing SPIR-V directory {SPV_DIR}")
    roots = {n[: -len(".comp")] for n in direct_files(shaders, ".comp")}
    spvs = {n[: -len(".spv")] for n in direct_files(artifacts, ".spv")}
    recorded = set(modules)
    # A variant is legitimate only when its base `.comp` exists; otherwise it is an orphan.
    variants = {}
    for stem in spvs:
        base, define = variant_info(stem)
        if base is not None and base in roots and stem not in roots:
            variants[stem] = (base, define)

    # Inventory equality: a module needs its root, its artifact and its manifest entry, and
    # nothing may exist without the other two. A variant's root is its base `.comp`.
    for stem in sorted(roots - spvs):
        errors.append(f"module {stem!r}: {stem}.comp has no committed {stem}.spv")
    for stem in sorted(spvs - roots - set(variants)):
        errors.append(f"module {stem!r}: orphan {stem}.spv has no .comp root")
    for stem in sorted(roots - recorded):
        errors.append(f"module {stem!r}: {stem}.comp has no manifest entry")
    for stem in sorted(spvs - recorded):
        errors.append(f"module {stem!r}: {stem}.spv has no manifest entry")
    for stem in sorted(recorded - roots - set(variants)):
        errors.append(f"module {stem!r}: manifest entry has no .comp root")
    for stem in sorted(recorded - spvs):
        errors.append(f"module {stem!r}: manifest entry has no committed .spv")

    for stem in sorted((roots | set(variants)) & spvs & recorded):
        entry = modules[stem]
        if not isinstance(entry, dict):
            errors.append(f"module {stem!r}: manifest entry is not a JSON object")
            continue
        (base, define) = variants[stem] if stem in variants else (stem, None)
        name = base + ".comp"
        if entry.get("root") != name:
            errors.append(f"module {stem!r}: manifest root {entry.get('root')!r} != {name!r}")
        if stem in variants and entry.get("define") != define:
            errors.append(
                f"module {stem!r}: define {entry.get('define')!r} != {define!r}"
            )
        try:
            sources = source_closure(shaders / name, shaders)
        except ManifestError as e:
            errors.append(f"module {stem!r}: {e}")
            continue
        want = entry.get("sources")
        if not isinstance(want, dict):
            errors.append(f"module {stem!r}: manifest sources is not a JSON object")
            continue
        for rel in sorted(set(want) - set(sources)):
            errors.append(f"module {stem!r}: recorded source {rel!r} is no longer a dependency")
        for rel in sorted(set(sources) - set(want)):
            errors.append(f"module {stem!r}: new include dependency {rel!r} is not in the manifest")
        for rel in sorted(set(sources) & set(want)):
            if want[rel] != sources[rel]:
                errors.append(
                    f"module {stem!r}: {rel} changed (sha256 {sources[rel]} != recorded {want[rel]})"
                )
        artifact = artifacts / (stem + ".spv")
        try:
            actual = sha256_file(artifact)
        except OSError as e:
            errors.append(f"module {stem!r}: cannot read {artifact}: {e}")
            continue
        if actual != entry.get("spv_sha256"):
            errors.append(
                f"module {stem!r}: {stem}.spv changed "
                f"(sha256 {actual} != recorded {entry.get('spv_sha256')})"
            )
    return errors


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (
        ("check", "verify the tree against the committed manifest (read-only)"),
        ("update", "rebuild the manifest from the current tree (review the diff)"),
    ):
        command = commands.add_parser(name, help=help_text)
        command.add_argument("--root", default=".", help="repository root (default: current directory)")
    args = parser.parse_args(argv)
    root = Path(args.root)

    if args.command == "update":
        try:
            path = write_manifest(root)
        except (ManifestError, OSError) as e:
            print(f"SPIR-V manifest update FAILED: {e}", file=sys.stderr)
            return 1
        modules = json.loads(path.read_text(encoding="utf-8"))["modules"]
        print(f"wrote {path} ({len(modules)} modules); no .spv file was changed")
        return 0

    errors = check(root)
    if errors:
        print(f"SPIR-V manifest check FAILED ({len(errors)} problem(s)):", file=sys.stderr)
        for error in errors:
            print(f"  - {error}", file=sys.stderr)
        return 1
    manifest = json.loads((root / MANIFEST).read_text(encoding="utf-8"))
    print(f"SPIR-V manifest OK: {len(manifest['modules'])} modules, no glslc or GPU needed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
