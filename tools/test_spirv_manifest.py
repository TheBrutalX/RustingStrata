#!/usr/bin/env python3
"""Regression tests for the CPU-only SPIR-V manifest checker (issue #87).

    python3 tools/test_spirv_manifest.py

Every fixture is a temporary tree: no compiler, GPU, model or committed `.spv` is touched.
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.dont_write_bytecode = True  # importing the sibling tool must not litter the checkout

from spirv_manifest import (
    MANIFEST,
    SPV_DIR,
    ManifestError,
    check,
    main,
    write_manifest,
)

ROOT = Path(__file__).resolve().parent.parent

A_COMP = b'#version 320 es\n#include "common.glsl"\nvoid main() {}\n'
COMMON = b'// shared\n#include "tq.glsl"\n'
TQ = b'// quantizer tables\n'
ARTIFACT = b"\x03\x02\x23\x07committed bytes\x00"
GENERATOR = b"#!/bin/sh\n# fixture generator\n"


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


class SpirvManifestTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.shaders = self.root / "src/vulkan/shaders"
        self.artifacts = self.root / SPV_DIR
        write(self.shaders / "a.comp", A_COMP)
        write(self.shaders / "common.glsl", COMMON)
        write(self.shaders / "tq.glsl", TQ)
        write(self.artifacts / "a.spv", ARTIFACT)
        write(self.root / "tools/gen_spirv.sh", GENERATOR)
        self.manifest = write_manifest(self.root)

    def errors(self):
        return check(self.root)

    def assertFailsContaining(self, fragment):
        problems = self.errors()
        self.assertTrue(
            any(fragment in p for p in problems),
            f"expected a problem containing {fragment!r}, got {problems!r}",
        )
        return problems

    def test_real_tree_is_fresh(self):
        self.assertEqual(check(ROOT), [], "the committed tree must be fresh at bootstrap")

    def test_unchanged_fixture_is_fresh(self):
        self.assertEqual(self.errors(), [])

    def test_changed_root_source_fails_without_touching_artifact(self):
        write(self.shaders / "a.comp", A_COMP + b"// stale root edit\n")
        self.assertFailsContaining("a.comp changed")

    def test_changed_direct_include_fails(self):
        write(self.shaders / "common.glsl", COMMON + b"// stale include edit\n")
        self.assertFailsContaining("common.glsl changed")

    def test_changed_transitive_include_fails(self):
        # a.comp -> common.glsl -> tq.glsl: the closure must be recursive.
        write(self.shaders / "tq.glsl", TQ + b"// stale transitive edit\n")
        self.assertFailsContaining("tq.glsl changed")

    def test_new_module_fails_until_manifest_and_artifact_agree(self):
        write(self.shaders / "b.comp", A_COMP)
        problems = self.assertFailsContaining("no committed b.spv")
        self.assertTrue(any("no manifest entry" in p for p in problems), problems)
        write(self.artifacts / "b.spv", ARTIFACT)
        self.assertFailsContaining("no manifest entry")

    def test_nofp64_variant_of_a_root_is_tracked(self):
        # Upstream 1.8.3's generator emits a second artifact from the same .comp with -DNO_FP64.
        variant = self.artifacts / "a_nofp64.spv"
        write(variant, ARTIFACT + b"fp64-free")
        self.assertFailsContaining("a_nofp64.spv has no manifest entry")
        write_manifest(self.root)
        self.assertEqual(self.errors(), [], "the generated variant must be fresh after an explicit refresh")
        entry = json.loads(self.manifest.read_text())["modules"]["a_nofp64"]
        self.assertEqual(entry["root"], "a.comp")
        self.assertEqual(entry["define"], "NO_FP64")
        write(variant, ARTIFACT + b"rebuilt")
        self.assertFailsContaining("a_nofp64.spv changed")
        write(variant, ARTIFACT + b"fp64-free")
        write_manifest(self.root)
        data = json.loads(self.manifest.read_text())
        data["modules"]["a_nofp64"]["define"] = "OTHER"
        self.manifest.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
        self.assertFailsContaining("define 'OTHER' != 'NO_FP64'")

    def test_nofp16_and_f16_variants_are_tracked(self):
        write(self.artifacts / "a_nofp16.spv", ARTIFACT + b"fp16-free")
        write(self.artifacts / "a_f16.spv", ARTIFACT + b"f16-acc")
        problems = self.errors()
        self.assertTrue(any("a_nofp16.spv has no manifest entry" in p for p in problems), problems)
        write_manifest(self.root)
        self.assertEqual(self.errors(), [])
        modules = json.loads(self.manifest.read_text())["modules"]
        self.assertEqual(modules["a_nofp16"]["root"], "a.comp")
        self.assertEqual(modules["a_nofp16"]["define"], "NO_FP16")
        self.assertEqual(modules["a_f16"]["define"], "F16_ACC")
        write(self.artifacts / "a_nofp16.spv", ARTIFACT + b"rebuilt")
        self.assertFailsContaining("a_nofp16.spv changed")

    def test_removed_module_fails_until_manifest_and_artifact_agree(self):
        (self.shaders / "a.comp").unlink()
        problems = self.assertFailsContaining("orphan a.spv")
        self.assertTrue(any("no .comp root" in p and "manifest" in p for p in problems), problems)
        (self.artifacts / "a.spv").unlink()
        self.assertFailsContaining("manifest entry has no .comp root")

    def test_missing_include_fails(self):
        write(self.shaders / "a.comp", b'#version 320 es\n#include "gone.glsl"\n')
        self.assertFailsContaining("missing include")

    def test_out_of_tree_include_fails(self):
        write(self.root / "outside.glsl", b"// must not be a dependency\n")
        write(self.shaders / "a.comp", b'#version 320 es\n#include "../outside.glsl"\n')
        self.assertFailsContaining("out-of-tree include")

    def test_dynamic_include_fails(self):
        write(self.shaders / "a.comp", b'#version 320 es\n#include SOME_MACRO\n')
        self.assertFailsContaining("unsupported dynamic include")

    def test_include_cycle_fails_closed_without_partial_output(self):
        # a.comp -> b.glsl -> a.comp: the back edge is a real cycle on the active
        # path, not a repeated include from a different branch, so it must fail.
        manifest_before = self.manifest.read_bytes()
        artifact_before = (self.artifacts / "a.spv").read_bytes()
        write(self.shaders / "a.comp", b'#version 320 es\n#include "b.glsl"\n')
        write(self.shaders / "b.glsl", b'// back edge\n#include "a.comp"\n')

        # check() is pure: it reports the cycle on the root module and writes nothing.
        problems = self.assertFailsContaining("include cycle")
        self.assertTrue(
            any("a.comp" in p for p in problems),
            f"cycle problem must name the root module, got {problems!r}",
        )
        self.assertEqual(self.manifest.read_bytes(), manifest_before)
        self.assertEqual((self.artifacts / "a.spv").read_bytes(), artifact_before)

        # write_manifest() builds fully before writing: a failed build must not
        # overwrite an existing manifest with a partial one.
        with self.assertRaises(ManifestError) as ctx:
            write_manifest(self.root)
        self.assertIn("include cycle", str(ctx.exception))
        self.assertEqual(self.manifest.read_bytes(), manifest_before)

        # On a fresh tree that never had a manifest, a failed update leaves none.
        fresh = self.root / "fresh-cycle"
        write(fresh / "src/vulkan/shaders/a.comp", b'#include "b.glsl"\n')
        write(fresh / "src/vulkan/shaders/b.glsl", b'#include "a.comp"\n')
        write(fresh / SPV_DIR / "a.spv", ARTIFACT)
        write(fresh / "tools/gen_spirv.sh", GENERATOR)
        with self.assertRaises(ManifestError):
            write_manifest(fresh)
        self.assertFalse((fresh / MANIFEST).exists())

    def test_repeated_include_dag_is_fresh(self):
        # a.comp includes common.glsl and tq.glsl directly; common.glsl also includes
        # tq.glsl. Reaching tq.glsl twice via different branches is a DAG, not a cycle.
        write(self.shaders / "a.comp", b'#include "common.glsl"\n#include "tq.glsl"\n')
        write_manifest(self.root)
        self.assertEqual(self.errors(), [])
        data = json.loads(self.manifest.read_text(encoding="utf-8"))
        self.assertEqual(
            set(data["modules"]["a"]["sources"]), {"a.comp", "common.glsl", "tq.glsl"}
        )

    def test_changed_artifact_fails(self):
        write(self.artifacts / "a.spv", ARTIFACT + b"stale")
        self.assertFailsContaining("a.spv changed")

    def test_changed_generator_recipe_fails(self):
        write(self.root / "tools/gen_spirv.sh", GENERATOR + b"echo changed\n")
        self.assertFailsContaining("gen_spirv.sh")

    def test_missing_manifest_fails(self):
        self.manifest.unlink()
        self.assertFailsContaining("missing src/vulkan/spv/manifest.json")

    def test_update_preserves_artifact_bytes(self):
        write(self.shaders / "tq.glsl", TQ + b"// new table\n")
        write(self.artifacts / "a.spv", ARTIFACT + b"other")
        before = (self.artifacts / "a.spv").read_bytes()
        write_manifest(self.root)
        self.assertEqual((self.artifacts / "a.spv").read_bytes(), before)
        self.assertEqual(check(self.root), [])

    def test_manifest_is_sorted_and_versioned(self):
        data = json.loads(self.manifest.read_text(encoding="utf-8"))
        self.assertEqual(data["version"], 1)
        self.assertEqual(set(data["modules"]), {"a"})
        self.assertEqual(
            set(data["modules"]["a"]["sources"]), {"a.comp", "common.glsl", "tq.glsl"}
        )

    def test_cli_exit_codes(self):
        self.assertEqual(main(["check", "--root", str(self.root)]), 0)
        write(self.shaders / "a.comp", A_COMP + b"// stale\n")
        self.assertEqual(main(["check", "--root", str(self.root)]), 1)
        self.assertEqual(main(["update", "--root", str(self.root)]), 0)
        self.assertEqual(check(self.root), [])


if __name__ == "__main__":
    unittest.main()
