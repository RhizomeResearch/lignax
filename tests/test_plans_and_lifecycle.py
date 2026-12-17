"""Layer 3 paths, QuantPlan, PlanManifest, explain, lifecycle, templates, roles, PRNG, and HBM memory tests."""

from __future__ import annotations

import functools
import json
from pathlib import Path
from typing import Any, cast

import jax
import jax.numpy as jnp
import jax.tree_util as jtu
import numpy as np
import pytest
from tests.conftest import (
    FlattenedContainer,
    MockConv2d,
    MockLinear,
    MockLoRALinear,
    MockNorm,
    build_npy_stream,
    make_mock_vit,
    make_stacked_model,
    partition_tree_with_none,
)

import lignax
from lignax import (
    And,
    Block,
    Encoding,
    FakeQuantized,
    LearnedQuantizer,
    ManifestEntry,
    MaxNdim,
    MinNdim,
    MinSize,
    Not,
    Or,
    PartitionedNodeError,
    Pattern,
    PlanCompatibilityError,
    PlanManifest,
    QArray,
    QSpec,
    QuantPlan,
    Rule,
    ScaleLevel,
    StaticQuantizer,
    Tensor,
    TypeQualname,
    absmax,
    apply_plan,
    compile_plan,
    convert,
    converted_template,
    decay_mask,
    deserialise_filter_spec,
    explain,
    extract_manifest,
    fixed,
    formats,
    leaf_roles,
    learned,
    pack_tree,
    per_channel_linear,
    prepare,
    prepared_template,
    presets,
    quantize,
    resolve,
    roles,
    storage_bits,
    strip,
    trainable_mask,
    unpack_tree,
    verify_plan_compatibility,
    with_compute_dtype,
)
from lignax.paths import (
    derive_leaf_key,
    iter_tree_leaves,
    key_path_to_str,
    map_tree_leaves,
    match_glob,
)


class TestPathCodecGlobsAndPlanSerialization:
    def test_canonical_path_encoding_and_glob_matching(self) -> None:
        assert key_path_to_str(()) == ""
        assert (
            key_path_to_str(
                (
                    jtu.GetAttrKey("blocks"),
                    jtu.SequenceKey(0),
                    jtu.GetAttrKey("a.b\\c"),
                    jtu.FlattenedIndexKey(2),
                )
            )
            == "blocks.0.a\\.b\\\\c.#2"
        )
        # DictKey raw-string escaping rules before escaping \ and .
        assert key_path_to_str((jtu.DictKey(""),)) == "\\s"
        assert key_path_to_str((jtu.DictKey("0"),)) == "\\s0"
        assert key_path_to_str((jtu.DictKey("-42"),)) == "\\s-42"
        assert key_path_to_str((jtu.DictKey("#0"),)) == "\\s#0"
        assert key_path_to_str((jtu.DictKey("\\sfoo"),)) == "\\s\\\\sfoo"
        assert key_path_to_str((jtu.DictKey("\\i3"),)) == "\\s\\\\i3"
        assert key_path_to_str((jtu.DictKey("a.b"),)) == "a\\.b"
        assert key_path_to_str((jtu.DictKey(3),)) == "\\i3"

        # DictKey(bool) and unsupported keys raise TypeError
        with pytest.raises(TypeError, match="DictKey\\(bool\\)"):
            key_path_to_str((jtu.DictKey(True),))
        with pytest.raises(TypeError, match="Unsupported DictKey"):
            key_path_to_str((jtu.DictKey((1, 2)),))

        # Segment-aware glob matching (splitting only on unescaped dots)
        assert match_glob("blocks.0.qkv.weight", "blocks.*.qkv.weight")
        assert match_glob("blocks.0.qkv.weight", "blocks.**.weight")
        assert match_glob("blocks.weight", "blocks.**.weight")
        assert match_glob("blocks.0.fc1.weight", "blocks.*.fc*.weight")
        assert not match_glob(
            "blocks.0.FC1.weight", "blocks.*.fc*.weight"
        )  # fnmatchcase is case-sensitive
        assert match_glob("a\\.b.weight", "a\\.b.*")
        assert not match_glob("a\\.b.weight", "a.b.*")
        assert match_glob("", "**")
        assert match_glob("", "")
        assert not match_glob("", "*")
        # Multi-** backtracking, trailing **, escaped dots with **, and fnmatch bracket semantics
        assert match_glob("a.b.b.c", "a.**.b.**.c")
        assert match_glob("a.x.b.y.b.z", "a.**.b.z")
        assert not match_glob("a.x.b.y.c", "a.**.b.z")
        assert match_glob("a.b.c", "a.**")
        assert match_glob("a", "a.**")
        assert match_glob("a\\.b.mid.c", "a\\.b.**.c")
        assert match_glob("a", "[a]")
        assert not match_glob("[a]", "[a]")

        # Incremental path encoding matches key_path_to_str even for empty GetAttrKey("")
        class _EmptyAttrBox:
            def __init__(self, child: Any) -> None:
                self.child = child

        jtu.register_pytree_with_keys(
            _EmptyAttrBox,
            lambda n: ([(jtu.GetAttrKey(""), n.child)], None),
            lambda _aux, cs: _EmptyAttrBox(next(iter(cs))),
            lambda n: ([n.child], None),
        )
        box = _EmptyAttrBox({"w": jnp.ones((2,), dtype=jnp.float32)})
        walked = list(iter_tree_leaves(box))
        assert len(walked) == 1
        kp, path, _leaf, _anc = walked[0]
        assert path == key_path_to_str(kp) == ".w"
        mapped_paths: list[str] = []
        map_tree_leaves(
            box, lambda _kp, p, leaf, _anc: (mapped_paths.append(p), leaf)[1]
        )
        assert mapped_paths == [".w"]

    def test_recursive_ancestors_nested_wrappers_and_plan_json_roundtrip(self) -> None:
        linear_qn = f"{MockLinear.__module__}.{MockLinear.__qualname__}"
        lora_qn = f"{MockLoRALinear.__module__}.{MockLoRALinear.__qualname__}"
        flat_qn = f"{FlattenedContainer.__module__}.{FlattenedContainer.__qualname__}"

        # Nested wrapper LoRALinear(base=Linear) inside FlattenedIndexKey container + standalone quantizer
        sq = StaticQuantizer(
            scale=jnp.ones((1, 1), dtype=jnp.float32),
            zero_point=None,
            global_scale=None,
            spec=QSpec(
                Encoding(formats.get("int8"), (ScaleLevel(Tensor(), "float32", True),)),
                fixed,
            ),
        )
        tree = FlattenedContainer(
            (
                MockLoRALinear(
                    base=MockLinear(
                        weight=jnp.ones((8, 16), dtype=jnp.float32),
                        bias=jnp.zeros((8,), dtype=jnp.float32),
                    ),
                    lora_a=jnp.ones((4, 16), dtype=jnp.float32),
                    lora_b=jnp.ones((8, 4), dtype=jnp.float32),
                ),
                sq,
            )
        )

        # Declarative predicates + combinators + type_cls -> type_qualname JSON round-trip (zero importlib)
        pred = And(
            (
                Pattern("#0.**"),
                TypeQualname(linear_qn),
                MinNdim(2),
                MaxNdim(2),
                MinSize(64),
                Not(Or((Pattern("**.lora_*"),))),
            )
        )
        plan = QuantPlan(
            [
                Rule(type_cls=MockLinear, predicate=pred, spec=presets.w4_per_channel),
                Rule(
                    type_qualname=lora_qn,
                    pattern="**.lora_*",
                    spec=presets.w8_per_channel,
                ),
                Rule(type_qualname=flat_qn, max_ndim=1, skip=True),
            ]
        )
        reloaded_plan = QuantPlan.from_dict(plan.to_dict())
        assert reloaded_plan.rules[0].type_qualname == linear_qn
        assert reloaded_plan.rules[0].type_cls is None

        m1 = compile_plan(tree, plan)
        m2 = compile_plan(tree, reloaded_plan)
        assert m1.fingerprint() == m2.fingerprint()
        assert "#0.base.weight" in m1.entries
        assert "#0.lora_a" in m1.entries
        assert "#0.lora_b" in m1.entries
        assert "#0.base.bias" not in m1.entries
        # Standalone quantizer classified as non-float and never wrapped
        assert "#1" not in m1.entries

        # where= callable works in-memory, cannot be serialized (names offending rule index)
        plan_where = QuantPlan(
            [
                Rule(
                    where=lambda p, _l: p.endswith("weight"),
                    spec=presets.w8_per_channel,
                )
            ]
        )
        assert "#0.base.weight" in compile_plan(tree, plan_where).entries
        with pytest.raises(TypeError, match="Rule\\[0\\]"):
            plan_where.to_dict()

        # Or O(1) exact-path fast-path preserves semantics, equality, hash, and JSON
        or_exact = Or(
            (
                Pattern("blocks.0.qkv.weight"),
                Pattern("a\\.b.weight"),
                Pattern(""),
            )
        )
        assert or_exact._exact_paths == frozenset(
            {"blocks.0.qkv.weight", "a\\.b.weight", ""}
        )
        assert or_exact._fallback == ()
        assert or_exact.matches("blocks.0.qkv.weight", (4, 4), ())
        assert or_exact.matches("a\\.b.weight", (4, 4), ())
        assert or_exact.matches("", (), ())
        assert not or_exact.matches("a.b.weight", (4, 4), ())
        assert not or_exact.matches("blocks.1.qkv.weight", (4, 4), ())

        or_mixed = Or(
            (
                Pattern("blocks.0.qkv.weight"),
                Pattern("blocks.*.fc?.weight"),
                Pattern("head.[ab]"),
                Pattern("**.proj.weight"),
                MinNdim(3),
            )
        )
        assert or_mixed._exact_paths == frozenset({"blocks.0.qkv.weight"})
        assert len(or_mixed._fallback) == 4
        assert or_mixed.matches("blocks.0.qkv.weight", (4, 4), ())
        assert or_mixed.matches("blocks.2.fc1.weight", (4, 4), ())
        assert or_mixed.matches("head.a", (4,), ())
        assert or_mixed.matches("deep.layer.proj.weight", (4, 4), ())
        assert or_mixed.matches("other", (2, 2, 2), ())
        assert not or_mixed.matches("other", (4, 4), ())

        or_reloaded = Or.from_dict(or_mixed.to_dict())
        assert or_reloaded == or_mixed
        assert hash(or_reloaded) == hash(or_mixed)
        assert or_reloaded.to_dict() == or_mixed.to_dict()

        # Rule & QuantPlan validation errors
        with pytest.raises(ValueError, match="exactly one"):
            Rule(spec=presets.w8_per_channel, skip=True)
        with pytest.raises(ValueError, match="exactly one"):
            Rule()
        with pytest.raises(ValueError, match="disagrees"):
            Rule(type_cls=MockLinear, type_qualname="wrong.Qual", skip=True)
        with pytest.raises(ValueError, match="maximum allowed rules"):
            QuantPlan([Rule(pattern="x", skip=True, allow_empty=True)] * 1001)
        with pytest.raises(ValueError, match="schema_version"):
            QuantPlan.from_dict({"schema_version": 2, "rules": [], "default": None})
        with pytest.raises(ValueError, match="Unknown predicate kind"):
            QuantPlan.from_dict(
                {
                    "schema_version": 1,
                    "rules": [
                        {
                            "pattern": None,
                            "type_qualname": None,
                            "min_ndim": None,
                            "max_ndim": None,
                            "min_size": None,
                            "predicate": {"kind": "bogus"},
                            "spec": None,
                            "skip": True,
                            "allow_empty": True,
                        }
                    ],
                    "default": None,
                }
            )

        # Predicate, Rule, QuantPlan, ManifestEntry, PlanManifest, and API validation paths
        bad: Any = "bad"
        with pytest.raises(ValueError, match="glob must be a str"):
            Pattern(cast(Any, 123))
        with pytest.raises(ValueError, match="non-empty str"):
            TypeQualname("")
        with pytest.raises(ValueError, match="non-negative int"):
            MinNdim(-1)
        with pytest.raises(ValueError, match="sequence of predicates"):
            And(bad)
        with pytest.raises(ValueError, match="Invalid predicate in And"):
            And((bad,))
        with pytest.raises(ValueError, match="Invalid predicate in Not"):
            Not(bad)
        with pytest.raises(ValueError, match="skip and Rule.allow_empty"):
            Rule(skip=cast(Any, 1))
        with pytest.raises(ValueError, match="Rule.spec"):
            Rule(spec=bad)
        with pytest.raises(ValueError, match="Rule.pattern"):
            Rule(pattern=cast(Any, 123), skip=True)
        with pytest.raises(ValueError, match="Rule.type_cls"):
            Rule(type_cls=cast(Any, "not_a_type"), skip=True)
        with pytest.raises(ValueError, match="Rule.predicate"):
            Rule(predicate=bad, skip=True)
        with pytest.raises(ValueError, match="Rule.where"):
            Rule(where=bad, skip=True)
        with pytest.raises(ValueError, match="sequence of Rule"):
            QuantPlan(bad)
        with pytest.raises(ValueError, match="elements must be Rule"):
            QuantPlan([bad])
        with pytest.raises(ValueError, match="QuantPlan.default"):
            QuantPlan([], default=bad)
        with pytest.raises(ValueError, match="must be a list"):
            QuantPlan.from_dict({"schema_version": 1, "rules": "bad", "default": None})
        with pytest.raises(ValueError, match="must be an Encoding"):
            ManifestEntry(bad, (4, 4), "float32")
        with pytest.raises(ValueError, match="tuple of ints"):
            ManifestEntry(presets.a8_per_tensor.encoding, bad, "float32")
        with pytest.raises(ValueError, match="schema_version"):
            PlanManifest(entries={}, schema_version=2)
        with pytest.raises(ValueError, match="lignax_version"):
            PlanManifest(entries={}, lignax_version="")
        with pytest.raises(ValueError, match="must be a dict"):
            PlanManifest(entries=bad)
        with pytest.raises(ValueError, match="keys must be str"):
            PlanManifest(
                entries=cast(
                    Any,
                    {1: ManifestEntry(presets.a8_per_tensor.encoding, (4,), "float32")},
                )
            )
        with pytest.raises(ValueError, match="ManifestEntry"):
            PlanManifest(entries=cast(Any, {"a": "bad"}))
        with pytest.raises(ValueError, match="must be a dict"):
            PlanManifest.from_dict(
                {"schema_version": 1, "lignax_version": "0.1.0", "entries": []}
            )
        with pytest.raises(ValueError, match="compute_dtype"):
            PlanManifest.from_dict(
                {
                    "schema_version": 1,
                    "lignax_version": "0.1.0",
                    "entries": {
                        "w": {
                            "encoding": presets.a8_per_tensor.encoding.to_dict(),
                            "logical_shape": [4, 4],
                            "compute_dtype": None,
                        }
                    },
                }
            )

        # Direct .from_dict() round-trips and wrong-kind rejections on all 8 LeafPredicate classes
        other_pred = MinNdim(2).to_dict()
        alt_pred = Pattern("a.*").to_dict()
        for pred_obj in (
            Pattern("a.*"),
            TypeQualname("pkg.Mod"),
            MinNdim(2),
            MaxNdim(4),
            MinSize(16),
            And((Pattern("a.*"), MinNdim(2))),
            Or((Pattern("a.*"), Pattern("b.*"))),
            Not(Pattern("*.bias")),
        ):
            cls = type(pred_obj)
            assert cls.from_dict(pred_obj.to_dict()) == pred_obj
            with pytest.raises(ValueError, match="Unknown predicate kind"):
                cls.from_dict({"kind": "wrong_kind"})
            mismatch = alt_pred if cls is MinNdim else other_pred
            with pytest.raises(ValueError, match="Expected"):
                cls.from_dict(mismatch)

        # Rule.matches min_ndim / max_ndim / min_size branches & API TypeErrors
        r_size = Rule(min_ndim=2, max_ndim=2, min_size=100, skip=True)
        assert not r_size.matches("a", None, (4,), ())
        assert not r_size.matches("a", None, (2, 2, 2), ())
        assert not r_size.matches("a", None, (2, 2), ())
        assert r_size.matches("a", None, (10, 10), ())

        with pytest.raises(TypeError, match="QuantPlan"):
            explain({}, bad)
        with pytest.raises(TypeError, match="QuantPlan"):
            compile_plan({}, bad)
        with pytest.raises(TypeError, match="PlanManifest"):
            verify_plan_compatibility({}, bad)
        with pytest.raises(TypeError, match="PlanManifest"):
            verify_plan_compatibility(
                {}, PlanManifest(entries={}), checkpoint_manifest=bad
            )
        with pytest.raises(TypeError, match="QuantPlan or PlanManifest"):
            apply_plan({}, bad, lambda _p, x, _s: x)

        # Non-divisible block shape in PlanManifest caught by verify_plan_compatibility
        bad_blk_enc = Encoding(
            formats.get("int4"), (ScaleLevel(Block(-1, 16), "float32", True),)
        )
        bad_m = PlanManifest(
            entries={"w": ManifestEntry(bad_blk_enc, (4, 10), "float32")}
        )
        with pytest.raises(PlanCompatibilityError) as blk_exc:
            verify_plan_compatibility(
                {"w": jax.ShapeDtypeStruct((4, 10), jnp.float32)}, bad_m
            )
        assert "w" in blk_exc.value.shape_errors

        # Predicate depth > 32 rejected on from_dict
        nested: dict[str, object] = {"kind": "pattern", "glob": "*"}
        for _ in range(34):
            nested = {"kind": "not", "predicate": nested}
        with pytest.raises(ValueError, match="nesting depth"):
            QuantPlan.from_dict(
                {
                    "schema_version": 1,
                    "rules": [
                        {
                            "pattern": None,
                            "type_qualname": None,
                            "min_ndim": None,
                            "max_ndim": None,
                            "min_size": None,
                            "predicate": nested,
                            "spec": None,
                            "skip": True,
                            "allow_empty": True,
                        }
                    ],
                    "default": None,
                }
            )


class TestManifestExplainAndCompatibility:
    def test_manifest_fingerprint_fail_closed_and_extract_equivalence_float_and_qlora(
        self,
    ) -> None:
        vit = make_mock_vit()
        plan = QuantPlan(
            [
                Rule(type_cls=MockNorm, skip=True),
                Rule(type_cls=MockConv2d, skip=True),
                Rule(pattern="head.*", skip=True),
                Rule(pattern="**.bias", skip=True),
                Rule(type_cls=MockLinear, min_ndim=2, spec=presets.w4_per_channel),
            ]
        )
        m_compiled = compile_plan(vit, plan, compute_dtype=jnp.bfloat16)
        qat = prepare(vit, plan, compute_dtype=jnp.bfloat16)
        q_vit = convert(qat)
        m_extracted = extract_manifest(q_vit)
        assert m_compiled.fingerprint() == m_extracted.fingerprint()
        assert m_compiled.entries == m_extracted.entries

        # Fingerprint ignores lignax_version
        m_other_ver = PlanManifest(
            entries=m_compiled.entries, schema_version=1, lignax_version="9.9.9"
        )
        assert m_other_ver.fingerprint() == m_compiled.fingerprint()
        assert PlanManifest.from_json(m_compiled.to_json()) == m_compiled

        # Fail-closed deserialization on bad schema_version / extra keys / unknown format
        bad_dict = m_compiled.to_dict()
        bad_dict["schema_version"] = 2
        with pytest.raises(ValueError, match="schema_version"):
            PlanManifest.from_dict(bad_dict)
        extra_key = {**m_compiled.to_dict(), "unexpected": True}
        with pytest.raises(ValueError, match="Invalid PlanManifest keys"):
            PlanManifest.from_dict(extra_key)

        # extract_manifest rejects unconverted FakeQuantized
        with pytest.raises(ValueError, match="FakeQuantized"):
            extract_manifest(qat)

        # QLoRA equivalence: frozen QArray base + float LoRA adapters
        base_q = quantize(
            jnp.ones((16, 32), dtype=jnp.float32),
            presets.w8_per_channel,
            compute_dtype="bfloat16",
        )
        qlora_model = MockLoRALinear(
            base=MockLinear(weight=base_q, bias=jnp.zeros((16,), dtype=jnp.float32)),
            lora_a=jnp.ones((4, 32), dtype=jnp.float32),
            lora_b=jnp.ones((16, 4), dtype=jnp.float32),
        )
        qlora_plan = QuantPlan(
            [
                Rule(pattern="base.weight", skip=True),  # credits allow_empty=False!
                Rule(pattern="lora_*", spec=presets.w4_per_channel),
            ]
        )
        m_qlora_comp = compile_plan(qlora_model, qlora_plan, compute_dtype="bfloat16")
        m_qlora_ext = extract_manifest(
            convert(prepare(qlora_model, qlora_plan, compute_dtype="bfloat16"))
        )
        assert m_qlora_comp.fingerprint() == m_qlora_ext.fingerprint()
        assert set(m_qlora_comp.entries.keys()) == {"base.weight", "lora_a", "lora_b"}

    def test_explain_single_pass_shadowing_shape_errors_and_zero_leaf_warnings(
        self,
    ) -> None:
        w_good = jnp.ones((8, 16), dtype=jnp.float32)
        w_zero = jnp.zeros((8, 16), dtype=jnp.float32)
        w_bad_blk = jnp.ones((8, 10), dtype=jnp.float32)  # not divisible by 16
        existing_q = quantize(w_good, presets.w8_per_channel)
        model = {
            "a": w_good,
            "z": w_zero,
            "bad": w_bad_blk,
            "q": existing_q,
            "tag": jnp.array(1, dtype=jnp.int32),
        }
        blk_spec = QSpec(
            Encoding(
                formats.get("int4_narrow"),
                (ScaleLevel(Block(-1, 16), "float32", True),),
            ),
            absmax,
        )
        plan = QuantPlan(
            [
                Rule(pattern="a", spec=blk_spec),
                Rule(pattern="a", skip=True),  # shadowed by rule 0!
                Rule(pattern="never_matches", skip=True),  # dead, not shadowed
                Rule(pattern="z", spec=blk_spec),
                Rule(pattern="bad", spec=blk_spec),
                Rule(pattern="q", spec=blk_spec),  # double-quantization conflict!
            ]
        )
        rep_no_val = explain(model, plan, check_values=False)
        assert rep_no_val.dead_rules == (1, 2)
        assert rep_no_val.shadowed_rules == ((1, 0),)
        assert "tag" in rep_no_val.skipped_non_float
        # Both block-divisibility error AND double-quantization conflict reported in ONE pass!
        assert set(rep_no_val.shape_errors.keys()) == {"bad", "q"}
        assert rep_no_val.zero_leaf_warnings == ()
        assert "a" in rep_no_val.matched and "z" in rep_no_val.matched
        rule_idx, enc, nom_bits, phys_bits = rep_no_val.matched["a"]
        assert rule_idx == 0
        assert nom_bits == 8 * 16 * 4
        assert phys_bits == storage_bits(enc, (8, 16), packed=True)
        assert 0.0 < rep_no_val.savings_ratio < 1.0
        assert "PlanReport:" in str(rep_no_val)

        rep_val = explain(model, plan, check_values=True)
        assert rep_val.zero_leaf_warnings == ("z",)

        # explain and compile_plan with default= and double-quantization check
        plan_def = QuantPlan(
            [Rule(pattern="q", skip=True), Rule(pattern="bad", skip=True)],
            default=blk_spec,
        )
        rep_def = explain(model, plan_def)
        assert rep_def.matched["a"][0] is None
        m_def = compile_plan(model, plan_def)
        assert set(m_def.entries.keys()) == {"a", "z", "q"}
        with pytest.raises(ValueError, match="double-quantize"):
            compile_plan({"q": existing_q}, QuantPlan([], default=blk_spec))
        with pytest.raises(ValueError, match="double-quantize"):
            apply_plan(
                {"q": existing_q}, QuantPlan([], default=blk_spec), lambda _p, x, _s: x
            )

    def test_verify_plan_compatibility_and_v1_swap_detection(self) -> None:
        abs_vit = make_mock_vit(abstract=True)
        enc_e4m3 = Encoding(
            formats.get("fp8_e4m3fn"),
            (ScaleLevel(per_channel_linear(), "float32", True),),
        )
        enc_i4 = Encoding(
            formats.get("int4"), (ScaleLevel(per_channel_linear(), "float32", True),)
        )
        enc_u4 = Encoding(
            formats.get("uint4"), (ScaleLevel(per_channel_linear(), "float32", False),)
        )

        m_expected = PlanManifest(
            entries={
                "blocks.0.qkv.weight": ManifestEntry(enc_e4m3, (96, 32), "bfloat16"),
                "blocks.0.proj.weight": ManifestEntry(enc_i4, (32, 32), "bfloat16"),
            }
        )
        # Compatible (extra unquantized leaves in abs_vit are permitted)
        verify_plan_compatibility(abs_vit, m_expected, checkpoint_manifest=m_expected)

        # <V1 format swap (int4 vs uint4) caught via checkpoint_manifest fingerprint
        m_swapped = PlanManifest(
            entries={
                "blocks.0.qkv.weight": ManifestEntry(enc_e4m3, (96, 32), "bfloat16"),
                "blocks.0.proj.weight": ManifestEntry(enc_u4, (32, 32), "bfloat16"),
            }
        )
        with pytest.raises(PlanCompatibilityError) as exc_fp:
            verify_plan_compatibility(
                abs_vit, m_expected, checkpoint_manifest=m_swapped
            )
        assert exc_fp.value.fingerprint_mismatch == (
            m_expected.fingerprint(),
            m_swapped.fingerprint(),
        )
        assert exc_fp.value.missing_paths == ()
        assert exc_fp.value.invalid_dtype_paths == {}
        assert exc_fp.value.shape_errors == {}

        # Missing path, non-float dtype, and shape mismatch reported together
        m_bad = PlanManifest(
            entries={
                "nonexistent.weight": ManifestEntry(enc_i4, (4, 4), "float32"),
                "blocks.0.qkv.weight": ManifestEntry(enc_i4, (99, 32), "float32"),
            }
        )
        abs_bad_dtype = {"int_leaf": jax.ShapeDtypeStruct((4, 4), jnp.int32)}
        with pytest.raises(PlanCompatibilityError) as exc_all:
            verify_plan_compatibility(abs_vit, m_bad)
        assert exc_all.value.missing_paths == ("nonexistent.weight",)
        assert "blocks.0.qkv.weight" in exc_all.value.shape_errors

        m_int_target = PlanManifest(
            entries={"int_leaf": ManifestEntry(enc_i4, (4, 4), "float32")}
        )
        with pytest.raises(PlanCompatibilityError) as exc_dt:
            verify_plan_compatibility(abs_bad_dtype, m_int_target)
        assert "int_leaf" in exc_dt.value.invalid_dtype_paths


class TestLifecycleTemplatesRolesPRNGAndMemory:
    def test_state_transition_matrix_and_layout_template_conformance(self) -> None:
        # range=fixed rejected in prepare and prepared_template
        fixed_plan = QuantPlan(
            [Rule(pattern="w", spec=QSpec(presets.a8_per_tensor.encoding, fixed))]
        )
        with pytest.raises(ValueError, match="range=fixed"):
            prepare({"w": jnp.ones((4, 4), dtype=jnp.float32)}, fixed_plan)
        with pytest.raises(ValueError, match="range=fixed"):
            prepared_template(
                {"w": jax.ShapeDtypeStruct((4, 4), jnp.float32)}, fixed_plan
            )

        # allow_empty=False enforced across compile_plan, apply_plan, prepare, prepared_template
        dead_plan = QuantPlan([Rule(pattern="missing", spec=presets.w8_per_channel)])
        for fn in (
            lambda: compile_plan({"w": jnp.ones((4, 4), dtype=jnp.float32)}, dead_plan),
            lambda: apply_plan(
                {"w": jnp.ones((4, 4), dtype=jnp.float32)},
                dead_plan,
                lambda _p, x, _s: x,
            ),
            lambda: prepare({"w": jnp.ones((4, 4), dtype=jnp.float32)}, dead_plan),
            lambda: prepared_template(
                {"w": jax.ShapeDtypeStruct((4, 4), jnp.float32)}, dead_plan
            ),
        ):
            with pytest.raises(ValueError, match="matched zero leaves"):
                fn()

        # Standalone StaticQuantizer passes through resolve/strip and enforces Whole-Node Integrity
        sq_standalone = StaticQuantizer.from_parts(
            jnp.ones((1, 1), dtype=jnp.float32),
            QSpec(presets.a8_per_tensor.encoding, fixed),
            target_shape=(4, 4),
        )
        assert resolve({"sq": sq_standalone})["sq"] is sq_standalone
        assert strip({"sq": sq_standalone})["sq"] is sq_standalone
        sq_part = StaticQuantizer(
            scale=None,
            zero_point=None,
            global_scale=None,
            spec=QSpec(presets.a8_per_tensor.encoding, fixed),
        )
        with pytest.raises(PartitionedNodeError):
            resolve({"sq": sq_part})
        with pytest.raises(PartitionedNodeError):
            strip({"sq": sq_part})

        # strip rejects QArray with TypeError
        q_leaf = quantize(jnp.ones((4, 4), dtype=jnp.float32), presets.a8_per_tensor)
        with pytest.raises(TypeError, match="Cannot strip QArray"):
            strip({"w": q_leaf})

        # converted_template and prepared_template reject existing FakeQuantized or QArray leaves
        m_one = PlanManifest(
            entries={
                "w": ManifestEntry(presets.a8_per_tensor.encoding, (4, 4), "float32")
            }
        )
        with pytest.raises(ValueError, match="float abstract model"):
            converted_template({"w": q_leaf}, m_one)
        with pytest.raises(ValueError, match="float abstract model"):
            prepared_template(
                {"w": q_leaf},
                QuantPlan([Rule(pattern="w", spec=presets.a8_per_tensor)]),
            )

        # Conformance: converted_template == jax.eval_shape(quantize) across formats, packed/unpacked, and 0D!
        cases = [
            ("t0", (), presets.a8_per_tensor),
            (
                "conv_rows",
                (8, 3, 3, 3),
                QSpec(
                    Encoding(
                        formats.get("int4"),
                        (ScaleLevel(lignax.per_channel_conv2d()),),
                        row_ndim=3,
                    ),
                    absmax,
                ),
            ),
            (
                "i4_odd",
                (5, 7),
                QSpec(
                    Encoding(
                        formats.get("int4_narrow"),
                        (ScaleLevel(per_channel_linear(), "float32", True),),
                    ),
                    absmax,
                ),
            ),
            (
                "u4_ch",
                (4, 9),
                QSpec(
                    Encoding(
                        formats.get("uint4"),
                        (ScaleLevel(per_channel_linear(), "float32", False),),
                    ),
                    lignax.minmax,
                ),
            ),
            (
                "i2_odd",
                (3, 5),
                QSpec(
                    Encoding(
                        formats.get("int2"),
                        (ScaleLevel(per_channel_linear(), "float32", True),),
                    ),
                    absmax,
                ),
            ),
            ("mxfp4", (4, 32), presets.mxfp4),
            ("nvfp4_2d", (16, 16), presets.nvfp4_2d),
        ]
        abs_dict = {
            name: jax.ShapeDtypeStruct(shape, jnp.float32) for name, shape, _ in cases
        }
        manifest = PlanManifest(
            entries={
                name: ManifestEntry(sp.encoding, shape, "bfloat16")
                for name, shape, sp in cases
            }
        )
        for packed in (False, True):
            tmpl = converted_template(abs_dict, manifest, packed=packed)
            for name, shape, sp in cases:
                q_tmpl = tmpl[name]
                assert isinstance(q_tmpl, QArray)
                # BF16 compute_dtype preserved even though abstract model is float32!
                assert q_tmpl.compute_dtype == "bfloat16"
                # storage_bits == q_leaf.nbytes * 8
                assert (
                    storage_bits(sp.encoding, shape, packed=packed) == q_tmpl.nbytes * 8
                )

                def _ref_q(
                    x: jax.Array, _sp: QSpec = sp, _packed: bool = packed
                ) -> QArray:
                    q = quantize(x, _sp, compute_dtype="bfloat16")
                    return q.pack() if _packed else q

                ref = jax.eval_shape(_ref_q, jax.ShapeDtypeStruct(shape, jnp.float32))
                assert jtu.tree_structure(q_tmpl) == jtu.tree_structure(ref)
                for a_leaf, b_leaf in zip(
                    jtu.tree_leaves(q_tmpl), jtu.tree_leaves(ref), strict=True
                ):
                    assert a_leaf.shape == b_leaf.shape
                    assert a_leaf.dtype == b_leaf.dtype

        # End-to-end CUJ 2: save packed checkpoint + shape-only reload via converted_template & deserialise_filter_spec
        vit = make_mock_vit()
        plan = QuantPlan(
            [Rule(pattern="blocks.*.qkv.weight", spec=presets.w4_per_channel)]
        )
        q_vit = convert(prepare(vit, plan, compute_dtype="bfloat16"))
        m_vit = extract_manifest(q_vit)
        packed_vit = pack_tree(q_vit)
        stream = build_npy_stream(
            [np.asarray(leaf) for leaf in jtu.tree_leaves(packed_vit)]
        )

        abs_vit = make_mock_vit(dtype=jnp.float32, abstract=True)
        verify_plan_compatibility(
            abs_vit, m_vit, checkpoint_manifest=PlanManifest.from_json(m_vit.to_json())
        )
        tmpl_vit = converted_template(abs_vit, m_vit, packed=True)
        loaded_packed = jtu.tree_map(
            lambda x: deserialise_filter_spec(stream, x), tmpl_vit
        )
        loaded_vit = unpack_tree(loaded_packed)
        assert loaded_vit.blocks[0].qkv.weight.compute_dtype == "bfloat16"
        np.testing.assert_array_equal(
            np.asarray(resolve(loaded_vit).blocks[0].qkv.weight),
            np.asarray(resolve(q_vit).blocks[0].qkv.weight),
        )

        # prepared_template matches jax.eval_shape(prepare) and exercises memo hit across blocks 0 & 1
        p_tmpl = prepared_template(abs_vit, plan, compute_dtype=jnp.bfloat16)
        p_ref = jax.eval_shape(
            lambda m: prepare(m, plan, compute_dtype=jnp.bfloat16), abs_vit
        )
        assert jtu.tree_structure(p_tmpl) == jtu.tree_structure(p_ref)

        # convert works on StaticQuantizer and DynamicQuantizer FakeQuantized leaves too
        sq_node = StaticQuantizer.from_parts(
            jnp.ones((4, 1), dtype=jnp.float32),
            QSpec(presets.w8_per_channel.encoding, fixed),
            target_shape=(4, 8),
        )
        mixed_qat = {
            "st": FakeQuantized(
                jnp.ones((4, 8), dtype=jnp.float32), sq_node, "bfloat16"
            ),
            "dyn": FakeQuantized(
                jnp.ones((4, 8), dtype=jnp.float32),
                lignax.DynamicQuantizer(presets.w8_per_channel),
                "float32",
            ),
        }
        conv_mixed = convert(mixed_qat)
        assert (
            isinstance(conv_mixed["st"], QArray)
            and conv_mixed["st"].compute_dtype == "bfloat16"
        )
        assert (
            isinstance(conv_mixed["dyn"], QArray)
            and conv_mixed["dyn"].compute_dtype == "float32"
        )

    def test_prng_determinism_layer_index_partition_axes_and_stacked_scan(self) -> None:
        # 64-bit blake2b determinism across typed key and legacy PRNGKey
        k_typed = jax.random.key(123)
        k_legacy = jax.random.PRNGKey(123)
        k1 = derive_leaf_key(k_typed, "blocks.0.qkv.weight")
        k2 = derive_leaf_key(k_typed, "blocks.0.qkv.weight")
        k_diff = derive_leaf_key(k_typed, "blocks.1.qkv.weight")
        assert np.array_equal(jax.random.key_data(k1), jax.random.key_data(k2))
        assert not np.array_equal(jax.random.key_data(k1), jax.random.key_data(k_diff))
        assert derive_leaf_key(k_legacy, "blocks.0.qkv.weight").shape == k_legacy.shape

        # Stochastic resolve: missing key raises ValueError naming offending paths; bare str partition_axes -> TypeError
        spec_st = QSpec(
            Encoding(
                formats.get("int4_narrow"),
                (ScaleLevel(per_channel_linear(), "float32", True),),
            ),
            absmax,
            rounding="stochastic",
        )
        stacked = make_stacked_model(n_layers=3)
        qat_stacked = prepare(
            stacked, QuantPlan([Rule(pattern="qkv.weight", spec=spec_st)])
        )
        with pytest.raises(ValueError, match="qkv.weight"):
            resolve(qat_stacked)
        # Multiple stochastic leaves report every offending path when key=None
        multi_st = prepare(
            {
                "a": jnp.ones((4, 4), dtype=jnp.float32),
                "b": jnp.ones((4, 4), dtype=jnp.float32),
            },
            QuantPlan([Rule(pattern="*", spec=spec_st)]),
        )
        with pytest.raises(ValueError) as multi_st_exc:
            resolve(multi_st)
        assert "['a', 'b']" in str(multi_st_exc.value)
        with pytest.raises(TypeError, match="not a bare str"):
            resolve(qat_stacked, key=k_typed, partition_axes="dp")  # ty: ignore[invalid-argument-type]
        with pytest.raises(TypeError, match="not a bare str"):
            resolve(qat_stacked, key=k_typed, partition_axes=lambda _p, _w: "dp")  # ty: ignore[invalid-argument-type]

        # Stacked lax.scan with layer_index produces independent per-layer stochastic keys and independent scales
        def _scan_body(
            carry: jax.Array, inputs: tuple[jax.Array, object]
        ) -> tuple[jax.Array, jax.Array]:
            idx, layer = inputs
            resolved_layer = resolve(layer, key=k_typed, layer_index=idx)
            w = resolved_layer.qkv.weight  # type: ignore[union-attr]
            return carry + jnp.sum(w), w

        _, w_layers = jax.lax.scan(
            _scan_body, jnp.float32(0.0), (jnp.arange(3), qat_stacked)
        )
        assert w_layers.shape == (3, 64, 32)
        # Same weight input across layers with different layer_index yields distinct stochastic rounding realizations
        same_w = jax.random.normal(jax.random.key(77), (3, 4, 8), dtype=jnp.float32)
        q_same = prepare({"w": same_w}, QuantPlan([Rule(pattern="w", spec=spec_st)]))
        r0 = resolve(q_same, key=k_typed, layer_index=0)["w"]
        r1 = resolve(q_same, key=k_typed, layer_index=1)["w"]
        assert not np.array_equal(np.asarray(r0), np.asarray(r1))

        # convert on stochastic node defaults to deterministic nearest when key=None, uses stochastic when key passed
        c_det1 = convert(q_same)
        c_det2 = convert(q_same)
        np.testing.assert_array_equal(
            np.asarray(c_det1["w"].values), np.asarray(c_det2["w"].values)
        )
        c_sto = convert(q_same, key=k_typed, layer_index=2)
        assert isinstance(c_sto["w"], QArray)

        # partition_axes tuple & callable selector with jax.vmap axis_name
        r_vmap = jax.vmap(
            lambda _i: resolve(q_same, key=k_typed, partition_axes=("dp",))["w"],
            axis_name="dp",
        )(jnp.arange(2))
        assert not np.array_equal(np.asarray(r_vmap[0]), np.asarray(r_vmap[1]))
        r_vmap_sel = jax.vmap(
            lambda _i: resolve(
                q_same, key=k_typed, partition_axes=lambda _p, _w: ("dp",)
            )["w"],
            axis_name="dp",
        )(jnp.arange(2))
        np.testing.assert_array_equal(np.asarray(r_vmap), np.asarray(r_vmap_sel))

        # resolve(..., prefix=...) matches root resolve bit-for-bit (including callable partition_axes & diagnostics)
        vit = make_mock_vit()
        vit_plan = QuantPlan([Rule(pattern="blocks.*.qkv.weight", spec=spec_st)])
        qat_vit = prepare(vit, vit_plan, compute_dtype="bfloat16")
        root_resolved = resolve(qat_vit, key=k_typed)
        sub_resolved = resolve(
            qat_vit.blocks[1].qkv, key=k_typed, prefix="blocks.1.qkv"
        )
        np.testing.assert_array_equal(
            np.asarray(sub_resolved.weight),
            np.asarray(root_resolved.blocks[1].qkv.weight),
        )
        # Bare FakeQuantized leaf with prefix=full root path (no trailing dot)
        leaf_resolved = resolve(
            qat_vit.blocks[1].qkv.weight, key=k_typed, prefix="blocks.1.qkv.weight"
        )
        np.testing.assert_array_equal(
            np.asarray(leaf_resolved),
            np.asarray(root_resolved.blocks[1].qkv.weight),
        )
        # Callable partition_axes receives full prefixed path
        seen_paths: list[str] = []

        def _record_axes(p: str, _w: Any) -> tuple[str, ...]:
            seen_paths.append(p)
            return ("dp",)

        sub_vmap = jax.vmap(
            lambda _i: (
                resolve(
                    qat_vit.blocks[0].qkv,
                    key=k_typed,
                    partition_axes=_record_axes,
                    prefix="blocks.0.qkv",
                ).weight
            ),
            axis_name="dp",
        )(jnp.arange(2))
        root_vmap = jax.vmap(
            lambda _i: (
                resolve(qat_vit, key=k_typed, partition_axes=("dp",))
                .blocks[0]
                .qkv.weight
            ),
            axis_name="dp",
        )(jnp.arange(2))
        assert seen_paths == ["blocks.0.qkv.weight"]
        np.testing.assert_array_equal(np.asarray(sub_vmap), np.asarray(root_vmap))

        # Empty GetAttrKey("") container with prefix preserves canonical separator
        class _EmptyPrefixBox:
            def __init__(self, child: Any) -> None:
                self.child = child

        jtu.register_pytree_with_keys(
            _EmptyPrefixBox,
            lambda n: ([(jtu.GetAttrKey(""), n.child)], None),
            lambda _aux, cs: _EmptyPrefixBox(next(iter(cs))),
            lambda n: ([n.child], None),
        )
        fq_one = qat_vit.blocks[0].qkv.weight
        root_empty = {"p": _EmptyPrefixBox({"w": fq_one})}
        np.testing.assert_array_equal(
            np.asarray(resolve(root_empty, key=k_typed)["p"].child["w"]),
            np.asarray(
                resolve(_EmptyPrefixBox({"w": fq_one}), key=k_typed, prefix="p").child[
                    "w"
                ]
            ),
        )

        # Missing key and PartitionedNodeError report full prefixed path; non-str prefix -> TypeError
        with pytest.raises(ValueError, match="blocks\\.1\\.qkv\\.weight"):
            resolve(qat_vit.blocks[1].qkv, prefix="blocks.1.qkv")
        part_fq = FakeQuantized(
            weight=None, quantizer=fq_one.quantizer, compute_dtype="bfloat16"
        )
        with pytest.raises(PartitionedNodeError) as pref_exc:
            resolve({"weight": part_fq}, prefix="blocks.0.qkv")
        assert pref_exc.value.path == "blocks.0.qkv.weight"
        with pytest.raises(TypeError, match="prefix must be a str"):
            resolve(qat_vit.blocks[0].qkv, prefix=cast(Any, 123))

    def test_with_compute_dtype_updates_quantized_nodes_only(self) -> None:
        w = jnp.ones((8, 16), dtype=jnp.float32)
        b = jnp.zeros((8,), dtype=jnp.float32)
        q_unpacked = quantize(w, presets.w8_per_channel, compute_dtype="float32")
        q_packed = pack_tree(
            quantize(w, presets.make_nf4(block_size=8), compute_dtype="float32")
        )
        fq = FakeQuantized(
            w, LearnedQuantizer.init(presets.w4_per_channel, w), "float32"
        )
        sq = StaticQuantizer.from_parts(
            jnp.ones((8, 1), dtype=jnp.float32),
            QSpec(presets.w8_per_channel.encoding, fixed),
            target_shape=(8, 16),
        )
        tree = {
            "q_unpacked": q_unpacked,
            "q_packed": q_packed,
            "fq": fq,
            "sq": sq,
            "bias": b,
            "tag": "keep",
        }

        updated = with_compute_dtype(tree, jnp.bfloat16)
        assert updated["q_unpacked"].compute_dtype == "bfloat16"
        assert updated["q_packed"].compute_dtype == "bfloat16"
        assert updated["q_packed"].packed is True
        assert updated["fq"].compute_dtype == "bfloat16"
        assert updated["fq"].weight.dtype == jnp.float32
        assert updated["bias"] is b and updated["bias"].dtype == jnp.float32
        assert updated["sq"] is sq
        assert updated["tag"] == "keep"
        assert resolve(updated)["q_unpacked"].dtype == jnp.bfloat16
        assert resolve(updated)["fq"].dtype == jnp.bfloat16

        # No-op identity when already matching target compute_dtype
        same = with_compute_dtype(updated, "bfloat16")
        assert same["q_unpacked"] is updated["q_unpacked"]
        assert same["fq"] is updated["fq"]

        # Directly constructed non-str np.dtype aux_data is canonicalized to str (preventing jit cache splits)
        fq_dtype_obj = FakeQuantized(w, fq.quantizer, cast(Any, jnp.dtype("bfloat16")))
        fq_canon = with_compute_dtype(fq_dtype_obj, "bfloat16")
        assert (
            type(fq_canon.compute_dtype) is str and fq_canon.compute_dtype == "bfloat16"
        )

        # Works on abstract templates (converted_template & prepared_template)
        abs_m = {"w": jax.ShapeDtypeStruct((8, 16), jnp.float32)}
        plan = QuantPlan([Rule(pattern="w", spec=presets.w4_per_channel)])
        c_tmpl = converted_template(abs_m, compile_plan(abs_m, plan), packed=False)
        p_tmpl = prepared_template(abs_m, plan)
        assert with_compute_dtype(c_tmpl, "float16")["w"].compute_dtype == "float16"
        assert with_compute_dtype(p_tmpl, "float16")["w"].compute_dtype == "float16"

        # Invalid compute_dtype rejected with ValueError; partitioned nodes raise PartitionedNodeError
        for bad_cd in (None, jnp.int32, "float8_e8m0fnu", "not_a_dtype"):
            with pytest.raises(ValueError, match="floating dtype"):
                with_compute_dtype(tree, cast(Any, bad_cd))

        part_sq = StaticQuantizer(
            scale=None, zero_point=None, global_scale=None, spec=sq.spec
        )
        with pytest.raises(PartitionedNodeError) as sq_exc:
            with_compute_dtype({"s": part_sq}, "bfloat16")
        assert sq_exc.value.path == "s"

    def test_roles_trainable_mask_and_decay_mask_on_partitioned_qlora_and_qat(
        self,
    ) -> None:
        w = jnp.ones((8, 16), dtype=jnp.float32)
        b = jnp.zeros((8,), dtype=jnp.float32)
        base_q = quantize(w, presets.w8_per_channel)
        spec_asym_l = QSpec(
            Encoding(
                formats.get("uint4"),
                (ScaleLevel(per_channel_linear(), "float32", False),),
            ),
            learned(),
        )
        fq_asym = FakeQuantized(w, LearnedQuantizer.init(spec_asym_l, w), "float32")
        model = {
            "base": base_q,
            "fq": fq_asym,
            "lora_w": jnp.ones((4, 16), dtype=jnp.float32),
            "bias": b,
            "count": jnp.array(3, dtype=jnp.int32),
        }

        assert leaf_roles(base_q) == {"values": "quant.frozen", "scale": "quant.frozen"}
        assert leaf_roles(fq_asym) == {"weight": "latent_weight"}
        assert leaf_roles(fq_asym.quantizer) == {
            "base_scale": "quant.frozen",
            "raw_scale": "quant.scale",
            "raw_zero_point": "quant.zero_point",
        }
        assert leaf_roles(w) == {}

        role_tree = roles(model)
        assert jtu.tree_structure(
            role_tree, is_leaf=lambda x: x is None
        ) == jtu.tree_structure(model, is_leaf=lambda x: x is None)
        assert role_tree["base"].values == "quant.frozen"
        assert role_tree["fq"].weight == "latent_weight"
        assert role_tree["fq"].quantizer.raw_scale == "quant.scale"
        assert role_tree["fq"].quantizer.raw_zero_point == "quant.zero_point"
        assert role_tree["fq"].quantizer.base_scale == "quant.frozen"

        t_mask = trainable_mask(model)
        assert t_mask["base"].values is False and t_mask["base"].scale is False
        assert t_mask["fq"].weight is True
        assert t_mask["fq"].quantizer.raw_scale is True
        assert t_mask["fq"].quantizer.raw_zero_point is True
        assert t_mask["fq"].quantizer.base_scale is False
        assert (
            t_mask["lora_w"] is True
            and t_mask["bias"] is True
            and t_mask["count"] is False
        )

        # Partition with None and verify decay_mask(params) matches params treedef directly (Optax compatible!)
        params, _static = partition_tree_with_none(model, t_mask)
        d_mask = decay_mask(params)
        assert jtu.tree_structure(d_mask) == jtu.tree_structure(params)
        # 1-arg callable form (mask=lignax.decay_mask)
        d_mask_fn = lignax.decay_mask(params)
        assert jtu.tree_structure(d_mask_fn) == jtu.tree_structure(params)
        # Quant scales & zero_points (even rank >= 2 keepdims!) get False; 2D+ weights get True; 1D bias gets False
        assert d_mask["fq"].weight is True
        assert d_mask["fq"].quantizer.raw_scale is False
        assert d_mask["fq"].quantizer.raw_zero_point is False
        assert d_mask["fq"].quantizer.base_scale is None
        assert d_mask["base"].values is None
        assert d_mask["lora_w"] is True
        assert d_mask["bias"] is False

        # Additional roles coverage: StaticQuantizer (asym + 2-level), 2-level QArray, DynamicQuantizer, None leaves
        q_nv = quantize(jnp.ones((4, 16), dtype=jnp.float32), presets.nvfp4)
        assert leaf_roles(q_nv) == {
            "values": "quant.frozen",
            "scale": "quant.frozen",
            "global_scale": "quant.frozen",
        }
        sq_nv = StaticQuantizer.from_parts(
            q_nv.scale,
            QSpec(presets.nvfp4.encoding, fixed),
            global_scale=q_nv.global_scale,
        )
        assert leaf_roles(sq_nv) == {
            "scale": "quant.frozen",
            "global_scale": "quant.frozen",
        }
        sq_asym = StaticQuantizer.from_parts(
            jnp.ones((4, 1), dtype=jnp.float32),
            QSpec(spec_asym_l.encoding, fixed),
            zero_point=jnp.zeros((4, 1), dtype=jnp.uint4),
        )
        assert leaf_roles(sq_asym) == {
            "scale": "quant.frozen",
            "zero_point": "quant.frozen",
        }
        r_extra = roles(
            {
                "q_nv": q_nv,
                "sq_nv": sq_nv,
                "sq_a": sq_asym,
                "dyn": lignax.DynamicQuantizer(presets.w8_per_channel),
                "n": None,
            }
        )
        assert r_extra["sq_nv"].global_scale == "quant.frozen"
        assert r_extra["sq_a"].zero_point == "quant.frozen"
        assert r_extra["n"] is None
        with pytest.raises(ValueError, match="non-negative int"):
            decay_mask(params, min_ndim=-1)

        # Empty containers ({}, [], (), 0-child custom PyTree), unregistered object leaf, float8_e8m0fnu, and PRNG key
        prng_key = jax.random.key(0)
        opaque = object()
        empty_and_e8m0 = {
            "empty_dict": {},
            "empty_list": [],
            "empty_tuple": (),
            "empty_custom": FlattenedContainer(()),
            "opaque": opaque,
            "e8m0_scale": jnp.ones((4,), dtype=jnp.float8_e8m0fnu),
            "rng": prng_key,
            "w": jnp.ones((4, 8), dtype=jnp.float32),
        }
        r_ec = roles(empty_and_e8m0)
        assert r_ec["empty_dict"] == {}
        assert r_ec["empty_list"] == []
        assert r_ec["empty_tuple"] == ()
        assert isinstance(r_ec["empty_custom"], FlattenedContainer)
        assert r_ec["opaque"] is None
        assert r_ec["e8m0_scale"] is None
        assert r_ec["rng"] is None
        tm_ec = trainable_mask(empty_and_e8m0)
        assert (
            tm_ec["empty_dict"] == {}
            and tm_ec["opaque"] is False
            and tm_ec["e8m0_scale"] is False
            and tm_ec["rng"] is False
        )
        assert tm_ec["w"] is True
        dm_ec = decay_mask(empty_and_e8m0)
        assert (
            dm_ec["empty_dict"] == {}
            and dm_ec["opaque"] is False
            and dm_ec["e8m0_scale"] is False
            and dm_ec["rng"] is False
        )
        assert dm_ec["w"] is True
        ec_plan = QuantPlan([Rule(pattern="w", spec=presets.w8_per_channel)])
        rep_ec = explain(empty_and_e8m0, ec_plan)
        assert rep_ec.skipped_non_float == ("e8m0_scale", "opaque", "rng")
        man_ec = compile_plan(empty_and_e8m0, ec_plan)
        assert list(man_ec.entries.keys()) == ["w"]
        prep_ec = prepare(empty_and_e8m0, ec_plan)
        assert (
            prep_ec["empty_dict"] == {}
            and prep_ec["opaque"] is opaque
            and isinstance(prep_ec["w"], FakeQuantized)
        )
        pt_ec = prepared_template(
            {
                "rng": jax.ShapeDtypeStruct(prng_key.shape, prng_key.dtype),
                "w": jax.ShapeDtypeStruct((4, 8), jnp.float32),
            },
            ec_plan,
        )
        assert isinstance(pt_ec["w"], FakeQuantized)
        with pytest.raises(PlanCompatibilityError) as rng_compat_exc:
            verify_plan_compatibility(
                {"rng": jax.ShapeDtypeStruct(prng_key.shape, prng_key.dtype)},
                PlanManifest(
                    entries={
                        "rng": ManifestEntry(
                            presets.a8_per_tensor.encoding, (), "float32"
                        )
                    }
                ),
            )
        assert "rng" in rng_compat_exc.value.invalid_dtype_paths

    def test_scoped_resolve_in_jax_checkpoint_reduces_temp_memory(self) -> None:
        # Quantitative Acceptance Criterion:
        # compiled.memory_analysis() asserts scoped_stats.temp_size_in_bytes < top_level_stats.temp_size_in_bytes
        n_layers = 8
        dim = 512
        key = jax.random.key(0)
        enc = Encoding(
            formats.get("int4_narrow"),
            (ScaleLevel(per_channel_linear(), "float32", True),),
        )
        sp = QSpec(enc, absmax)

        blocks = tuple(
            MockLoRALinear(
                base=MockLinear(
                    weight=quantize(
                        jax.random.normal(
                            jax.random.fold_in(key, i), (dim, dim), dtype=jnp.float32
                        ),
                        sp,
                        compute_dtype="float32",
                    )
                ),
                lora_a=jax.random.normal(
                    jax.random.fold_in(key, 100 + i), (8, dim), dtype=jnp.float32
                )
                * 0.01,
                lora_b=jax.random.normal(
                    jax.random.fold_in(key, 200 + i), (dim, 8), dtype=jnp.float32
                )
                * 0.01,
            )
            for i in range(n_layers)
        )
        x = jax.random.normal(jax.random.key(99), (4, dim), dtype=jnp.float32)

        def _block_fwd(block: MockLoRALinear, h: jax.Array) -> jax.Array:
            w = block.base.weight
            return jnp.tanh(h @ w.T + (h @ block.lora_a.T) @ block.lora_b.T)

        @functools.partial(jax.checkpoint)
        def _ckpt_scoped_block(block: MockLoRALinear, h: jax.Array) -> jax.Array:
            resolved_block = resolve(block)
            return _block_fwd(resolved_block, h)

        def _loss_top_level(
            blks: tuple[MockLoRALinear, ...], inp: jax.Array
        ) -> jax.Array:
            resolved_all = resolve(blks)
            h = inp
            for b in resolved_all:
                h = jax.checkpoint(_block_fwd)(b, h)
            return jnp.sum(h * h)

        def _loss_scoped(blks: tuple[MockLoRALinear, ...], inp: jax.Array) -> jax.Array:
            h = inp
            for b in blks:
                h = _ckpt_scoped_block(b, h)
            return jnp.sum(h * h)

        top_compiled = (
            jax.jit(jax.value_and_grad(_loss_top_level, argnums=1))
            .lower(blocks, x)
            .compile()
        )
        scoped_compiled = (
            jax.jit(jax.value_and_grad(_loss_scoped, argnums=1))
            .lower(blocks, x)
            .compile()
        )

        top_stats = top_compiled.memory_analysis()
        scoped_stats = scoped_compiled.memory_analysis()
        assert top_stats is not None and scoped_stats is not None
        assert scoped_stats.temp_size_in_bytes < top_stats.temp_size_in_bytes

    def test_public_integrity_path_dtype_hooks_and_v0_1_wire_byte_identity(
        self,
    ) -> None:
        # 1. Public hook exports across top-level lignax, lignax.paths, lignax.spec, and lignax.numerics
        for submod in ("numerics", "paths", "spec", "validate_node_integrity"):
            assert submod in lignax.__all__
        assert lignax.validate_node_integrity is lignax.paths.validate_node_integrity
        for path_sym in (
            "escape_glob_path",
            "key_path_to_str",
            "split_unescaped_dots",
            "validate_node_integrity",
        ):
            assert path_sym in lignax.paths.__all__
        assert "normalize_float_dtype_name" in lignax.spec.__all__
        assert lignax.spec.normalize_float_dtype_name(jnp.bfloat16) == "bfloat16"
        assert lignax.paths.split_unescaped_dots(r"blocks.0.a\.b.weight") == (
            "blocks",
            "0",
            r"a\.b",
            "weight",
        )
        assert (
            lignax.paths.key_path_to_str((jtu.GetAttrKey("blocks"), jtu.SequenceKey(0)))
            == "blocks.0"
        )

        # 2. validate_node_integrity across all five ATOMIC_NODE_TYPES + TypeError on non-atomic / bad path
        w = jnp.ones((4, 16), dtype=jnp.float32)
        qa_ok = quantize(w, presets.nvfp4)
        dq_ok = lignax.DynamicQuantizer(presets.a8_dynamic_per_token)
        sq_ok = StaticQuantizer.from_range(
            jnp.float32(-1.0), jnp.float32(1.0), presets.a8_static_per_tensor
        )
        lq_ok = LearnedQuantizer.init(presets.w4_per_channel, w)
        fq_dq = FakeQuantized(w, dq_ok, "float32")
        fq_sq = FakeQuantized(w, sq_ok, "float32")
        fq_lq = FakeQuantized(w, lq_ok, "float32")

        for valid_node in (qa_ok, dq_ok, sq_ok, lq_ok, fq_dq, fq_sq, fq_lq):
            lignax.validate_node_integrity(valid_node, path="layer.node")

        broken_nodes = [
            (
                QArray(
                    None,
                    qa_ok.scale,
                    None,
                    qa_ok.global_scale,
                    qa_ok.encoding,
                    "float32",
                ),
                "layer.node",
                ("values",),
            ),
            (
                lignax.DynamicQuantizer(None),  # ty: ignore[invalid-argument-type]
                "layer.node",
                ("spec",),
            ),
            (
                StaticQuantizer(None, None, None, presets.a8_static_per_tensor),
                "layer.node",
                ("scale",),
            ),
            (
                LearnedQuantizer(lq_ok.base_scale, None, None, presets.w4_per_channel),
                "layer.node",
                ("raw_scale",),
            ),
            (
                FakeQuantized(None, dq_ok, "float32"),
                "layer.node",
                ("weight",),
            ),
            (
                FakeQuantized(
                    w,
                    StaticQuantizer(None, None, None, presets.a8_static_per_tensor),
                    "float32",
                ),
                "layer.node.quantizer",
                ("scale",),
            ),
            (
                QArray(
                    qa_ok.values,
                    qa_ok.scale,
                    None,
                    qa_ok.global_scale,
                    None,  # ty: ignore[invalid-argument-type]
                    "float32",
                ),
                "layer.node",
                ("encoding",),
            ),
            (
                StaticQuantizer(sq_ok.scale, None, None, None),  # ty: ignore[invalid-argument-type]
                "layer.node",
                ("spec",),
            ),
            (
                LearnedQuantizer(lq_ok.base_scale, lq_ok.raw_scale, None, None),  # ty: ignore[invalid-argument-type]
                "layer.node",
                ("spec",),
            ),
        ]
        for bad_node, expected_err_path, expected_fields in broken_nodes:
            with pytest.raises(PartitionedNodeError) as exc_info:
                lignax.validate_node_integrity(bad_node, path="layer.node")
            assert exc_info.value.path == expected_err_path
            assert exc_info.value.missing_fields == expected_fields

        for wrong_meta_node in (
            FakeQuantized(w, "not_a_quantizer", "float32"),
            QArray(
                qa_ok.values,
                qa_ok.scale,
                None,
                qa_ok.global_scale,
                "bad_enc",  # ty: ignore[invalid-argument-type]
                "float32",
            ),
            lignax.DynamicQuantizer("bad_spec"),  # ty: ignore[invalid-argument-type]
            StaticQuantizer(sq_ok.scale, None, None, "bad_spec"),  # ty: ignore[invalid-argument-type]
            LearnedQuantizer(lq_ok.base_scale, lq_ok.raw_scale, None, "bad_spec"),  # ty: ignore[invalid-argument-type]
        ):
            with pytest.raises(TypeError):
                lignax.validate_node_integrity(wrong_meta_node, path="layer.node")

        for non_atomic in (
            w,
            {"w": w},
            None,
            42,
            lignax.calibrate.Histogram.observe(w),
            lignax.ptq.InputStats.observe(w),
        ):
            with pytest.raises(TypeError, match="atomic PyTree node"):
                lignax.validate_node_integrity(non_atomic)
        with pytest.raises(TypeError, match="path must be a str"):
            lignax.validate_node_integrity(qa_ok, path=123)  # ty: ignore[invalid-argument-type]

        # 3. Frozen v0.1.2 (commit ynzvompq) to_dict() JSON & PlanManifest fingerprint byte-identity
        fixture_path = Path(__file__).parent / "data" / "v0_1_wire_reference.json"
        ref = json.loads(fixture_path.read_text(encoding="utf-8"))

        def _canon(obj: Any) -> str:
            return json.dumps(
                obj, sort_keys=True, separators=(",", ":"), allow_nan=False
            )

        for name, expected_json in ref["presets_to_dict_json"].items():
            spec_obj = (
                presets.make_nf4(32, two_level_scale=True)
                if name == "nf4_two_level_32"
                else getattr(presets, name)
            )
            assert _canon(spec_obj.to_dict()) == expected_json
            assert QSpec.from_dict(json.loads(expected_json)) == spec_obj

        custom_specs = {
            "asym_uint8_minmax_floor_identity": QSpec(
                encoding=Encoding(
                    formats.get("uint8"),
                    (ScaleLevel(lignax.Channel((-1,)), "float32", False),),
                ),
                range=lignax.minmax,
                rounding="floor",
                estimator=lignax.ste_identity,
                eps=1e-6,
            ),
            "asym_uint4_learned_lsq_stochastic": QSpec(
                encoding=Encoding(
                    formats.get("uint4"),
                    (ScaleLevel(Tensor((-2, -1)), "float32", False),),
                ),
                range=lignax.Learned(
                    init="minmax", grad_scale="lsq", zero_init_scale=0.05
                ),
                rounding="stochastic",
                estimator=lignax.ste_clipped,
                eps=1e-5,
            ),
            "conv_int4_per_channel_fixed": QSpec(
                encoding=Encoding(
                    formats.get("int4_narrow"),
                    (ScaleLevel(lignax.per_channel_conv2d(), "float32", True),),
                ),
                range=fixed,
            ),
        }
        for key, expected_json in ref["custom_qspecs_to_dict_json"].items():
            assert _canon(custom_specs[key].to_dict()) == expected_json
            assert QSpec.from_dict(json.loads(expected_json)) == custom_specs[key]

        encoding_objs = {
            "nvfp4_2d": presets.nvfp4_2d.encoding,
            "mxfp8": presets.mxfp8.encoding,
            **{k: v.encoding for k, v in custom_specs.items()},
        }
        for key, expected_json in ref["encodings_to_dict_json"].items():
            assert _canon(encoding_objs[key].to_dict()) == expected_json
            assert Encoding.from_dict(json.loads(expected_json)) == encoding_objs[key]

        plan = QuantPlan(
            rules=(
                Rule(pattern="**.bias", skip=True, allow_empty=True),
                Rule(
                    predicate=Or((Pattern("blocks.0.w"), Pattern("blocks.1.w"))),
                    spec=presets.w4_per_channel,
                ),
                Rule(
                    predicate=And(
                        (
                            MinNdim(4),
                            MaxNdim(4),
                            MinSize(16),
                            Not(Pattern("skip.*")),
                        )
                    ),
                    spec=custom_specs["conv_int4_per_channel_fixed"],
                ),
            ),
            default=None,
        )
        assert _canon(plan.to_dict()) == ref["quant_plan_to_dict_json"]
        assert QuantPlan.from_dict(json.loads(ref["quant_plan_to_dict_json"])) == plan

        abstract_model = {
            "blocks": [
                {
                    "w": jax.ShapeDtypeStruct((16, 32), jnp.bfloat16),
                    "bias": jax.ShapeDtypeStruct((16,), jnp.bfloat16),
                },
                {
                    "w": jax.ShapeDtypeStruct((16, 32), jnp.bfloat16),
                    "bias": jax.ShapeDtypeStruct((16,), jnp.bfloat16),
                },
            ],
            "conv": jax.ShapeDtypeStruct((8, 4, 3, 3), jnp.float32),
            "head": jax.ShapeDtypeStruct((4, 16), jnp.bfloat16),
        }
        manifest = compile_plan(abstract_model, plan)
        assert manifest.fingerprint() == ref["plan_manifest_fingerprint"]
        manifest_pinned = PlanManifest(
            entries=manifest.entries,
            schema_version=manifest.schema_version,
            lignax_version="0.1.2",
        )
        assert _canon(manifest_pinned.to_dict()) == ref["plan_manifest_to_dict_json"]
        assert manifest_pinned.to_json() == ref["plan_manifest_to_json"]
        loaded_manifest = PlanManifest.from_json(ref["plan_manifest_to_json"])
        assert loaded_manifest.fingerprint() == ref["plan_manifest_fingerprint"]
        verify_plan_compatibility(
            abstract_model, manifest, checkpoint_manifest=loaded_manifest
        )

        # Shared Tier-3 strict JSON helpers reject NaN/Infinity and non-str payloads
        from lignax.spec import _strict_json_dumps, _strict_json_loads

        assert _strict_json_loads(_strict_json_dumps({"b": 1, "a": 2})) == {
            "a": 2,
            "b": 1,
        }
        with pytest.raises(ValueError, match="Out of range float"):
            _strict_json_dumps({"x": float("nan")})
        with pytest.raises(ValueError, match="Non-finite JSON constant"):
            _strict_json_loads('{"x": NaN}')
        with pytest.raises(TypeError, match="JSON payload must be a str"):
            _strict_json_loads(b"{}")  # ty: ignore[invalid-argument-type]
