"""Phase 2 tests: multi-strategy chunking, FAISS+BM25 indices, hybrid prep, and verified KG."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import vedaquery  # noqa: F401
from vedaquery.core.config import PROJECT_ROOT, load_config
from vedaquery.core.exceptions import VedaQueryError
from vedaquery.core.schema import (
    AnukramaniMetadata,
    MantraRecord,
    MorphToken,
    ProvenanceRecord,
    TranslationEntry,
)
from vedaquery.indexing.bm25_store import BM25Index, tokenize_for_bm25
from vedaquery.indexing.chunk_store import ChunkSQLiteStore
from vedaquery.indexing.chunker import (
    _compute_window_slices,
    build_chunks_for_strategy,
    validate_unique_chunk_ids,
)
from vedaquery.indexing.embedder import SequentialEmbedder
from vedaquery.indexing.faiss_store import FaissVectorIndex
from vedaquery.indexing.pipeline import sha256_file
from vedaquery.indexing.schema import IndexManifest
from vedaquery.ingestion.sqlite_store import SQLiteCorpusStore
from vedaquery.kg.store import KnowledgeGraphStore, build_verified_knowledge_graph
from vedaquery.retrieval.hybrid import (
    HybridRetriever,
    MetadataFilter,
    deduplicate_by_primary_mantra,
    reciprocal_rank_fusion,
)
from vedaquery.sanskrit.normalizer import build_mantra_text_variants


def _build_synthetic_corpus_db(db_path: Path) -> None:
    store = SQLiteCorpusStore(db_path)
    store.initialize_fresh()
    store.upsert_corpus("rigveda", "Rigveda", "Shakala", "Śākala", "Synthetic test fixture")

    src_zurich = ProvenanceRecord(
        source_id="vedaweb_zurich",
        source_name="VedaWeb (zurich)",
        edition="Zurich RV",
        license_name="CC BY 4.0",
        attribution_text="CCeH VedaWeb Zurich (CC BY 4.0)",
    )
    src_griffith = ProvenanceRecord(
        source_id="vedaweb_griffith",
        source_name="VedaWeb (griffith)",
        edition="Griffith 1896",
        translator_or_editor="Ralph T.H. Griffith",
        license_name="CC BY-NC-SA 4.0",
        attribution_text="Griffith via VedaWeb (CC BY-NC-SA 4.0)",
    )
    src_wilson = ProvenanceRecord(
        source_id="wilson_archive",
        source_name="Wilson Public Domain",
        edition="Trubner 1866",
        translator_or_editor="Horace Hayman Wilson",
        license_name="Public Domain",
        attribution_text="H.H. Wilson Public Domain",
    )
    src_anuk = ProvenanceRecord(
        source_id="wsc2023_anukramani",
        source_name="WSC2023 Anukramani",
        edition="WSC 2023",
        license_name="Apache-2.0",
        attribution_text="Akavarapu & Bhattacharya (Apache-2.0)",
    )
    src_dcs = ProvenanceRecord(
        source_id="dcs_conllu",
        source_name="DCS Rigveda",
        edition="LREC 2018",
        license_name="CC BY 4.0 / CC BY 3.0",
        attribution_text="Hellwig DCS (CC BY 4.0 / CC BY 3.0)",
    )
    store.insert_sources([src_zurich, src_griffith, src_wilson, src_anuk, src_dcs])

    recs: list[MantraRecord] = []
    meta: dict[str, dict[str, str | None]] = {}

    specs = [
        (1, 1, 1, "agním īḷe puróhitaṃ\nyajñásya devám r̥tvíjam\nhótāraṃ ratnadhā́tamam", "अ॒ग्निमी॑ळे पु॒रोहि॑तं", "Madhucchandas", "Agni", "Gāyatrī", "I laud Agni, the chosen Priest, God, minister of sacrifice.", "I glorify Agni, the high priest of the sacrifice.", ["agni", "yajña"]),
        (1, 1, 2, "agníḥ pū́rvebhir ŕ̥ṣibhir\nī́ḍyo nū́tanair utá\nsá devā́m̐ éhá vakṣati", "अ॒ग्निः पूर्वे॑भिः", "Madhucchandas", "Agni", "Gāyatrī", "Worthy is Agni to be praised by living as by ancient seers.", None, ["agni", "ṛṣi"]),
        (1, 1, 3, "agninā́ rayím aśnavat\npóṣam evá divé-dive\nyaśásaṃ vīrávattamam", "अ॒ग्निना॑ र॒यिम्", "Madhucchandas", "Agni", "Gāyatrī", "Through Agni man obtaineth wealth, yea, plenty waxing day by day.", None, ["agni", "rayi"]),
        (1, 1, 4, "ágne yáṃ yajñám adhvaráṃ\nviśvátaḥ paribhū́r ási\nsá íd devéṣu gachati", "अग्ने॒ यं य॒ज्ञम्", "Madhucchandas", "Agni", "Gāyatrī", "Agni, the perfect sacrifice which thou encompassest about goes to the Gods.", None, ["agni", "yajña"]),
        (2, 12, 1, "yó jātá evá prathamó mánasvān\ndevó devā́n krátunā paryábhūṣat\nyásya śúṣmād ródasī ábhyasetāṃ\nnr̥mṇásya mahnā́ sá janāsa índraḥ", "यो जा॒त ए॒व", "Gṛtsamada", "Indra", None, "He who, just born, chief God of lofty spirit, by power and might became the Gods' protector.", None, ["indra", "deva"]),
    ]

    for m, s, v, iast, dev, rishi, devata, chandas, gr, wil, lems in specs:
        cid = f"RV {m}.{s}.{v}"
        trs = [
            TranslationEntry(
                translator="Ralph T.H. Griffith",
                language="en",
                tradition="Griffith 1896",
                text=gr,
                provenance=src_griffith,
            )
        ]
        if wil:
            trs.append(
                TranslationEntry(
                    translator="Horace Hayman Wilson",
                    language="en",
                    tradition="Sayana",
                    text=wil,
                    provenance=src_wilson,
                )
            )
        morph = [
            MorphToken(
                position=idx,
                surface_form=lem,
                lemma=lem,
                upos="NOUN",
                provenance_id="dcs_conllu",
            )
            for idx, lem in enumerate(lems, start=1)
        ]
        recs.append(
            MantraRecord(
                canonical_id=cid,
                mandala=m,
                sukta=s,
                mantra=v,
                texts=build_mantra_text_variants(dev, iast, None),
                anukramani=AnukramaniMetadata(
                    rishi=[rishi],
                    devata=[devata],
                    chandas=chandas,
                    provenance_id="wsc2023_anukramani",
                ),
                morphology=morph,
                translations=trs,
                provenance=src_zurich,
            )
        )
        meta[cid] = {
            "padded_id": f"{m:02d}.{s:03d}.{v:02d}",
            "dev_src_id": "vedaweb_griffith",
            "iast_src_id": "vedaweb_zurich",
            "pada_src_id": None,
            "dev_alt": None,
            "dev_alt_src_id": None,
            "iast_lubotsky": None,
            "iast_vnh": None,
            "strata_json": "[]",
        }

    store.write_corpus_batch(recs, meta, [], "{}", "2026-01-01T00:00:00Z")


def test_sukta_window_slices_and_chunk_boundaries(tmp_path: Path) -> None:
    assert _compute_window_slices(1, 3, 2) == [(0, 1)]
    assert _compute_window_slices(3, 3, 2) == [(0, 3)]
    assert _compute_window_slices(4, 3, 2) == [(0, 3), (1, 4)]
    assert _compute_window_slices(5, 3, 2) == [(0, 3), (2, 5)]

    db_path = tmp_path / "fixture.db"
    _build_synthetic_corpus_db(db_path)

    _, mantra_chunks = build_chunks_for_strategy(db_path, "mantra_atomic", include_full_layers=True)
    _, pada_chunks = build_chunks_for_strategy(db_path, "pada_granular", include_full_layers=True)
    _, sukta_chunks = build_chunks_for_strategy(db_path, "sukta_context", sukta_window_size=3, sukta_window_stride=2, include_full_layers=True)

    assert len(mantra_chunks) == 5
    # 4 mantras with 3 lines + 1 mantra with 4 lines = 16 pada chunks
    assert len(pada_chunks) == 16
    assert [c.pada_label for c in pada_chunks[:3]] == ["a", "b", "c"]
    assert pada_chunks[-1].pada_label == "d"

    # Sukta 1.1 (4 mantras) -> windows (1-3, 2-4); Sukta 2.12 (1 mantra) -> (1)
    assert len(sukta_chunks) == 3
    assert sukta_chunks[0].canonical_ids == ["RV 1.1.1", "RV 1.1.2", "RV 1.1.3"]
    assert sukta_chunks[1].canonical_ids == ["RV 1.1.2", "RV 1.1.3", "RV 1.1.4"]
    assert sukta_chunks[2].canonical_ids == ["RV 2.12.1"]
    for ch in sukta_chunks:
        # Verify no window crosses Sukta boundaries
        coords = {(int(cid.split()[1].split(".")[0]), int(cid.split()[1].split(".")[1])) for cid in ch.canonical_ids}
        assert len(coords) == 1


def test_metadata_licensing_and_duplicate_guards(tmp_path: Path) -> None:
    db_path = tmp_path / "fixture.db"
    _build_synthetic_corpus_db(db_path)

    sources_map, pada_chunks = build_chunks_for_strategy(db_path, "pada_granular", include_full_layers=True)
    _, mantra_chunks = build_chunks_for_strategy(db_path, "mantra_atomic", include_full_layers=True)

    # Pada chunks from fixture use only CC BY 4.0 + Apache-2.0 -> NOT NC-SA
    assert all(not ch.contains_nc_sa for ch in pada_chunks)
    assert all(ch.redistribution_policy == "attributable_open" for ch in pada_chunks)

    # Mantra chunks include CC BY-NC-SA 4.0 Griffith -> marked local_only_nc_sa
    assert all(ch.contains_nc_sa for ch in mantra_chunks)
    assert all(ch.redistribution_policy == "local_only_nc_sa" for ch in mantra_chunks)

    # Missing Wilson on RV 1.1.2 stays absent (never added to layer_sources)
    rv111 = next(c for c in mantra_chunks if c.primary_canonical_id == "RV 1.1.1")
    rv112 = next(c for c in mantra_chunks if c.primary_canonical_id == "RV 1.1.2")
    assert "translation:Horace Hayman Wilson" in rv111.layer_sources
    assert "translation:Horace Hayman Wilson" not in rv112.layer_sources

    # Duplicate chunk guard must raise VedaQueryError
    with pytest.raises(VedaQueryError, match="Duplicate chunk_id"):
        validate_unique_chunk_ids([rv111, rv111])

    cstore = ChunkSQLiteStore(tmp_path / "chunks.db")
    with pytest.raises(VedaQueryError, match="Duplicate chunk_id"):
        cstore.write_chunks([rv111, rv111], sources_map)


def test_bm25_tokenizer_faiss_rrf_and_deduplication(tmp_path: Path) -> None:
    # Ensure Devanagari combining vowel signs and virama stay intact as single words
    toks = tokenize_for_bm25("अ॒ग्निमी॑ळे पु॒रोहि॑तं ।")
    assert toks == ["अग्निमीळे", "पुरोहितं"]

    db_path = tmp_path / "fixture.db"
    _build_synthetic_corpus_db(db_path)
    sources_map, chunks = build_chunks_for_strategy(db_path, "mantra_atomic", include_full_layers=False)

    idx_dir = tmp_path / "idx"
    cstore = ChunkSQLiteStore(idx_dir / "chunks.db")
    cstore.write_chunks(chunks, sources_map)
    assert cstore.verify_alignment()[0] == 5

    bm25 = BM25Index.build(chunks, "mantra_atomic")
    bm25.save(idx_dir / "bm25_index.pkl")
    bm25_loaded = BM25Index.load(idx_dir / "bm25_index.pkl")
    hits = bm25_loaded.search("Indra lofty spirit", top_k=3)
    assert hits and hits[0][0] == 4

    # Deterministic synthetic unit-normalized vectors
    rng = np.random.default_rng(42)
    vecs = rng.normal(size=(5, 16)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    fidx = FaissVectorIndex.build(vecs, expected_count=5)
    fidx.verify_integrity(5, 16)
    fidx.save(idx_dir / "faiss.index")
    fidx_loaded = FaissVectorIndex.load(idx_dir / "faiss.index")
    f_hits = fidx_loaded.search(vecs[0], top_k=2)
    assert f_hits[0][0] == 0 and f_hits[0][1] > 0.99

    # RRF fusion and mantra deduplication
    fused = reciprocal_rank_fusion([(0, 0.9), (1, 0.7)], [(1, 8.0), (0, 6.0)], rrf_k=60)
    assert {item["faiss_id"] for item in fused} == {0, 1}

    # End-to-end HybridRetriever + MetadataFilter + mantra deduplication on pada fixture
    _, pada_chunks = build_chunks_for_strategy(db_path, "pada_granular", include_full_layers=False)
    pada_dir = tmp_path / "pada_idx"
    pada_store = ChunkSQLiteStore(pada_dir / "chunks.db")
    pada_store.write_chunks(pada_chunks, sources_map)
    pada_bm25 = BM25Index.build(pada_chunks, "pada_granular")
    pada_bm25.save(pada_dir / "bm25_index.pkl")
    p_vecs = rng.normal(size=(len(pada_chunks), 16)).astype(np.float32)
    p_vecs /= np.linalg.norm(p_vecs, axis=1, keepdims=True)
    p_faiss = FaissVectorIndex.build(p_vecs, expected_count=len(pada_chunks))
    p_faiss.save(pada_dir / "faiss.index")
    manifest = IndexManifest(
        strategy="pada_granular",
        embedding_model="test-dummy",
        embedding_dimensions=16,
        normalized_vectors=True,
        chunk_count=len(pada_chunks),
        vector_count=len(pada_chunks),
        bm25_doc_count=len(pada_chunks),
        device_used="cpu",
        batch_size=8,
        build_seconds_chunking=0.01,
        build_seconds_embedding=0.01,
        build_seconds_faiss=0.01,
        build_seconds_bm25=0.01,
        peak_ram_mb=100.0,
        faiss_index_sha256=sha256_file(pada_dir / "faiss.index"),
        chunks_db_sha256=sha256_file(pada_dir / "chunks.db"),
        bm25_index_sha256=sha256_file(pada_dir / "bm25_index.pkl"),
        contains_nc_sa_content=False,
        redistribution_notice="test",
        created_at_utc="2026-01-01T00:00:00Z",
    )
    (pada_dir / "manifest.json").write_text(manifest.model_dump_json(), encoding="utf-8")

    class _StubEmbedder:
        def encode_queries(self, queries: list[str]) -> np.ndarray:
            return p_vecs[:1]

    ret = HybridRetriever(pada_dir, embedder=_StubEmbedder())  # type: ignore[arg-type]
    raw_hits = ret.retrieve("agni", mode="bm25", top_k=10, deduplicate_mantras=False)
    assert len(raw_hits.results) > 1
    dedup_hits = deduplicate_by_primary_mantra(raw_hits.results)
    dedup_cids = [h.chunk.primary_canonical_id for h in dedup_hits]
    assert len(dedup_cids) == len(set(dedup_cids))

    filtered = ret.retrieve(
        "agni",
        mode="hybrid",
        top_k=5,
        metadata_filter=MetadataFilter(mandala=2, devata="Indra"),
    )
    assert all(h.chunk.mandala == 2 for h in filtered.results)


def test_verified_metadata_only_kg_rules(tmp_path: Path) -> None:
    db_path = tmp_path / "fixture.db"
    kg_db = tmp_path / "kg.db"
    _build_synthetic_corpus_db(db_path)

    stats = build_verified_knowledge_graph(db_path, kg_db, include_dcs_lemmas=True)
    assert stats.inferred_relationships_present is False
    assert stats.nodes_by_type["Mantra"] == 5
    # Only 4 mantras have chandas; RV 2.12.1 has chandas=None -> only 4 IN_CHANDAS edges
    assert stats.edges_by_type["IN_CHANDAS"] == 4

    kg = KnowledgeGraphStore(kg_db)
    ent = kg.get_mantra_entities("RV 2.12.1")
    assert ent["chandas"] is None
    assert ent["rishi"][0]["label"] == "Gṛtsamada"
    g = kg.to_networkx(include_lemmas=True)
    assert g.graph["inferred_relationships_present"] is False


# ---------------------------------------------------------------------------
# Integration tests against real persisted Phase 2 Rigveda artifacts
# ---------------------------------------------------------------------------


def test_real_baseline_model_isolated_and_no_extra_models_downloaded() -> None:
    cfg = load_config()
    models_dir = cfg.paths.resolve(PROJECT_ROOT)["models_dir"]
    e5_dir = models_dir / "intfloat--multilingual-e5-small"
    assert e5_dir.exists() and (e5_dir / "config.json").exists()
    assert (e5_dir / "model.safetensors").exists()

    # Ensure unapproved Phase 4 models were NOT downloaded yet
    assert not (models_dir / "Qwen--Qwen3-Embedding-0.6B").exists()
    assert not (models_dir / "BAAI--bge-m3").exists()
    hf_hub = Path.home() / ".cache" / "huggingface" / "hub"
    if hf_hub.exists():
        names = [p.name for p in hf_hub.iterdir()]
        assert not any("Qwen3-Embedding" in n for n in names)
        assert not any("bge-m3" in n for n in names)


def test_persisted_phase2_indices_and_original_db_integrity() -> None:
    cfg = load_config()
    resolved = cfg.paths.resolve(PROJECT_ROOT)
    indices_dir = resolved["indices_dir"]
    reports_dir = resolved["reports_dir"]

    report_path = reports_dir / "phase2_indexing_report.json"
    assert report_path.exists(), "Run scripts/run_phase2_indexing.py first."
    report = json.loads(report_path.read_text(encoding="utf-8"))

    # Corpus DB remains completely unmodified
    corpus_db = resolved["sqlite_db_path"]
    assert sha256_file(corpus_db) == report["original_corpus_sha256"]

    # All three chunking strategies verified on disk
    for strategy in ("mantra_atomic", "pada_granular", "sukta_context"):
        s_dir = indices_dir / strategy
        manifest = IndexManifest.model_validate(
            json.loads((s_dir / "manifest.json").read_text(encoding="utf-8"))
        )
        assert manifest.chunk_count == manifest.vector_count == manifest.bm25_doc_count
        assert manifest.faiss_index_sha256 == sha256_file(s_dir / "faiss.index")
        assert manifest.chunks_db_sha256 == sha256_file(s_dir / "chunks.db")
        assert manifest.bm25_index_sha256 == sha256_file(s_dir / "bm25_index.pkl")

        cstore = ChunkSQLiteStore(s_dir / "chunks.db")
        total, nc_sa, open_only = cstore.verify_alignment()
        assert total == manifest.chunk_count
        if strategy in ("mantra_atomic", "sukta_context"):
            assert nc_sa == total
            assert manifest.contains_nc_sa_content is True
        else:
            # pada_granular uses only CC BY 4.0 (zurich) + Apache-2.0 (wsc2023)
            assert open_only == total
            assert manifest.contains_nc_sa_content is False

        fidx = FaissVectorIndex.load(s_dir / "faiss.index")
        fidx.verify_integrity(manifest.chunk_count, manifest.embedding_dimensions)

    # Exact counts for Rigveda mantra & pada indices
    assert report["indices"]["mantra_atomic"]["chunk_count"] == 10552
    assert report["indices"]["pada_granular"]["chunk_count"] >= 38000
    assert report["indices"]["sukta_context"]["chunk_count"] >= 4500


def test_persisted_hybrid_retrieval_and_verified_kg() -> None:
    cfg = load_config()
    resolved = cfg.paths.resolve(PROJECT_ROOT)
    indices_dir = resolved["indices_dir"]

    embedder = SequentialEmbedder(
        model_name=cfg.embeddings.baseline_model,
        device_preference="cpu",
        batch_size=8,
        models_dir=resolved["models_dir"],
        allow_download=False,
    )
    try:
        retriever = HybridRetriever(indices_dir / "mantra_atomic", embedder=embedder)
        resp_en = retriever.retrieve("Agni chosen priest minister of sacrifice", mode="hybrid", top_k=5)
        assert resp_en.results
        assert "RV 1.1.1" in [r.chunk.primary_canonical_id for r in resp_en.results]
        # Provenance preserved through retrieval
        top_rv = next(r for r in resp_en.results if r.chunk.primary_canonical_id == "RV 1.1.1")
        assert top_rv.chunk.contains_nc_sa is True
        assert any(lp.source_id == "vedaweb_griffith" for lp in top_rv.chunk.layer_provenance)

        # Devanagari & IAST retrieval via BM25/hybrid
        resp_dev = retriever.retrieve("अग्निमीळे पुरोहितं", mode="bm25", top_k=5)
        assert resp_dev.results and resp_dev.results[0].chunk.primary_canonical_id == "RV 1.1.1"

        # Sukta context retrieval with mantra deduplication
        sukta_ret = HybridRetriever(indices_dir / "sukta_context", embedder=embedder)
        resp_sk = sukta_ret.retrieve(
            "non-existent nor existent creation abyss",
            mode="hybrid",
            top_k=5,
            deduplicate_mantras=True,
        )
        assert resp_sk.results
        cids_seen = [r.chunk.primary_canonical_id for r in resp_sk.results]
        assert len(cids_seen) == len(set(cids_seen))
        assert any(
            cid.startswith("RV 10.129.") for r in resp_sk.results for cid in r.chunk.canonical_ids
        )
    finally:
        embedder.unload()

    # Verified KG checks
    kg = KnowledgeGraphStore(resolved["kg_db_path"])
    kg_stats = kg.get_stats()
    assert kg_stats.inferred_relationships_present is False
    assert kg_stats.nodes_by_type["Mandala"] == 10
    assert kg_stats.nodes_by_type["Sukta"] == 1028
    assert kg_stats.nodes_by_type["Mantra"] == 10552
    assert kg_stats.edges_by_type["IN_CHANDAS"] == 10518  # 34 mantras lack Chandas cleanly

    rv_1_1_1 = kg.get_mantra_entities("RV 1.1.1")
    assert any("madhucch" in r["label"].lower() for r in rv_1_1_1["rishi"])
    assert any("agni" in d["label"].lower() for d in rv_1_1_1["devata"])
    assert rv_1_1_1["chandas"] and "gāyatrī" in rv_1_1_1["chandas"]["label"].lower()
    assert any(l["label"] == "agni" for l in rv_1_1_1["lemmas"])

    # Missing chandas remains absent in KG (no inferred IN_CHANDAS edge)
    rv_1_191_12 = kg.get_mantra_entities("RV 1.191.12")
    assert rv_1_191_12["chandas"] is None

    # ASCII entity search works cleanly
    found_devata = kg.find_mantras_by_entity("Devata", "agni", limit=50)
    assert found_devata and any(m == "RV 1.1.1" for entry in found_devata for m in entry["canonical_ids"])
