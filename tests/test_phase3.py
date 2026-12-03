"""Phase 3 unit tests: Python analytical tools, ChromaDB RAG retrieval, and auditor."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from llm_auditor import (
    DatasetAuditorTools,
    RoboVisionAuditor,
    VectorAuditIndex,
    build_audit_chunks,
)


def _write_sample_artifacts(tmp_path: Path) -> tuple[Path, Path, Path]:
    coco = {
        "info": {"description": "Test RoboVision Dataset", "zero_shot_model": "Grounding DINO"},
        "licenses": [],
        "categories": [
            {"id": 1, "name": "industrial robotic arm", "supercategory": "robotics"},
            {"id": 2, "name": "robotic gripper", "supercategory": "robotics"},
        ],
        "images": [
            {"id": 1, "file_name": "img1.jpg", "width": 1000, "height": 1000},
            {"id": 2, "file_name": "img2.jpg", "width": 1000, "height": 1000},
        ],
        "annotations": [
            {
                "id": 1,
                "image_id": 1,
                "category_id": 1,
                "bbox": [100.0, 100.0, 400.0, 500.0],
                "area": 200000.0,
                "iscrowd": 0,
                "score": 0.91,
            },
            {
                "id": 2,
                "image_id": 1,
                "category_id": 2,
                "bbox": [10.0, 10.0, 20.0, 30.0],  # 600 px^2 -> small box!
                "area": 600.0,
                "iscrowd": 0,
                "score": 0.42,
            },
            {
                "id": 3,
                "image_id": 2,
                "category_id": 2,
                "bbox": [200.0, 200.0, 100.0, 100.0],
                "area": 10000.0,
                "iscrowd": 0,
                "score": 0.77,
            },
        ],
    }
    coco_path = tmp_path / "instances.json"
    coco_path.write_text(json.dumps(coco), encoding="utf-8")

    metrics = {
        "model_architecture": "RoboVisionCNN",
        "task_type": "Crop classification",
        "loss_function": "FocalClassBalancedLoss",
        "device": "cpu",
        "total_parameters": 2421795,
        "train_samples": 10,
        "val_samples": 4,
        "epochs_completed": 5,
        "early_stopped": False,
        "best_epoch": 4,
        "best_val_loss": 0.41,
        "best_val_accuracy": 0.75,
        "best_val_macro_f1": 0.72,
        "best_per_class_metrics": {},
        "tensorboard_log_dir": "runs/test",
        "history": [{"epoch": 4, "train_loss": 0.35, "val_loss": 0.41}],
    }
    metrics_path = tmp_path / "training_metrics.json"
    metrics_path.write_text(json.dumps(metrics), encoding="utf-8")

    val_path = tmp_path / "coco_validation_report.json"
    val_path.write_text(json.dumps({"valid": True}), encoding="utf-8")
    return coco_path, metrics_path, val_path


def test_python_analytical_tools(tmp_path: Path) -> None:
    """All 5 deterministic tools return accurate numbers from JSON."""
    coco_path, metrics_path, val_path = _write_sample_artifacts(tmp_path)
    tools = DatasetAuditorTools(coco_path, metrics_path, val_path)

    stats = tools.get_dataset_statistics()
    assert stats["total_images"] == 2
    assert stats["total_annotations"] == 3

    dist = tools.get_class_distribution()
    assert dist["majority_category"] == "robotic gripper"
    assert dist["majority_count"] == 2

    small = tools.detect_small_boxes(area_threshold_px=2500.0, area_ratio_threshold=0.005)
    assert small["total_flagged"] == 1
    assert small["smallest_flagged_boxes"][0]["annotation_id"] == 2

    areas = tools.calculate_bbox_areas()
    assert areas["count"] == 3
    assert areas["area_px_stats"]["min"] == 600.0
    assert areas["area_px_stats"]["max"] == 200000.0

    tmetrics = tools.get_training_metrics()
    assert tmetrics["available"] is True
    assert tmetrics["best_val_accuracy"] == 0.75


def test_rag_chunking_indexing_and_retrieval(tmp_path: Path) -> None:
    """ChromaDB indexes chunks via SentenceTransformer and retrieves relevant context."""
    coco_path, metrics_path, val_path = _write_sample_artifacts(tmp_path)
    chunks = build_audit_chunks(coco_path, metrics_path, val_path)
    assert len(chunks) >= 5

    index = VectorAuditIndex(persist_dir=None, ephemeral=True)
    count = index.index_chunks(chunks, rebuild=True)
    assert count == len(chunks)

    results = index.retrieve("Which category has the most annotations?", top_k=2)
    assert len(results) == 2
    combined = " ".join(r["text"] for r in results)
    assert "robotic gripper" in combined


def test_auditor_two_scenarios_and_mocked_gemini(tmp_path: Path, monkeypatch) -> None:
    """Both mandatory scenarios retrieve RAG context and invoke Python tools."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    coco_path, metrics_path, val_path = _write_sample_artifacts(tmp_path)
    auditor = RoboVisionAuditor(
        coco_path=coco_path,
        metrics_path=metrics_path,
        validation_path=val_path,
        chroma_dir=None,
        ephemeral_db=True,
        rebuild_index=True,
    )

    res1 = auditor.ask("Find suspiciously small bounding boxes in my dataset.")
    assert any(c["tool"] == "detect_small_boxes" for c in res1["tool_calls"])
    assert "600.0" in res1["answer"]

    res2 = auditor.ask("Which category has the most annotations?")
    assert any(c["tool"] == "get_class_distribution" for c in res2["tool_calls"])
    assert "robotic gripper" in res2["answer"]

    # Verify Gemini invocation path with a stubbed client that triggers a tool call
    class _FakeModels:
        def generate_content(self, model, contents, config):
            # Invoke first tool as Gemini tool-calling would
            dist_tool = next(t for t in config.tools if t.__name__ == "get_class_distribution")
            out = dist_tool()
            return SimpleNamespace(
                text=f"Majority class is {out['majority_category']} ({out['majority_count']})."
            )

    auditor.client = SimpleNamespace(models=_FakeModels())
    res3 = auditor.ask("Which category has the most annotations?")
    assert res3["mode"].startswith("gemini")
    assert any(c["tool"] == "get_class_distribution" for c in res3["tool_calls"])
    assert "robotic gripper" in res3["answer"]
