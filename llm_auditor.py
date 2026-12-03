"""Phase 3: Agentic RAG Data Auditor with ChromaDB, Sentence Transformers & Gemini Tool Calling.

Ingests COCO JSON annotations (``data/annotations/instances.json``) and custom
CNN training metrics (``outputs/training_metrics.json``), chunks them into
semantic audit documents, embeds them with Sentence Transformers into ChromaDB,
retrieves relevant chunks for natural-language queries, and gives the Gemini
LLM deterministic Python tools for exact numerical dataset/training analysis.

Usage:
    python llm_auditor.py --rebuild-index --demo
    python llm_auditor.py --query "Find suspiciously small bounding boxes in my dataset."
    python llm_auditor.py
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import chromadb
import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types
from sentence_transformers import SentenceTransformer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("llm_auditor")

DEFAULT_EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"


class DatasetAuditorTools:
    """Deterministic Python analytical tools over COCO JSON and training metrics."""

    def __init__(
        self,
        coco_path: Path = Path("data/annotations/instances.json"),
        metrics_path: Path = Path("outputs/training_metrics.json"),
        validation_path: Path = Path("outputs/coco_validation_report.json"),
    ) -> None:
        self.coco_path = Path(coco_path)
        self.metrics_path = Path(metrics_path)
        self.validation_path = Path(validation_path)
        self.call_history: List[Dict[str, Any]] = []

    def _load_coco(self) -> Dict[str, Any]:
        if not self.coco_path.exists():
            raise FileNotFoundError(f"COCO JSON not found: {self.coco_path}")
        with self.coco_path.open("r", encoding="utf-8") as f:
            return json.load(f)

    def _record_call(self, name: str, args: Dict[str, Any], result: Dict[str, Any]) -> Dict[str, Any]:
        self.call_history.append({"tool": name, "args": args, "result": result})
        return result

    def get_dataset_statistics(self) -> Dict[str, Any]:
        """Compute overall dataset statistics from COCO JSON and validation report."""
        coco = self._load_coco()
        images = coco.get("images", [])
        annotations = coco.get("annotations", [])
        categories = coco.get("categories", [])

        img_widths = [int(im["width"]) for im in images]
        img_heights = [int(im["height"]) for im in images]
        annotated_img_ids = {int(ann["image_id"]) for ann in annotations}
        scores = [float(ann["score"]) for ann in annotations if "score" in ann]

        validation_status: Optional[Dict[str, Any]] = None
        if self.validation_path.exists():
            with self.validation_path.open("r", encoding="utf-8") as f:
                validation_status = json.load(f)

        result = {
            "total_images": len(images),
            "annotated_images": len(annotated_img_ids),
            "unannotated_images": len(images) - len(annotated_img_ids),
            "total_annotations": len(annotations),
            "num_categories": len(categories),
            "avg_annotations_per_image": round(
                len(annotations) / max(len(images), 1), 2
            ),
            "resolution_width_px": {
                "min": min(img_widths) if img_widths else 0,
                "median": int(np.median(img_widths)) if img_widths else 0,
                "max": max(img_widths) if img_widths else 0,
            },
            "resolution_height_px": {
                "min": min(img_heights) if img_heights else 0,
                "median": int(np.median(img_heights)) if img_heights else 0,
                "max": max(img_heights) if img_heights else 0,
            },
            "confidence_scores": {
                "count": len(scores),
                "min": round(min(scores), 4) if scores else None,
                "mean": round(float(np.mean(scores)), 4) if scores else None,
                "max": round(max(scores), 4) if scores else None,
            },
            "coco_validation": validation_status,
        }
        return self._record_call("get_dataset_statistics", {}, result)

    def calculate_bbox_areas(
        self, category_name: Optional[str] = None
    ) -> Dict[str, Any]:
        """Calculate exact bounding-box pixel areas and image-coverage percentages."""
        coco = self._load_coco()
        cat_lookup = {int(c["id"]): str(c["name"]) for c in coco.get("categories", [])}
        img_lookup = {int(im["id"]): im for im in coco.get("images", [])}

        target_cat_filter = category_name.lower().strip() if category_name else None
        areas_px: List[float] = []
        coverages_pct: List[float] = []
        records: List[Dict[str, Any]] = []

        for ann in coco.get("annotations", []):
            cname = cat_lookup.get(int(ann["category_id"]), "unknown")
            if target_cat_filter and target_cat_filter not in cname.lower():
                continue
            x, y, w, h = [float(v) for v in ann["bbox"]]
            area = w * h
            im = img_lookup.get(int(ann["image_id"]), {})
            img_area = max(float(im.get("width", 1)) * float(im.get("height", 1)), 1.0)
            cov_pct = (area / img_area) * 100.0
            areas_px.append(area)
            coverages_pct.append(cov_pct)
            records.append(
                {
                    "annotation_id": int(ann["id"]),
                    "image_file": im.get("file_name", ""),
                    "category": cname,
                    "bbox": [round(x, 2), round(y, 2), round(w, 2), round(h, 2)],
                    "area_px": round(area, 2),
                    "image_coverage_pct": round(cov_pct, 2),
                }
            )

        if not areas_px:
            result = {
                "category_filter": category_name,
                "count": 0,
                "message": "No matching annotations found.",
            }
            return self._record_call(
                "calculate_bbox_areas", {"category_name": category_name}, result
            )

        sorted_by_area = sorted(records, key=lambda r: r["area_px"])
        result = {
            "category_filter": category_name or "ALL",
            "count": len(areas_px),
            "area_px_stats": {
                "min": round(float(np.min(areas_px)), 2),
                "p10": round(float(np.percentile(areas_px, 10)), 2),
                "median": round(float(np.median(areas_px)), 2),
                "mean": round(float(np.mean(areas_px)), 2),
                "p90": round(float(np.percentile(areas_px, 90)), 2),
                "max": round(float(np.max(areas_px)), 2),
            },
            "image_coverage_pct_stats": {
                "min": round(float(np.min(coverages_pct)), 3),
                "median": round(float(np.median(coverages_pct)), 2),
                "mean": round(float(np.mean(coverages_pct)), 2),
                "max": round(float(np.max(coverages_pct)), 2),
            },
            "smallest_3": sorted_by_area[:3],
            "largest_3": sorted_by_area[-3:][::-1],
        }
        return self._record_call(
            "calculate_bbox_areas", {"category_name": category_name}, result
        )

    def detect_small_boxes(
        self,
        area_threshold_px: float = 2500.0,
        area_ratio_threshold: float = 0.015,
        limit: int = 15,
    ) -> Dict[str, Any]:
        """Identify suspiciously small bounding boxes by pixel area or image coverage ratio."""
        coco = self._load_coco()
        cat_lookup = {int(c["id"]): str(c["name"]) for c in coco.get("categories", [])}
        img_lookup = {int(im["id"]): im for im in coco.get("images", [])}

        small_boxes: List[Dict[str, Any]] = []
        for ann in coco.get("annotations", []):
            x, y, w, h = [float(v) for v in ann["bbox"]]
            area = w * h
            im = img_lookup.get(int(ann["image_id"]), {})
            img_w = int(im.get("width", 1))
            img_h = int(im.get("height", 1))
            img_area = max(float(img_w * img_h), 1.0)
            ratio = area / img_area

            if area < area_threshold_px or ratio < area_ratio_threshold:
                small_boxes.append(
                    {
                        "annotation_id": int(ann["id"]),
                        "image_id": int(ann["image_id"]),
                        "file_name": im.get("file_name", ""),
                        "image_dimensions": f"{img_w}x{img_h}",
                        "category": cat_lookup.get(int(ann["category_id"]), "unknown"),
                        "bbox": [round(x, 2), round(y, 2), round(w, 2), round(h, 2)],
                        "area_px": round(area, 2),
                        "coverage_pct": round(ratio * 100.0, 4),
                        "confidence": ann.get("score"),
                    }
                )

        small_boxes.sort(key=lambda r: (r["coverage_pct"], r["area_px"]))
        by_category: Dict[str, int] = {}
        for item in small_boxes:
            by_category[item["category"]] = by_category.get(item["category"], 0) + 1

        total_anns = max(len(coco.get("annotations", [])), 1)
        result = {
            "criteria": {
                "area_threshold_px": area_threshold_px,
                "area_ratio_threshold": area_ratio_threshold,
            },
            "total_flagged": len(small_boxes),
            "flagged_pct_of_dataset": round((len(small_boxes) / total_anns) * 100.0, 2),
            "flagged_by_category": by_category,
            "smallest_flagged_boxes": small_boxes[:limit],
        }
        return self._record_call(
            "detect_small_boxes",
            {
                "area_threshold_px": area_threshold_px,
                "area_ratio_threshold": area_ratio_threshold,
                "limit": limit,
            },
            result,
        )

    def get_class_distribution(self) -> Dict[str, Any]:
        """Compute annotation counts, percentages, and imbalance ratio per category."""
        coco = self._load_coco()
        cat_lookup = {int(c["id"]): str(c["name"]) for c in coco.get("categories", [])}
        counts: Dict[str, int] = {name: 0 for name in cat_lookup.values()}

        for ann in coco.get("annotations", []):
            cname = cat_lookup.get(int(ann["category_id"]), "unknown")
            counts[cname] = counts.get(cname, 0) + 1

        total = sum(counts.values())
        sorted_items = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)
        majority_class, max_count = sorted_items[0] if sorted_items else ("none", 0)
        minority_class, min_count = sorted_items[-1] if sorted_items else ("none", 0)
        imbalance_ratio = round(max_count / max(min_count, 1), 3)

        distribution = [
            {
                "category": name,
                "count": cnt,
                "share_pct": round((cnt / max(total, 1)) * 100.0, 2),
            }
            for name, cnt in sorted_items
        ]

        result = {
            "total_annotations": total,
            "majority_category": majority_class,
            "majority_count": max_count,
            "minority_category": minority_class,
            "minority_count": min_count,
            "imbalance_ratio_max_over_min": imbalance_ratio,
            "distribution": distribution,
        }
        return self._record_call("get_class_distribution", {}, result)

    def get_training_metrics(self) -> Dict[str, Any]:
        """Load and summarize custom CNN training & validation metrics from JSON."""
        if not self.metrics_path.exists():
            result = {"available": False, "message": f"Metrics file not found: {self.metrics_path}"}
            return self._record_call("get_training_metrics", {}, result)

        with self.metrics_path.open("r", encoding="utf-8") as f:
            metrics = json.load(f)

        history = metrics.get("history", [])
        last_epoch = history[-1] if history else {}
        result = {
            "available": True,
            "model_architecture": metrics.get("model_architecture"),
            "task_type": metrics.get("task_type"),
            "loss_function": metrics.get("loss_function"),
            "device": metrics.get("device"),
            "total_parameters": metrics.get("total_parameters"),
            "train_samples": metrics.get("train_samples"),
            "val_samples": metrics.get("val_samples"),
            "epochs_completed": metrics.get("epochs_completed"),
            "early_stopped": metrics.get("early_stopped"),
            "best_epoch": metrics.get("best_epoch"),
            "best_val_loss": metrics.get("best_val_loss"),
            "best_val_accuracy": metrics.get("best_val_accuracy"),
            "best_val_macro_f1": metrics.get("best_val_macro_f1"),
            "last_epoch_summary": last_epoch,
            "best_per_class_metrics": metrics.get("best_per_class_metrics"),
            "tensorboard_log_dir": metrics.get("tensorboard_log_dir"),
        }
        return self._record_call("get_training_metrics", {}, result)


def build_audit_chunks(
    coco_path: Path,
    metrics_path: Path,
    validation_path: Path,
    images_per_chunk: int = 12,
) -> List[Dict[str, Any]]:
    """Convert COCO JSON and training logs into semantic text chunks for RAG."""
    tools = DatasetAuditorTools(
        coco_path=coco_path,
        metrics_path=metrics_path,
        validation_path=validation_path,
    )
    coco = tools._load_coco()
    stats = tools.get_dataset_statistics()
    dist = tools.get_class_distribution()
    area_summary = tools.calculate_bbox_areas()
    train_summary = tools.get_training_metrics()

    chunks: List[Dict[str, Any]] = []

    # 1. Dataset Overview Chunk
    chunks.append(
        {
            "id": "overview_dataset",
            "text": (
                f"Dataset Overview: {coco.get('info', {}).get('description', 'RoboVision Dataset')}. "
                f"Zero-shot annotator: {coco.get('info', {}).get('zero_shot_model', 'Grounding DINO')}. "
                f"Total images: {stats['total_images']} (annotated: {stats['annotated_images']}, "
                f"unannotated: {stats['unannotated_images']}). "
                f"Total annotations: {stats['total_annotations']}, average {stats['avg_annotations_per_image']} per image. "
                f"Resolution widths px: {stats['resolution_width_px']}, heights px: {stats['resolution_height_px']}. "
                f"Confidence score stats: {stats['confidence_scores']}. "
                f"Overall bbox area stats (px^2): {area_summary.get('area_px_stats')}."
            ),
            "metadata": {"source": "instances.json", "chunk_type": "overview"},
        }
    )

    # 2. Category Distribution & Per-Category Area Chunks
    chunks.append(
        {
            "id": "class_distribution_summary",
            "text": (
                f"Category Distribution Summary: Majority category is '{dist['majority_category']}' "
                f"with {dist['majority_count']} annotations. Minority category is '{dist['minority_category']}' "
                f"with {dist['minority_count']} annotations. Imbalance ratio (max/min): "
                f"{dist['imbalance_ratio_max_over_min']}. Full distribution: {json.dumps(dist['distribution'])}."
            ),
            "metadata": {"source": "instances.json", "chunk_type": "class_distribution"},
        }
    )

    for cat in coco.get("categories", []):
        cname = str(cat["name"])
        cat_area = tools.calculate_bbox_areas(category_name=cname)
        chunks.append(
            {
                "id": f"category_{cat['id']}",
                "text": (
                    f"Category '{cname}' (id={cat['id']}, supercategory={cat.get('supercategory')}): "
                    f"count={cat_area.get('count', 0)}, "
                    f"area_px_stats={json.dumps(cat_area.get('area_px_stats', {}))}, "
                    f"image_coverage_pct_stats={json.dumps(cat_area.get('image_coverage_pct_stats', {}))}, "
                    f"smallest_examples={json.dumps(cat_area.get('smallest_3', []))}."
                ),
                "metadata": {
                    "source": "instances.json",
                    "chunk_type": "category_stats",
                    "category": cname,
                },
            }
        )

    # 3. Grouped Image + Annotation Chunks
    cat_lookup = {int(c["id"]): str(c["name"]) for c in coco.get("categories", [])}
    anns_by_img: Dict[int, List[Dict[str, Any]]] = {}
    for ann in coco.get("annotations", []):
        anns_by_img.setdefault(int(ann["image_id"]), []).append(ann)

    images = coco.get("images", [])
    for start in range(0, len(images), images_per_chunk):
        batch = images[start : start + images_per_chunk]
        lines: List[str] = []
        for im in batch:
            img_id = int(im["id"])
            img_anns = anns_by_img.get(img_id, [])
            ann_descs = []
            for a in img_anns:
                cname = cat_lookup.get(int(a["category_id"]), "unknown")
                ann_descs.append(
                    f"[ann_id={a['id']}, {cname}, bbox={a['bbox']}, area={a['area']}, score={a.get('score')}]"
                )
            lines.append(
                f"Image {im['file_name']} (id={img_id}, {im['width']}x{im['height']}): "
                + ("; ".join(ann_descs) if ann_descs else "no annotations")
            )
        chunks.append(
            {
                "id": f"images_batch_{start}_{start + len(batch)}",
                "text": "\n".join(lines),
                "metadata": {"source": "instances.json", "chunk_type": "image_annotations"},
            }
        )

    # 4. Training Metrics Chunks
    if train_summary.get("available"):
        chunks.append(
            {
                "id": "training_summary",
                "text": (
                    f"Training Metrics Summary: Architecture={train_summary['model_architecture']}. "
                    f"Task={train_summary['task_type']}. Loss={train_summary['loss_function']}. "
                    f"Device={train_summary['device']}, Params={train_summary['total_parameters']}. "
                    f"Train samples={train_summary['train_samples']}, Val samples={train_summary['val_samples']}. "
                    f"Epochs completed={train_summary['epochs_completed']}, early_stopped={train_summary['early_stopped']}. "
                    f"Best epoch={train_summary['best_epoch']}, best_val_loss={train_summary['best_val_loss']}, "
                    f"best_val_accuracy={train_summary['best_val_accuracy']}, best_val_macro_f1={train_summary['best_val_macro_f1']}. "
                    f"Best per-class metrics: {json.dumps(train_summary['best_per_class_metrics'])}."
                ),
                "metadata": {"source": "training_metrics.json", "chunk_type": "training_summary"},
            }
        )
        with metrics_path.open("r", encoding="utf-8") as f:
            full_metrics = json.load(f)
        history = full_metrics.get("history", [])
        if history:
            epoch_lines = [json.dumps(row) for row in history]
            chunks.append(
                {
                    "id": "training_epoch_history",
                    "text": "Epoch-by-epoch training history:\n" + "\n".join(epoch_lines),
                    "metadata": {"source": "training_metrics.json", "chunk_type": "training_history"},
                }
            )

    return chunks


class VectorAuditIndex:
    """ChromaDB vector store backed by SentenceTransformer embeddings."""

    def __init__(
        self,
        persist_dir: Optional[Path] = Path("outputs/chroma_db"),
        collection_name: str = "robovision_audit",
        embed_model_name: str = DEFAULT_EMBED_MODEL,
        ephemeral: bool = False,
    ) -> None:
        try:
            self.embedder = SentenceTransformer(
                embed_model_name, local_files_only=True
            )
        except Exception:
            self.embedder = SentenceTransformer(embed_model_name)
        chroma_settings = chromadb.config.Settings(anonymized_telemetry=False)
        if ephemeral or persist_dir is None:
            self.client = chromadb.EphemeralClient(settings=chroma_settings)
        else:
            persist_dir.mkdir(parents=True, exist_ok=True)
            self.client = chromadb.PersistentClient(
                path=str(persist_dir), settings=chroma_settings
            )
        self.collection_name = collection_name
        self.collection = self.client.get_or_create_collection(name=collection_name)

    def index_chunks(self, chunks: List[Dict[str, Any]], rebuild: bool = False) -> int:
        """Embed and upsert audit chunks into ChromaDB."""
        if rebuild:
            try:
                self.client.delete_collection(name=self.collection_name)
            except Exception:
                pass
            self.collection = self.client.get_or_create_collection(name=self.collection_name)

        if self.collection.count() > 0 and not rebuild:
            return self.collection.count()

        ids = [c["id"] for c in chunks]
        docs = [c["text"] for c in chunks]
        metas = [c["metadata"] for c in chunks]
        embeddings = self.embedder.encode(docs, show_progress_bar=False).tolist()

        self.collection.upsert(
            ids=ids,
            documents=docs,
            metadatas=metas,
            embeddings=embeddings,
        )
        logger.info("Indexed %d audit chunks into ChromaDB.", len(docs))
        return len(docs)

    def retrieve(self, query: str, top_k: int = 4) -> List[Dict[str, Any]]:
        """Retrieve top-k semantically relevant chunks for a user query."""
        q_emb = self.embedder.encode([query], show_progress_bar=False).tolist()
        n_results = min(top_k, max(self.collection.count(), 1))
        res = self.collection.query(
            query_embeddings=q_emb,
            n_results=n_results,
            include=["documents", "metadatas", "distances"],
        )
        docs = res.get("documents", [[]])[0]
        metas = res.get("metadatas", [[]])[0]
        dists = res.get("distances", [[]])[0]
        return [
            {"text": d, "metadata": m, "distance": round(float(dist), 4)}
            for d, m, dist in zip(docs, metas, dists)
        ]


class RoboVisionAuditor:
    """Agentic RAG Data Auditor combining ChromaDB retrieval + Gemini tool calling."""

    def __init__(
        self,
        coco_path: Path = Path("data/annotations/instances.json"),
        metrics_path: Path = Path("outputs/training_metrics.json"),
        validation_path: Path = Path("outputs/coco_validation_report.json"),
        chroma_dir: Optional[Path] = Path("outputs/chroma_db"),
        gemini_model: Optional[str] = None,
        rebuild_index: bool = False,
        ephemeral_db: bool = False,
    ) -> None:
        load_dotenv()
        self.tools = DatasetAuditorTools(
            coco_path=coco_path,
            metrics_path=metrics_path,
            validation_path=validation_path,
        )
        self.index = VectorAuditIndex(persist_dir=chroma_dir, ephemeral=ephemeral_db)
        chunks = build_audit_chunks(coco_path, metrics_path, validation_path)
        self.index.index_chunks(chunks, rebuild=rebuild_index)

        self.api_key = os.getenv("GEMINI_API_KEY", "").strip()
        if self.api_key == "your_gemini_api_key_here":
            self.api_key = ""
        self.gemini_model = gemini_model or os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
        self.client = genai.Client(api_key=self.api_key) if self.api_key else None

        # Expose plain bound functions for Gemini automatic function calling
        self._callable_tools: List[Callable[..., Dict[str, Any]]] = [
            self.tools.get_dataset_statistics,
            self.tools.calculate_bbox_areas,
            self.tools.detect_small_boxes,
            self.tools.get_class_distribution,
            self.tools.get_training_metrics,
        ]

    def _offline_tool_fallback(
        self, question: str, retrieved: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Deterministic tool router when GEMINI_API_KEY is not configured."""
        q = question.lower()
        executed: List[Dict[str, Any]] = []

        if any(k in q for k in ("small", "tiny", "suspicious", "little")):
            res = self.tools.detect_small_boxes()
            executed.append({"tool": "detect_small_boxes", "result": res})
        if any(k in q for k in ("most", "category", "class", "imbalance", "distribution")):
            res = self.tools.get_class_distribution()
            executed.append({"tool": "get_class_distribution", "result": res})
        if any(k in q for k in ("area", "size", "dimension")):
            res = self.tools.calculate_bbox_areas()
            executed.append({"tool": "calculate_bbox_areas", "result": res})
        if any(k in q for k in ("train", "loss", "accuracy", "f1", "epoch", "model")):
            res = self.tools.get_training_metrics()
            executed.append({"tool": "get_training_metrics", "result": res})
        if not executed or any(k in q for k in ("stat", "summary", "health", "overview")):
            res = self.tools.get_dataset_statistics()
            executed.append({"tool": "get_dataset_statistics", "result": res})

        summary_lines = [
            "[OFFLINE TOOL-ROUTER MODE — set GEMINI_API_KEY in .env for Gemini LLM synthesis]",
            f"Retrieved {len(retrieved)} RAG context chunk(s) from ChromaDB.",
            f"Executed {len(executed)} deterministic Python tool(s):",
        ]
        for item in executed:
            summary_lines.append(
                f"\n--- {item['tool']}() ---\n{json.dumps(item['result'], indent=2)}"
            )

        return {
            "mode": "offline_tool_router",
            "question": question,
            "retrieved_chunks": retrieved,
            "tool_calls": self.tools.call_history[-len(executed) :],
            "answer": "\n".join(summary_lines),
        }

    def ask(self, question: str, top_k: int = 4) -> Dict[str, Any]:
        """Answer a natural-language audit query via RAG + Python tool calling."""
        retrieved = self.index.retrieve(question, top_k=top_k)
        history_before = len(self.tools.call_history)

        if self.client is None:
            return self._offline_tool_fallback(question, retrieved)

        context_block = "\n\n".join(
            f"[Chunk {i + 1} | {c['metadata']} | dist={c['distance']}]\n{c['text']}"
            for i, c in enumerate(retrieved)
        )
        system_prompt = (
            "You are RoboVision AI Data Auditor, a precise ML dataset & training analyst. "
            "Always base your answers ONLY on the retrieved RAG context and the real outputs "
            "of the provided Python analytical tools. Whenever numerical calculations, box "
            "counts, areas, small-box detection, class distributions, or training metrics are "
            "asked, you MUST invoke the relevant Python tool(s) first and never fabricate numbers."
        )
        user_prompt = (
            f"Retrieved RAG Context from ChromaDB:\n{context_block}\n\n"
            f"User Question: {question}"
        )

        response = self.client.models.generate_content(
            model=self.gemini_model,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=0.1,
                tools=self._callable_tools,
            ),
        )

        calls_made = self.tools.call_history[history_before:]
        return {
            "mode": f"gemini ({self.gemini_model})",
            "question": question,
            "retrieved_chunks": retrieved,
            "tool_calls": calls_made,
            "answer": response.text or "",
        }


def run_demo_scenarios(auditor: RoboVisionAuditor, output_path: Path) -> List[Dict[str, Any]]:
    """Run the mandatory tool-calling audit scenarios and save outputs."""
    scenarios = [
        "Find suspiciously small bounding boxes in my dataset.",
        "Which category has the most annotations?",
        "How did the custom CNN perform during training, and how might class imbalance or box sizes affect it?",
    ]
    results: List[Dict[str, Any]] = []
    for idx, query in enumerate(scenarios, start=1):
        print(f"\n{'=' * 72}\nSCENARIO {idx}: {query}\n{'=' * 72}")
        res = auditor.ask(query)
        print(f"Mode: {res['mode']}")
        print(f"Tools invoked: {[c['tool'] for c in res['tool_calls']]}")
        print(f"\nAnswer:\n{res['answer']}\n")
        results.append(res)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    logger.info("Saved auditor demo outputs to %s", output_path)
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RoboVision AI Phase 3: Agentic RAG Data Auditor")
    parser.add_argument("--coco-path", type=Path, default=Path("data/annotations/instances.json"))
    parser.add_argument("--metrics-path", type=Path, default=Path("outputs/training_metrics.json"))
    parser.add_argument("--validation-path", type=Path, default=Path("outputs/coco_validation_report.json"))
    parser.add_argument("--chroma-dir", type=Path, default=Path("outputs/chroma_db"))
    parser.add_argument("--demo-output", type=Path, default=Path("outputs/auditor_demo_log.json"))
    parser.add_argument("--rebuild-index", action="store_true")
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--query", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    auditor = RoboVisionAuditor(
        coco_path=args.coco_path,
        metrics_path=args.metrics_path,
        validation_path=args.validation_path,
        chroma_dir=args.chroma_dir,
        rebuild_index=args.rebuild_index,
    )

    if args.demo:
        run_demo_scenarios(auditor, args.demo_output)
        return

    if args.query:
        res = auditor.ask(args.query)
        print(f"Mode: {res['mode']}")
        print(f"Tools invoked: {[c['tool'] for c in res['tool_calls']]}")
        print(f"\nAnswer:\n{res['answer']}")
        return

    print("RoboVision AI Agentic RAG Data Auditor (type 'exit' to quit)")
    while True:
        try:
            q = input("\nAudit Query> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q or q.lower() in {"exit", "quit"}:
            break
        res = auditor.ask(q)
        print(f"\n[Tools called: {[c['tool'] for c in res['tool_calls']]}]")
        print(res["answer"])


if __name__ == "__main__":
    main()
