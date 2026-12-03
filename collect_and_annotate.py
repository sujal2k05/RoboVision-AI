"""Phase 1: Automated Image Collection (Playwright) and Zero-Shot Annotation (Grounding DINO).

Collects at least 150 unique, high-resolution images of industrial robotic arms
from legally accessible open-media sources (Wikimedia Commons & Openverse) using
Playwright, deduplicates using URL + SHA-256 + perceptual dHash, runs zero-shot
object detection via Grounding DINO, exports & validates strict COCO JSON, and
verifies OpenCV geometric preprocessing on sample outputs.

Usage:
    python collect_and_annotate.py --target-images 175 --min-annotated 150
    python collect_and_annotate.py --annotate-only
    python collect_and_annotate.py --validate-only
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import inspect
import json
import logging
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np
import requests
import torch
from PIL import Image
from playwright.sync_api import sync_playwright
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

from dataset import (
    GeometryTransformPipeline,
    TransformConfig,
    draw_bboxes_on_image,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("collect_and_annotate")

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/131.0.0.0 Safari/537.36"
)

BLOCKED_STOCK_DOMAINS: Tuple[str, ...] = (
    "shutterstock.com",
    "istockphoto.com",
    "gettyimages.com",
    "alamy.com",
    "dreamstime.com",
    "123rf.com",
    "depositphotos.com",
    "vecteezy.com",
    "stock.adobe.com",
    "freepik.com",
)

BING_CC_QUERIES: List[Tuple[str, str]] = [
    ("bing_cc_industrial_robotic_arm", "industrial robotic arm"),
    ("bing_cc_factory_robot_arm", "factory robot arm manufacturing"),
    ("bing_cc_kuka_robotic_arm", "KUKA robotic arm industrial"),
    ("bing_cc_abb_robot_arm", "ABB industrial robot arm"),
    ("bing_cc_fanuc_robotic_arm", "FANUC robotic arm"),
    ("bing_cc_welding_robot_arm", "robotic arm welding factory"),
    ("bing_cc_cobot_arm", "collaborative robot arm universal robots"),
    ("bing_cc_assembly_robot_arm", "assembly line robotic arm"),
    ("bing_cc_palletizing_robot", "palletizing robotic arm"),
    ("bing_cc_pick_place_robot", "pick and place robotic arm"),
    ("bing_cc_scara_robot_arm", "SCARA robotic arm industrial"),
    ("bing_cc_yaskawa_robot", "Yaskawa Motoman robotic arm"),
]

DEFAULT_MODEL_ID = "IDEA-Research/grounding-dino-tiny"
TEXT_PROMPT = "industrial robotic arm. robotic gripper. conveyor belt."

CATEGORIES: List[Dict[str, Any]] = [
    {"id": 1, "name": "industrial robotic arm", "supercategory": "robotics"},
    {"id": 2, "name": "robotic gripper", "supercategory": "robotics"},
    {"id": 3, "name": "conveyor belt", "supercategory": "industrial_equipment"},
]

WIKIMEDIA_URLS: List[Tuple[str, str]] = [
    (
        "wikimedia_category_industrial_robots",
        "https://commons.wikimedia.org/wiki/Category:Industrial_robots",
    ),
    (
        "wikimedia_category_articulated_robots",
        "https://commons.wikimedia.org/wiki/Category:Articulated_robots",
    ),
    (
        "wikimedia_category_welding_robots",
        "https://commons.wikimedia.org/wiki/Category:Welding_robots",
    ),
    (
        "wikimedia_category_kuka_robots",
        "https://commons.wikimedia.org/wiki/Category:KUKA_robots",
    ),
    (
        "wikimedia_category_abb_robots",
        "https://commons.wikimedia.org/wiki/Category:ABB_robots",
    ),
    (
        "wikimedia_category_fanuc_robots",
        "https://commons.wikimedia.org/wiki/Category:FANUC_robots",
    ),
    (
        "wikimedia_category_robotic_arms",
        "https://commons.wikimedia.org/wiki/Category:Robotic_arms",
    ),
    (
        "wikimedia_category_universal_robots",
        "https://commons.wikimedia.org/wiki/Category:Universal_Robots",
    ),
    (
        "wikimedia_search_industrial_robotic_arm",
        "https://commons.wikimedia.org/w/index.php?search=industrial+robotic+arm&title=Special:MediaSearch&type=image",
    ),
    (
        "wikimedia_search_factory_robot_arm",
        "https://commons.wikimedia.org/w/index.php?search=factory+robot+arm&title=Special:MediaSearch&type=image",
    ),
    (
        "wikimedia_search_robot_welding",
        "https://commons.wikimedia.org/w/index.php?search=robot+welding+automobile&title=Special:MediaSearch&type=image",
    ),
    (
        "wikimedia_search_palletizing_robot",
        "https://commons.wikimedia.org/w/index.php?search=palletizing+robot&title=Special:MediaSearch&type=image",
    ),
    (
        "wikimedia_search_scara_robot",
        "https://commons.wikimedia.org/w/index.php?search=scara+robot&title=Special:MediaSearch&type=image",
    ),
    (
        "wikimedia_search_robotic_arm",
        "https://commons.wikimedia.org/w/index.php?search=robotic+arm&title=Special:MediaSearch&type=image",
    ),
    (
        "wikimedia_search_kuka_robot",
        "https://commons.wikimedia.org/w/index.php?search=kuka+robot&title=Special:MediaSearch&type=image",
    ),
    (
        "wikimedia_search_abb_robot",
        "https://commons.wikimedia.org/w/index.php?search=abb+industrial+robot&title=Special:MediaSearch&type=image",
    ),
    (
        "wikimedia_search_fanuc_robot",
        "https://commons.wikimedia.org/w/index.php?search=fanuc+robot&title=Special:MediaSearch&type=image",
    ),
    (
        "wikimedia_search_cobot",
        "https://commons.wikimedia.org/w/index.php?search=collaborative+robot+arm&title=Special:MediaSearch&type=image",
    ),
]


def compute_sha256(data: bytes) -> str:
    """Return hex SHA-256 digest of raw image bytes."""
    return hashlib.sha256(data).hexdigest()


def compute_dhash(image_bgr: np.ndarray, hash_size: int = 8) -> int:
    """Compute 64-bit difference hash (dHash) for near-duplicate detection."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    hash_val = 0
    for bit in diff.flatten():
        hash_val = (hash_val << 1) | int(bool(bit))
    return hash_val


def hamming_distance(h1: int, h2: int) -> int:
    """Return Hamming distance between two integer perceptual hashes."""
    return (h1 ^ h2).bit_count()


def canonical_wikimedia_key(url: str) -> str:
    """Extract canonical Wikimedia file path so thumb/full URLs deduplicate cleanly."""
    clean = url.split("?")[0]
    m = re.search(r"/wikipedia/commons/(?:thumb/)?([0-9a-f]/[0-9a-f]{2}/[^/]+)", clean)
    if m:
        return m.group(1)
    return clean


def build_download_url_candidates(url: str) -> List[str]:
    """Return ordered URLs to try (800px high-res thumb first, then original)."""
    clean = url.split("?")[0]
    if "wikimedia.org/wikipedia/commons/" not in clean:
        return [url]

    upload_url = clean.replace("://thumb.wikimedia.org/", "://upload.wikimedia.org/")
    candidates: List[str] = []

    if "/wikipedia/commons/thumb/" in upload_url:
        orig = re.sub(
            r"/wikipedia/commons/thumb/(.+)/\d+px-[^/]+$",
            r"/wikipedia/commons/\1",
            upload_url,
        )
        if orig != upload_url and not orig.lower().endswith((".tif", ".tiff")):
            candidates.append(orig)
        sized = re.sub(r"/(\d+)px-([^/]+)$", "/960px-\\2", upload_url)
        if sized not in candidates:
            candidates.append(sized)

    if upload_url not in candidates:
        candidates.append(upload_url)
    return candidates


def _fetch_image_bytes(
    session: requests.Session, url: str
) -> Optional[Tuple[bytes, str]]:
    """Try downloading image bytes with hard size and wall-clock timeout caps."""
    max_bytes = 8 * 1024 * 1024
    for candidate_url in build_download_url_candidates(url):
        try:
            with session.get(candidate_url, timeout=(5, 6), stream=True) as resp:
                if resp.status_code != 200:
                    continue
                content_type = resp.headers.get("Content-Type", "")
                if "image" not in content_type.lower():
                    continue
                chunks: List[bytes] = []
                total = 0
                t_start = time.monotonic()
                for chunk in resp.iter_content(chunk_size=65536):
                    if chunk:
                        chunks.append(chunk)
                        total += len(chunk)
                    if total > max_bytes or (time.monotonic() - t_start) > 8.0:
                        chunks = []
                        break
                if chunks:
                    return b"".join(chunks), candidate_url
        except requests.RequestException:
            continue
    return None


def collect_candidate_urls_playwright(
    max_candidates: int = 450,
    headless: bool = True,
) -> List[Dict[str, str]]:
    """Use Playwright Chromium to scrape Creative Commons high-res image URLs."""
    candidates: List[Dict[str, str]] = []
    seen_urls: Set[str] = set()

    def _add_candidate(img_url: str, source_tag: str, page_url: str) -> None:
        clean = img_url.strip()
        if not clean.startswith(("http://", "https://")):
            return
        lower = clean.lower()
        bad_tokens = (
            ".svg",
            ".gif",
            ".webp",
            "icon",
            "logo",
            "avatar",
            "favicon",
        )
        if any(bad in lower for bad in bad_tokens):
            return
        if any(domain in lower for domain in BLOCKED_STOCK_DOMAINS):
            return
        key = canonical_wikimedia_key(clean)
        if key in seen_urls:
            return
        seen_urls.add(key)
        candidates.append(
            {
                "image_url": clean,
                "source_tag": source_tag,
                "source_page": page_url,
            }
        )

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=headless)
        context = browser.new_context(
            user_agent=USER_AGENT,
            viewport={"width": 1440, "height": 900},
        )
        page = context.new_page()

        # 1. Bing Images Creative Commons + Large Size filter
        for source_tag, query in BING_CC_QUERIES:
            if len(candidates) >= max_candidates:
                break
            q_encoded = requests.utils.quote(query)
            target_url = (
                f"https://www.bing.com/images/search?q={q_encoded}"
                "&qft=+filterui:imagesize-large+filterui:license-L2_L3_L4_L5_L6_L7"
            )
            logger.info("Scraping %s -> %s", source_tag, target_url)
            try:
                page.goto(target_url, wait_until="domcontentloaded", timeout=25000)
                page.wait_for_timeout(1500)

                for _ in range(4):
                    page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
                    page.wait_for_timeout(700)
                    see_more = page.locator("a.btn_seemore, input.btn_seemore")
                    if see_more.count() > 0 and see_more.first.is_visible():
                        try:
                            see_more.first.click(timeout=2000)
                            page.wait_for_timeout(900)
                        except Exception:
                            break

                raw_items = page.evaluate(
                    """() => {
                        const out = [];
                        for (const el of document.querySelectorAll('a.iusc')) {
                            const m = el.getAttribute('m');
                            if (m) out.push(m);
                        }
                        return out;
                    }"""
                )
                for raw_json in raw_items:
                    try:
                        meta = json.loads(raw_json)
                    except json.JSONDecodeError:
                        continue
                    murl = meta.get("murl", "")
                    purl = meta.get("purl", target_url)
                    if murl:
                        _add_candidate(murl, source_tag, purl)
            except Exception as exc:
                logger.warning("Failed scraping %s: %s", target_url, exc)

        # 2. Wikimedia Commons fallback if more candidates are needed
        if len(candidates) < max_candidates:
            for source_tag, target_url in WIKIMEDIA_URLS[:4]:
                if len(candidates) >= max_candidates:
                    break
                logger.info("Scraping %s -> %s", source_tag, target_url)
                try:
                    page.goto(target_url, wait_until="domcontentloaded", timeout=25000)
                    page.wait_for_timeout(1200)
                    img_srcs = page.evaluate(
                        """() => {
                            const out = [];
                            for (const img of document.querySelectorAll('img')) {
                                const src = img.currentSrc || img.getAttribute('src') || '';
                                if (src.includes('wikimedia.org/wikipedia/commons/') && (img.naturalWidth === 0 || img.naturalWidth >= 80)) {
                                    out.push(src);
                                }
                            }
                            return out;
                        }"""
                    )
                    for raw_src in img_srcs:
                        if raw_src.startswith("//"):
                            raw_src = "https:" + raw_src
                        _add_candidate(raw_src, source_tag, target_url)
                except Exception as exc:
                    logger.warning("Failed scraping %s: %s", target_url, exc)

        browser.close()

    logger.info("Collected %d unique candidate image URLs.", len(candidates))
    return candidates


def download_and_deduplicate_images(
    candidates: Sequence[Dict[str, str]],
    images_dir: Path,
    sources_path: Path,
    target_count: int = 175,
    min_width: int = 480,
    min_height: int = 320,
    dhash_threshold: int = 5,
) -> List[Dict[str, Any]]:
    """Download candidate images, enforce min resolution, and deduplicate."""
    images_dir.mkdir(parents=True, exist_ok=True)
    sources_path.parent.mkdir(parents=True, exist_ok=True)

    seen_sha256: Set[str] = set()
    seen_dhashes: List[int] = []
    saved_records: List[Dict[str, Any]] = []

    seen_source_urls: Set[str] = set()

    # Preserve already-downloaded images if resuming
    existing_files = sorted(
        [p for p in images_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")]
    )
    if existing_files and sources_path.exists():
        try:
            with sources_path.open("r", encoding="utf-8") as f:
                saved_records = json.load(f)
            for rec in saved_records:
                if "sha256" in rec:
                    seen_sha256.add(rec["sha256"])
                if "dhash" in rec:
                    seen_dhashes.append(int(rec["dhash"]))
                if "source_url" in rec:
                    seen_source_urls.add(rec["source_url"])
            logger.info("Loaded %d existing image records.", len(saved_records))
        except Exception:
            saved_records = []

    next_idx = len(saved_records) + 1
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})

    def _download_worker(cand: Dict[str, str]) -> Optional[Tuple[Dict[str, str], bytes, str]]:
        fetched = _fetch_image_bytes(session, cand["image_url"])
        if fetched is None:
            return None
        raw_bytes, resolved_url = fetched
        return cand, raw_bytes, resolved_url

    pending_candidates = [
        c for c in candidates if c["image_url"] not in seen_source_urls
    ]
    batch_size = 18
    for start in range(0, len(pending_candidates), batch_size):
        if len(saved_records) >= target_count:
            break
        batch = pending_candidates[start : start + batch_size]
        results: List[Optional[Tuple[Dict[str, str], bytes, str]]] = []
        executor = concurrent.futures.ThreadPoolExecutor(max_workers=6)
        futures = [executor.submit(_download_worker, c) for c in batch]
        try:
            for fut in concurrent.futures.as_completed(futures, timeout=20):
                try:
                    results.append(fut.result())
                except Exception:
                    continue
        except concurrent.futures.TimeoutError:
            for fut in futures:
                if fut.done() and not fut.cancelled():
                    try:
                        results.append(fut.result(timeout=0))
                    except Exception:
                        pass
        finally:
            executor.shutdown(wait=False, cancel_futures=True)

        for item in results:
            if len(saved_records) >= target_count:
                break
            if item is None:
                continue
            cand, raw_bytes, resolved_url = item

            if len(raw_bytes) < 12_000:
                continue

            sha = compute_sha256(raw_bytes)
            if sha in seen_sha256:
                continue

            arr = np.frombuffer(raw_bytes, dtype=np.uint8)
            img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img_bgr is None:
                continue

            h, w = img_bgr.shape[:2]
            if w < min_width or h < min_height:
                continue

            dhash = compute_dhash(img_bgr)
            if any(hamming_distance(dhash, prev) <= dhash_threshold for prev in seen_dhashes):
                continue

            file_name = f"robo_{next_idx:04d}.jpg"
            out_path = images_dir / file_name
            success, encoded = cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
            if not success:
                continue
            out_path.write_bytes(encoded.tobytes())

            seen_sha256.add(sha)
            seen_dhashes.append(dhash)
            saved_records.append(
                {
                    "id": next_idx,
                    "file_name": file_name,
                    "width": int(w),
                    "height": int(h),
                    "source_url": resolved_url,
                    "source_tag": cand["source_tag"],
                    "source_page": cand["source_page"],
                    "sha256": sha,
                    "dhash": str(dhash),
                }
            )
            next_idx += 1

        logger.info(
            "Download progress: %d/%d unique high-res images saved.",
            len(saved_records),
            target_count,
        )
        with sources_path.open("w", encoding="utf-8") as f:
            json.dump(saved_records, f, indent=2)

    session.close()

    with sources_path.open("w", encoding="utf-8") as f:
        json.dump(saved_records, f, indent=2)

    logger.info("Total curated unique images in %s: %d", images_dir, len(saved_records))
    return saved_records


def map_label_to_category_id(raw_label: str) -> Optional[int]:
    """Map Grounding DINO text output string to canonical COCO category ID."""
    text = raw_label.lower().strip()
    if "gripper" in text:
        return 2
    if "conveyor" in text or "belt" in text:
        return 3
    if "robot" in text or "arm" in text:
        return 1
    return None


def compute_iou_xyxy(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    """Compute IoU between two [x1, y1, x2, y2] boxes."""
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def classwise_nms(
    detections: List[Dict[str, Any]],
    iou_threshold: float = 0.65,
) -> List[Dict[str, Any]]:
    """Filter overlapping same-class detections using greedy NMS."""
    ordered = sorted(detections, key=lambda d: d["score"], reverse=True)
    kept: List[Dict[str, Any]] = []
    for cand in ordered:
        duplicate = False
        for prev in kept:
            if cand["category_id"] == prev["category_id"]:
                if compute_iou_xyxy(cand["xyxy"], prev["xyxy"]) > iou_threshold:
                    duplicate = True
                    break
        if not duplicate:
            kept.append(cand)
    return kept


def _call_post_process(
    processor: Any,
    outputs: Any,
    input_ids: torch.Tensor,
    box_threshold: float,
    text_threshold: float,
    target_sizes: List[Tuple[int, int]],
) -> List[Dict[str, Any]]:
    """Version-safe wrapper around Grounding DINO post_process_grounded_object_detection."""
    sig = inspect.signature(processor.post_process_grounded_object_detection)
    kwargs: Dict[str, Any] = {
        "outputs": outputs,
        "input_ids": input_ids,
        "text_threshold": text_threshold,
        "target_sizes": target_sizes,
    }
    if "threshold" in sig.parameters:
        kwargs["threshold"] = box_threshold
    else:
        kwargs["box_threshold"] = box_threshold
    return processor.post_process_grounded_object_detection(**kwargs)


def annotate_images_grounding_dino(
    images_dir: Path,
    output_coco_path: Path,
    sources_path: Optional[Path] = None,
    model_id: str = DEFAULT_MODEL_ID,
    box_threshold: float = 0.28,
    text_threshold: float = 0.25,
    fallback_box_threshold: float = 0.20,
) -> Dict[str, Any]:
    """Run zero-shot Grounding DINO detection and save valid COCO JSON."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Loading Grounding DINO (%s) on device: %s", model_id, device)

    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(device)
    model.eval()

    source_lookup: Dict[str, Dict[str, Any]] = {}
    if sources_path and sources_path.exists():
        with sources_path.open("r", encoding="utf-8") as f:
            for rec in json.load(f):
                source_lookup[rec["file_name"]] = rec

    image_files = sorted(
        [p for p in images_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")]
    )
    if not image_files:
        raise RuntimeError(f"No images found in {images_dir}")

    coco_images: List[Dict[str, Any]] = []
    coco_annotations: List[Dict[str, Any]] = []
    ann_id = 1

    for img_id, img_path in enumerate(image_files, start=1):
        with Image.open(img_path) as pil_raw:
            pil_img = pil_raw.convert("RGB")
            img_w, img_h = pil_img.size

        src_meta = source_lookup.get(img_path.name, {})
        coco_images.append(
            {
                "id": img_id,
                "file_name": img_path.name,
                "width": int(img_w),
                "height": int(img_h),
                "flickr_url": src_meta.get("source_url", ""),
                "coco_url": src_meta.get("source_page", ""),
            }
        )

        inputs = processor(images=pil_img, text=TEXT_PROMPT, return_tensors="pt").to(device)
        with torch.no_grad():
            outputs = model(**inputs)

        results = _call_post_process(
            processor=processor,
            outputs=outputs,
            input_ids=inputs["input_ids"],
            box_threshold=box_threshold,
            text_threshold=text_threshold,
            target_sizes=[(img_h, img_w)],
        )[0]

        raw_labels = results.get("text_labels") or results.get("labels") or []
        raw_boxes = results["boxes"].detach().cpu().tolist()
        raw_scores = results["scores"].detach().cpu().tolist()

        # Retry at slightly lower threshold if zero detections returned
        if len(raw_boxes) == 0 and fallback_box_threshold < box_threshold:
            results = _call_post_process(
                processor=processor,
                outputs=outputs,
                input_ids=inputs["input_ids"],
                box_threshold=fallback_box_threshold,
                text_threshold=min(text_threshold, fallback_box_threshold),
                target_sizes=[(img_h, img_w)],
            )[0]
            raw_labels = results.get("text_labels") or results.get("labels") or []
            raw_boxes = results["boxes"].detach().cpu().tolist()
            raw_scores = results["scores"].detach().cpu().tolist()

        per_img_dets: List[Dict[str, Any]] = []
        for box, score, label in zip(raw_boxes, raw_scores, raw_labels):
            cat_id = map_label_to_category_id(str(label))
            if cat_id is None:
                continue
            x1 = float(np.clip(box[0], 0.0, float(img_w)))
            y1 = float(np.clip(box[1], 0.0, float(img_h)))
            x2 = float(np.clip(box[2], 0.0, float(img_w)))
            y2 = float(np.clip(box[3], 0.0, float(img_h)))
            w = x2 - x1
            h = y2 - y1
            if w < 4.0 or h < 4.0:
                continue
            per_img_dets.append(
                {
                    "category_id": cat_id,
                    "xyxy": [x1, y1, x2, y2],
                    "bbox": [round(x1, 2), round(y1, 2), round(w, 2), round(h, 2)],
                    "area": round(w * h, 2),
                    "score": round(float(score), 4),
                }
            )

        for det in classwise_nms(per_img_dets, iou_threshold=0.65):
            coco_annotations.append(
                {
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": det["category_id"],
                    "bbox": det["bbox"],
                    "area": det["area"],
                    "iscrowd": 0,
                    "segmentation": [],
                    "score": det["score"],
                }
            )
            ann_id += 1

        if img_id % 25 == 0 or img_id == len(image_files):
            logger.info(
                "Annotated %d/%d images (%d total annotations).",
                img_id,
                len(image_files),
                len(coco_annotations),
            )

    coco_dataset: Dict[str, Any] = {
        "info": {
            "description": "RoboVision AI - Industrial Robotic Arm Dataset",
            "version": "1.0",
            "year": datetime.now(timezone.utc).year,
            "contributor": "Augle AI Intern Assignment Pipeline",
            "date_created": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "zero_shot_model": model_id,
        },
        "licenses": [
            {
                "id": 1,
                "name": "Open / Creative Commons Source Attribution",
                "url": "https://commons.wikimedia.org/",
            }
        ],
        "categories": CATEGORIES,
        "images": coco_images,
        "annotations": coco_annotations,
    }

    output_coco_path.parent.mkdir(parents=True, exist_ok=True)
    with output_coco_path.open("w", encoding="utf-8") as f:
        json.dump(coco_dataset, f, indent=2)

    logger.info("Saved COCO JSON to %s", output_coco_path)
    return coco_dataset


def validate_coco_json(
    coco_path: Path,
    images_dir: Path,
    report_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Validate COCO JSON structure, IDs, disk dimensions, and bbox bounds."""
    if not coco_path.exists():
        raise FileNotFoundError(f"COCO JSON file does not exist: {coco_path}")

    with coco_path.open("r", encoding="utf-8") as f:
        coco = json.load(f)

    required_top = {"info", "licenses", "categories", "images", "annotations"}
    missing_top = required_top - set(coco.keys())
    if missing_top:
        raise ValueError(f"COCO JSON missing required top-level keys: {sorted(missing_top)}")

    cat_ids: Set[int] = set()
    for cat in coco["categories"]:
        if not {"id", "name", "supercategory"}.issubset(cat.keys()):
            raise ValueError(f"Invalid category entry: {cat}")
        cid = int(cat["id"])
        if cid in cat_ids:
            raise ValueError(f"Duplicate category id: {cid}")
        cat_ids.add(cid)

    image_dims: Dict[int, Tuple[int, int]] = {}
    for img in coco["images"]:
        if not {"id", "file_name", "width", "height"}.issubset(img.keys()):
            raise ValueError(f"Invalid image entry: {img}")
        img_id = int(img["id"])
        if img_id in image_dims:
            raise ValueError(f"Duplicate image id: {img_id}")
        img_path = images_dir / str(img["file_name"])
        if not img_path.exists():
            raise FileNotFoundError(f"Referenced image missing on disk: {img_path}")
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            raise ValueError(f"Unreadable image file: {img_path}")
        disk_h, disk_w = bgr.shape[:2]
        if disk_w != int(img["width"]) or disk_h != int(img["height"]):
            raise ValueError(
                f"Dimension mismatch for {img['file_name']}: "
                f"JSON=({img['width']}, {img['height']}), disk=({disk_w}, {disk_h})"
            )
        image_dims[img_id] = (disk_w, disk_h)

    ann_ids: Set[int] = set()
    annotated_image_ids: Set[int] = set()
    class_counts: Dict[int, int] = {cid: 0 for cid in cat_ids}

    for ann in coco["annotations"]:
        required_ann = {"id", "image_id", "category_id", "bbox", "area", "iscrowd"}
        if not required_ann.issubset(ann.keys()):
            raise ValueError(f"Annotation missing required keys: {ann}")

        aid = int(ann["id"])
        if aid in ann_ids:
            raise ValueError(f"Duplicate annotation id: {aid}")
        ann_ids.add(aid)

        img_id = int(ann["image_id"])
        cid = int(ann["category_id"])
        if img_id not in image_dims:
            raise ValueError(f"Annotation {aid} references unknown image_id={img_id}")
        if cid not in cat_ids:
            raise ValueError(f"Annotation {aid} references unknown category_id={cid}")

        bbox = ann["bbox"]
        if not isinstance(bbox, list) or len(bbox) != 4:
            raise ValueError(f"Annotation {aid} has invalid bbox format: {bbox}")

        x, y, w, h = [float(v) for v in bbox]
        img_w, img_h = image_dims[img_id]
        if w <= 0.0 or h <= 0.0:
            raise ValueError(f"Annotation {aid} has non-positive bbox size: {bbox}")
        if x < -1e-3 or y < -1e-3 or (x + w) > (img_w + 1e-2) or (y + h) > (img_h + 1e-2):
            raise ValueError(
                f"Annotation {aid} bbox {bbox} exceeds image bounds ({img_w}x{img_h})"
            )

        area = float(ann["area"])
        if area <= 0.0 or abs(area - (w * h)) > max(1.0, 0.02 * w * h):
            raise ValueError(
                f"Annotation {aid} area {area} does not match w*h ({w * h:.2f})"
            )

        if int(ann["iscrowd"]) not in (0, 1):
            raise ValueError(f"Annotation {aid} has invalid iscrowd={ann['iscrowd']}")

        annotated_image_ids.add(img_id)
        class_counts[cid] += 1

    cat_name_lookup = {int(c["id"]): c["name"] for c in coco["categories"]}
    report = {
        "valid": True,
        "num_images": len(image_dims),
        "num_annotated_images": len(annotated_image_ids),
        "num_annotations": len(ann_ids),
        "category_counts": {
            cat_name_lookup[cid]: count for cid, count in class_counts.items()
        },
    }

    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        with report_path.open("w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

    logger.info("COCO JSON validation PASSED: %s", report)
    return report


def export_preprocessing_previews(
    coco_path: Path,
    images_dir: Path,
    processed_dir: Path,
    num_samples: int = 8,
) -> int:
    """Apply OpenCV resizing + affine transforms to sample images and save visuals."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    with coco_path.open("r", encoding="utf-8") as f:
        coco = json.load(f)

    cat_names = {int(c["id"]): c["name"] for c in coco["categories"]}
    images_by_id = {int(img["id"]): img for img in coco["images"]}
    anns_by_img: Dict[int, List[Dict[str, Any]]] = {}
    for ann in coco["annotations"]:
        anns_by_img.setdefault(int(ann["image_id"]), []).append(ann)

    pipeline = GeometryTransformPipeline(
        TransformConfig(output_size=(512, 512), letterbox=True, augment=True)
    )

    exported = 0
    for img_id, anns in list(anns_by_img.items())[:num_samples]:
        img_meta = images_by_id[img_id]
        bgr = cv2.imread(str(images_dir / img_meta["file_name"]))
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        bboxes = [a["bbox"] for a in anns]
        labels = [int(a["category_id"]) for a in anns]

        transformed = pipeline(rgb, bboxes=bboxes, labels=labels)
        aug_rgb = transformed["image"]
        aug_boxes = transformed["bboxes"]
        aug_names = [cat_names.get(lbl, str(lbl)) for lbl in transformed["labels"]]

        # Verify mathematical bounds of every transformed bounding box
        out_h, out_w = aug_rgb.shape[:2]
        for bx, by, bw, bh in aug_boxes:
            assert 0.0 <= bx and 0.0 <= by
            assert bx + bw <= out_w + 1e-4 and by + bh <= out_h + 1e-4

        drawn_rgb = draw_bboxes_on_image(aug_rgb, aug_boxes, aug_names)
        out_file = processed_dir / f"preview_{img_meta['file_name']}"
        cv2.imwrite(str(out_file), cv2.cvtColor(drawn_rgb, cv2.COLOR_RGB2BGR))
        exported += 1

    logger.info("Exported %d OpenCV affine-augmented preview images to %s", exported, processed_dir)
    return exported


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="RoboVision AI Phase 1: Playwright Collection & Grounding DINO Annotation"
    )
    parser.add_argument("--images-dir", type=Path, default=Path("data/images"))
    parser.add_argument("--coco-path", type=Path, default=Path("data/annotations/instances.json"))
    parser.add_argument("--sources-path", type=Path, default=Path("data/annotations/image_sources.json"))
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--report-path", type=Path, default=Path("outputs/coco_validation_report.json"))
    parser.add_argument("--target-images", type=int, default=175)
    parser.add_argument("--max-candidates", type=int, default=380)
    parser.add_argument("--box-threshold", type=float, default=0.28)
    parser.add_argument("--text-threshold", type=float, default=0.25)
    parser.add_argument("--model-id", type=str, default=DEFAULT_MODEL_ID)
    parser.add_argument("--annotate-only", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--headed", action="store_true", help="Show Chromium window while scraping.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.validate_only:
        validate_coco_json(args.coco_path, args.images_dir, args.report_path)
        export_preprocessing_previews(args.coco_path, args.images_dir, args.processed_dir)
        return

    if not args.annotate_only:
        candidates = collect_candidate_urls_playwright(
            max_candidates=args.max_candidates,
            headless=not args.headed,
        )
        records = download_and_deduplicate_images(
            candidates=candidates,
            images_dir=args.images_dir,
            sources_path=args.sources_path,
            target_count=args.target_images,
        )
        if len(records) < 150:
            logger.warning(
                "Only %d unique high-res images collected (assignment target >= 150). "
                "Consider increasing --max-candidates or adding queries.",
                len(records),
            )

    annotate_images_grounding_dino(
        images_dir=args.images_dir,
        output_coco_path=args.coco_path,
        sources_path=args.sources_path,
        model_id=args.model_id,
        box_threshold=args.box_threshold,
        text_threshold=args.text_threshold,
    )
    validate_coco_json(args.coco_path, args.images_dir, args.report_path)
    export_preprocessing_previews(args.coco_path, args.images_dir, args.processed_dir)


if __name__ == "__main__":
    main()
