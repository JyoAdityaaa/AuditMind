"""
core/ocr_rapid.py — Optional RapidOCR (PP-OCRv5 mobile ONNX) backend for AuditMind.

Provides:
- Lazy thread-safe singleton RapidOCR engine configured for 200-DPI CPU pages.
- Page rendering (200 DPI grayscale), inference, vertical-overlap row grouping,
  proportional word splitting, and PDF-point bbox normalization.
- Fail-safe API: never raises; returns None on error so ocr_page() falls back
  to the Tesseract pipeline cleanly.
"""

import logging
import os
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

try:
    import fitz
except ImportError:
    fitz = None

try:
    import numpy as np
except ImportError:
    np = None

logger = logging.getLogger("AuditMind_OCR_Rapid")

_RAPID_DEFAULT_DPI = 200.0
_RAPID_DEFAULT_MAX_SIDE_LEN = 1600
_RAPID_TEXT_SCORE = 0.3

_engine_lock = threading.Lock()
_rapid_engine: Any = None
_rapid_engine_cfg: Optional[Tuple[int, bool, int]] = None


def _parse_bool_env(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in ("1", "true", "yes")


def get_rapid_dpi() -> float:
    raw = os.getenv("RAPID_DPI", "").strip()
    if not raw:
        return _RAPID_DEFAULT_DPI
    try:
        return max(72.0, float(raw))
    except ValueError:
        return _RAPID_DEFAULT_DPI


def is_rapid_id_rereads_enabled() -> bool:
    return _parse_bool_env("RAPID_ID_REREADS", True)


def get_rapid_runtime_config() -> Tuple[int, bool, int]:
    """Returns (max_side_len, use_cls, intra_threads) from env with production defaults."""
    raw_msl = os.getenv("RAPID_MAX_SIDE_LEN", "").strip()
    try:
        max_side_len = max(320, int(raw_msl)) if raw_msl else _RAPID_DEFAULT_MAX_SIDE_LEN
    except ValueError:
        max_side_len = _RAPID_DEFAULT_MAX_SIDE_LEN

    use_cls = _parse_bool_env("RAPID_USE_CLS", False)

    default_threads = min(4, os.cpu_count() or 1)
    raw_threads = os.getenv("RAPID_ONNX_THREADS", "").strip()
    try:
        intra_threads = max(1, int(raw_threads)) if raw_threads else default_threads
    except ValueError:
        intra_threads = default_threads

    return max_side_len, use_cls, intra_threads


def reset_rapid_engine() -> None:
    """Clears the cached RapidOCR singleton (primarily for tests)."""
    global _rapid_engine, _rapid_engine_cfg
    with _engine_lock:
        _rapid_engine = None
        _rapid_engine_cfg = None


def _get_rapid_engine() -> Any:
    """Returns a lazy thread-safe singleton RapidOCR engine, or None on error."""
    global _rapid_engine, _rapid_engine_cfg
    cfg_key = get_rapid_runtime_config()
    max_side_len, use_cls, intra_threads = cfg_key

    if _rapid_engine is not None and _rapid_engine_cfg == cfg_key:
        return _rapid_engine

    with _engine_lock:
        if _rapid_engine is not None and _rapid_engine_cfg == cfg_key:
            return _rapid_engine
        try:
            from rapidocr import LangRec, ModelType, OCRVersion, RapidOCR

            params = {
                "Global.text_score": _RAPID_TEXT_SCORE,
                "Global.max_side_len": max_side_len,
                "Global.use_cls": use_cls,
                "EngineConfig.onnxruntime.intra_op_num_threads": intra_threads,
                "EngineConfig.onnxruntime.inter_op_num_threads": 1,
                "Det.ocr_version": OCRVersion.PPOCRV5,
                "Det.model_type": ModelType.MOBILE,
                "Cls.ocr_version": OCRVersion.PPOCRV5,
                "Cls.model_type": ModelType.MOBILE,
                "Rec.ocr_version": OCRVersion.PPOCRV5,
                "Rec.model_type": ModelType.MOBILE,
                "Rec.lang_type": LangRec.EN,
            }
            _rapid_engine = RapidOCR(params=params)
            _rapid_engine_cfg = cfg_key
            return _rapid_engine
        except Exception as exc:
            logger.warning("RapidOCR initialization failed: %s", exc)
            return None


def _px_rect_to_pdf_bbox(
    px0: float,
    py0: float,
    px1: float,
    py1: float,
    page_rect: Any,
    dpi: float,
    inv_mat: Any = None,
    pix_offset: Tuple[int, int] = (0, 0),
) -> List[float]:
    """Maps upright image pixel coordinates [px0, py0, px1, py1] to PDF points."""
    x_min = float(page_rect.x0)
    y_min = float(page_rect.y0)
    x_max = float(page_rect.x1)
    y_max = float(page_rect.y1)

    if inv_mat is not None and fitz is not None:
        ox, oy = pix_offset
        corners = [
            fitz.Point(px0 + ox, py0 + oy) * inv_mat,
            fitz.Point(px1 + ox, py0 + oy) * inv_mat,
            fitz.Point(px1 + ox, py1 + oy) * inv_mat,
            fitz.Point(px0 + ox, py1 + oy) * inv_mat,
        ]
        pt_x0 = round(max(x_min, min(x_max, min(p.x for p in corners))), 2)
        pt_x1 = round(max(x_min, min(x_max, max(p.x for p in corners))), 2)
        pt_top = round(max(y_min, min(y_max, min(p.y for p in corners))), 2)
        pt_bottom = round(max(y_min, min(y_max, max(p.y for p in corners))), 2)
    else:
        scale = dpi / 72.0
        pt_x0 = round(max(x_min, min(x_max, x_min + px0 / scale)), 2)
        pt_top = round(max(y_min, min(y_max, y_min + py0 / scale)), 2)
        pt_x1 = round(max(x_min, min(x_max, x_min + px1 / scale)), 2)
        pt_bottom = round(max(y_min, min(y_max, y_min + py1 / scale)), 2)

    if pt_x0 > pt_x1:
        pt_x0, pt_x1 = pt_x1, pt_x0
    if pt_top > pt_bottom:
        pt_top, pt_bottom = pt_bottom, pt_top
    return [pt_x0, pt_top, pt_x1, pt_bottom]


def _split_box_to_words(
    px0: float,
    py0: float,
    px1: float,
    py1: float,
    text: str,
    conf: float,
    page_rect: Any,
    dpi: float,
    inv_mat: Any = None,
    pix_offset: Tuple[int, int] = (0, 0),
) -> List[Dict[str, Any]]:
    """Splits a text box on whitespace, dividing its x-range by character count."""
    tokens = text.split()
    if not tokens:
        return []

    if len(tokens) == 1:
        return [
            {
                "text": tokens[0],
                "bbox": _px_rect_to_pdf_bbox(
                    px0, py0, px1, py1, page_rect, dpi, inv_mat, pix_offset
                ),
                "conf": conf,
            }
        ]

    # Reserve 1 char unit per inter-word space so internal gaps match realistic space width
    total_units = sum(len(tok) for tok in tokens) + (len(tokens) - 1)
    box_w = max(0.0, px1 - px0)
    words_out: List[Dict[str, Any]] = []
    char_cursor = 0

    for tok in tokens:
        tok_len = len(tok)
        start_ratio = char_cursor / total_units if total_units > 0 else 0.0
        end_ratio = (char_cursor + tok_len) / total_units if total_units > 0 else 1.0
        wx0 = px0 + box_w * start_ratio
        wx1 = px0 + box_w * end_ratio
        words_out.append(
            {
                "text": tok,
                "bbox": _px_rect_to_pdf_bbox(
                    wx0, py0, wx1, py1, page_rect, dpi, inv_mat, pix_offset
                ),
                "conf": conf,
            }
        )
        char_cursor += tok_len + 1

    return words_out


def _group_boxes_into_rows(boxes_data: List[Dict[str, Any]]) -> List[List[Dict[str, Any]]]:
    """Groups boxes by vertical overlap into reading-order rows sorted left to right."""
    if not boxes_data:
        return []

    sorted_boxes = sorted(boxes_data, key=lambda b: (b["cy"], b["px0"]))
    rows: List[Dict[str, Any]] = []

    for box in sorted_boxes:
        best_row = None
        best_overlap = 0.0
        box_h = max(1.0, box["py1"] - box["py0"])

        for row in rows:
            row_h = max(1.0, row["avg_bottom"] - row["avg_top"])
            overlap = min(box["py1"], row["avg_bottom"]) - max(box["py0"], row["avg_top"])
            min_h = min(box_h, row_h)
            if overlap > 0 and (overlap / min_h) >= 0.40 and overlap > best_overlap:
                best_overlap = overlap
                best_row = row

        if best_row is not None:
            best_row["items"].append(box)
            n = len(best_row["items"])
            best_row["avg_top"] = sum(it["py0"] for it in best_row["items"]) / n
            best_row["avg_bottom"] = sum(it["py1"] for it in best_row["items"]) / n
            best_row["avg_cy"] = sum(it["cy"] for it in best_row["items"]) / n
        else:
            rows.append(
                {
                    "items": [box],
                    "avg_top": box["py0"],
                    "avg_bottom": box["py1"],
                    "avg_cy": box["cy"],
                }
            )

    rows.sort(key=lambda r: r["avg_cy"])
    return [sorted(r["items"], key=lambda it: it["px0"]) for r in rows]


def _build_line_records(
    raw_boxes: Any,
    raw_txts: Any,
    raw_scores: Any,
    page_rect: Any,
    dpi: float,
    inv_mat: Any = None,
    pix_offset: Tuple[int, int] = (0, 0),
) -> Tuple[List[Dict[str, Any]], int]:
    """Converts RapidOCR boxes/texts/scores into _parse_tesseract_data line records."""
    if raw_boxes is None or raw_txts is None or raw_scores is None:
        return [], 0

    box_items: List[Dict[str, Any]] = []
    for quad, txt, score in zip(raw_boxes, raw_txts, raw_scores):
        clean_txt = (txt or "").strip()
        if not clean_txt:
            continue
        try:
            conf = round(float(score) * 100.0, 2)
        except (TypeError, ValueError):
            continue

        xs = [float(pt[0]) for pt in quad]
        ys = [float(pt[1]) for pt in quad]
        px0, py0, px1, py1 = min(xs), min(ys), max(xs), max(ys)
        box_items.append(
            {
                "px0": px0,
                "py0": py0,
                "px1": px1,
                "py1": py1,
                "cy": (py0 + py1) * 0.5,
                "text": clean_txt,
                "conf": conf,
            }
        )

    raw_box_count = len(box_items)
    if not box_items:
        return [], 0

    rows = _group_boxes_into_rows(box_items)
    result_lines: List[Dict[str, Any]] = []

    for line_idx, row_boxes in enumerate(rows, start=1):
        words_info: List[Dict[str, Any]] = []
        for box in row_boxes:
            words_info.extend(
                _split_box_to_words(
                    box["px0"],
                    box["py0"],
                    box["px1"],
                    box["py1"],
                    box["text"],
                    box["conf"],
                    page_rect,
                    dpi,
                    inv_mat,
                    pix_offset,
                )
            )
        if not words_info:
            continue

        x0 = min(w["bbox"][0] for w in words_info)
        top = min(w["bbox"][1] for w in words_info)
        x1 = max(w["bbox"][2] for w in words_info)
        bottom = max(w["bbox"][3] for w in words_info)
        line_mean_conf = round(sum(w["conf"] for w in words_info) / len(words_info), 2)

        line_rec: Dict[str, Any] = {
            "block_num": 1,
            "par_num": 1,
            "line_num": line_idx,
            "bbox": [x0, top, x1, bottom],
            "confidence": line_mean_conf,
            "words": words_info,
        }
        # Flag lines below 50 instead of dropping them
        if line_mean_conf < 50.0:
            line_rec["low_confidence"] = True
        result_lines.append(line_rec)

    return result_lines, raw_box_count


def _tall_box_share(boxes: Any) -> float:
    """Returns fraction of detected boxes whose height exceeds their width."""
    if boxes is None or len(boxes) == 0:
        return 0.0
    tall = 0
    for quad in boxes:
        xs = [float(pt[0]) for pt in quad]
        ys = [float(pt[1]) for pt in quad]
        if (max(ys) - min(ys)) > (max(xs) - min(xs)):
            tall += 1
    return tall / len(boxes)


def _render_gray_page(page: Any, dpi: float, rot_angle: int) -> Tuple[Any, Any, Tuple[int, int]]:
    """Renders page to grayscale numpy array and returns (img_arr, inv_mat, pix_offset)."""
    scale = dpi / 72.0
    if rot_angle in (90, 180, 270):
        mat = fitz.Matrix(scale, scale).prerotate(rot_angle)
        pix = page.get_pixmap(matrix=mat, colorspace=fitz.csGRAY, alpha=False)
        inv_mat = ~mat
        pix_offset = (pix.x, pix.y)
    else:
        mat = fitz.Matrix(scale, scale)
        pix = page.get_pixmap(matrix=mat, colorspace=fitz.csGRAY, alpha=False)
        inv_mat = None
        pix_offset = (0, 0)
    img_arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape((pix.height, pix.width)).copy()
    pix = None
    return img_arr, inv_mat, pix_offset


def run_rapid_ocr_page(
    page: Any,
    dpi: Optional[float] = None,
    rot_angle: int = 0,
    vertical_osd_fn: Optional[Any] = None,
    meta: Optional[Dict[str, Any]] = None,
) -> Optional[Tuple[List[Dict[str, Any]], int]]:
    """
    Renders a PyMuPDF page at 200 DPI grayscale, runs RapidOCR PP-OCRv5 mobile,
    detects vertical-text 90/270 rotation after det via tall-box share (> 0.5)
    before recognition, and returns (lines, box_count) matching _parse_tesseract_data.

    Never raises: returns None on engine or runtime errors so ocr_page() can
    fall back cleanly to the Tesseract pipeline.
    """
    if fitz is None or np is None:
        logger.warning("RapidOCR unavailable: fitz or numpy missing")
        return None

    page_num = getattr(page, "number", 0) + 1
    effective_dpi = float(dpi) if dpi is not None else get_rapid_dpi()
    img_arr = None
    ori_img = None
    pre_img = None
    cropped_img_list = None
    cls_img_list = None
    rapid_res = None

    try:
        engine = _get_rapid_engine()
        if engine is None:
            return None

        from rapidocr.ch_ppocr_cls import TextClsOutput
        from rapidocr.ch_ppocr_det import TextDetOutput
        from rapidocr.ch_ppocr_rec import TextRecOutput
        from rapidocr.main import RapidOCRError

        active_rot = rot_angle
        passes = 1

        t_render_start = time.perf_counter()
        img_arr, inv_mat, pix_offset = _render_gray_page(page, effective_dpi, active_rot)
        t_render = time.perf_counter() - t_render_start

        t_det_start = time.perf_counter()
        ori_img = engine.load_img(img_arr)
        img_arr = None
        pre_img, op_record = engine.preprocess_img(ori_img)
        try:
            if engine.use_det:
                cropped_img_list, det_res = engine.detect_and_crop(pre_img, op_record)
            else:
                cropped_img_list, det_res = [pre_img], TextDetOutput()
        except RapidOCRError:
            cropped_img_list, det_res = [], TextDetOutput()
        t_det = time.perf_counter() - t_det_start

        # TODO: RapidOCR lacks reliable 90/180/270 orientation correction:
        # RAPID_USE_CLS defaults to False (no 0/180 angle classifier), and low-DPI OSD
        # can misclassify 90 vs 270 or return low confidence on short 180-deg pages.
        # Rotation check (b): share of detected boxes taller than wide after first det pass
        det_boxes = getattr(det_res, "boxes", None)
        tall_share = _tall_box_share(det_boxes)
        if active_rot == 0 and tall_share > 0.50:
            detected_rot = 90
            if vertical_osd_fn is not None:
                try:
                    osd_rot, osd_conf = vertical_osd_fn(page, page_num)
                    if osd_rot in (90, 270) and osd_conf >= 0.1:
                        detected_rot = osd_rot
                except Exception as exc:
                    logger.debug("RapidOCR Page %d: vertical OSD check failed: %s", page_num, exc)

            logger.info(
                "RapidOCR Page %d: tall_share=%.3f (>0.50); rotating %d deg before recognition",
                page_num,
                tall_share,
                detected_rot,
            )
            ori_img = None
            pre_img = None
            cropped_img_list = None
            active_rot = detected_rot
            passes = 2

            t_r2 = time.perf_counter()
            img_arr, inv_mat, pix_offset = _render_gray_page(page, effective_dpi, active_rot)
            t_render += time.perf_counter() - t_r2

            t_d2 = time.perf_counter()
            ori_img = engine.load_img(img_arr)
            img_arr = None
            pre_img, op_record = engine.preprocess_img(ori_img)
            try:
                if engine.use_det:
                    cropped_img_list, det_res = engine.detect_and_crop(pre_img, op_record)
                else:
                    cropped_img_list, det_res = [pre_img], TextDetOutput()
            except RapidOCRError:
                cropped_img_list, det_res = [], TextDetOutput()
            t_det += time.perf_counter() - t_d2

        t_cls_start = time.perf_counter()
        if engine.use_cls and cropped_img_list:
            try:
                cls_img_list, cls_res = engine.cls_and_rotate(cropped_img_list)
            except RapidOCRError:
                cls_img_list, cls_res = [], TextClsOutput()
        else:
            cls_img_list, cls_res = cropped_img_list, TextClsOutput()
        t_cls = time.perf_counter() - t_cls_start

        t_rec_start = time.perf_counter()
        if engine.use_rec and cls_img_list:
            try:
                rec_res = engine.recognize_txt(cls_img_list)
            except RapidOCRError:
                rec_res = TextRecOutput()
        else:
            rec_res = TextRecOutput()
        t_rec = time.perf_counter() - t_rec_start

        t_post_start = time.perf_counter()
        if getattr(det_res, "boxes", None) is not None and getattr(rec_res, "txts", None) is not None:
            rapid_res = engine.build_final_output(
                ori_img, det_res, cls_res, rec_res, cropped_img_list, op_record
            )
            boxes = getattr(rapid_res, "boxes", None)
            txts = getattr(rapid_res, "txts", None)
            scores = getattr(rapid_res, "scores", None)
        else:
            boxes, txts, scores = None, None, None

        if rapid_res is not None and hasattr(rapid_res, "img"):
            rapid_res.img = None
        rapid_res = None
        ori_img = None
        pre_img = None
        cropped_img_list = None
        cls_img_list = None

        lines, box_count = _build_line_records(
            boxes,
            txts,
            scores,
            page.rect,
            dpi=effective_dpi,
            inv_mat=inv_mat,
            pix_offset=pix_offset,
        )
        t_post = time.perf_counter() - t_post_start
        t_total = t_render + t_det + t_cls + t_rec + t_post

        if meta is not None:
            meta["rotation"] = active_rot
            meta["passes"] = passes
            meta["tall_share"] = round(tall_share, 3)

        logger.info(
            "RapidOCR: Page %d stages (rot=%d, tall=%.3f, render=%.3fs, det=%.3fs, cls=%.3fs, rec=%.3fs, post=%.3fs, total=%.3fs, boxes=%d, lines=%d)",
            page_num,
            active_rot,
            tall_share,
            t_render,
            t_det,
            t_cls,
            t_rec,
            t_post,
            t_total,
            box_count,
            len(lines),
        )
        return lines, box_count
    except Exception as exc:
        logger.warning("RapidOCR failed on page %d (rot=%d): %s", page_num, rot_angle, exc)
        return None
    finally:
        if rapid_res is not None and hasattr(rapid_res, "img"):
            rapid_res.img = None
        rapid_res = None
        cls_img_list = None
        cropped_img_list = None
        pre_img = None
        ori_img = None
        img_arr = None
