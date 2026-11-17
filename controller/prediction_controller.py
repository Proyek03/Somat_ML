import io
import time
import base64
from collections import Counter
import cv2
import numpy as np
from PIL import Image, ImageDraw
from fastapi import UploadFile, HTTPException

def is_likely_tomato_plant(image_pil: Image.Image) -> tuple:
    """
    Memeriksa proporsi jaringan daun tanaman tomat (hijau klorofil + cokelat nekrotik kering).
    Menolak seketika objek non-daun (Prabowo, kantor, perabot, logo) sebelum menyentuh model.
    """
    try:
        img_np = np.array(image_pil)
        if img_np.ndim != 3 or img_np.shape[2] < 3:
            return False, 0.0
        h, w = img_np.shape[:2]
        total_pixels = float(h * w)
        if total_pixels == 0:
            return False, 0.0

        hsv = cv2.cvtColor(img_np, cv2.COLOR_RGB2HSV)
        
        # 1. Mask Daun Hijau Segar
        mask_green = cv2.inRange(hsv, np.array([25, 25, 25]), np.array([85, 255, 255]))
        # 2. Mask Daun Kering / Nekrotik Cokelat
        mask_brown = cv2.inRange(hsv, np.array([12, 30, 25]), np.array([25, 255, 200]))
        
        r_green = float(np.count_nonzero(mask_green)) / total_pixels
        r_brown = float(np.count_nonzero(mask_brown)) / total_pixels
        combined_ratio = r_green + r_brown

        # Harus ada klorofil hijau minimal (> 2.0%)
        if r_green < 0.02:
            return False, combined_ratio

        # Kontur daun hijau terbesar harus minimal 1.0% luas citra
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask_green)
        max_green_blob = 0
        if num_labels > 1:
            max_green_blob = np.max(stats[1:, cv2.CC_STAT_AREA]) if len(stats) > 1 else 0
        max_green_ratio = float(max_green_blob) / total_pixels
        if max_green_ratio < 0.01:
            return False, combined_ratio

        # Ambang batas minimal total jaringan daun (5%)
        return (combined_ratio >= 0.05), combined_ratio
    except Exception as e:
        print(f"[WARN] is_likely_tomato_plant error: {e}")
        return True, 1.0

def pil_to_base64(img: Image.Image, format: str = "JPEG", quality: int = 85, max_dim: int = 0) -> str:
    """Konversi PIL Image ke base64 Data URL, opsional resize jika terlalu besar."""
    if img is None:
        return None
    image_to_save = img.copy()
    if max_dim > 0:
        w, h = image_to_save.size
        if max(w, h) > max_dim:
            ratio = max_dim / float(max(w, h))
            image_to_save = image_to_save.resize((int(w * ratio), int(h * ratio)), Image.Resampling.LANCZOS)
    if image_to_save.mode in ("RGBA", "P") and format.upper() == "JPEG":
        image_to_save = image_to_save.convert("RGB")
    buf = io.BytesIO()
    image_to_save.save(buf, format=format, quality=quality)
    b64_str = base64.b64encode(buf.getvalue()).decode("utf-8")
    return f"data:image/{format.lower()};base64,{b64_str}"

def status_color(status: str) -> str:
    mapping = {
        "SUPPORTED_AGREEMENT": "#00855d",        # Hijau terverifikasi
        "SUPPORTED_DISAGREEMENT": "#d97706",     # Amber / oranye perlu cek
        "LOW_REGION_SUPPORT_UNCERTAIN": "#d97706", # Amber / oranye perlu cek
        "LOW_QUALITY": "#73777f"                 # Abu-abu
    }
    return mapping.get(status, "#d97706")

def farmer_status_short(status: str) -> str:
    mapping = {
        "SUPPORTED_AGREEMENT": "Didukung",
        "SUPPORTED_DISAGREEMENT": "Perlu cek",
        "LOW_REGION_SUPPORT_UNCERTAIN": "Belum yakin",
        "LOW_QUALITY": "Foto kurang baik"
    }
    return mapping.get(status, "Perlu cek")

def create_region_overview(image: Image.Image, regions: list, show_labels: bool = True) -> Image.Image:
    """Menggambar bounding box dan nomor bagian daun seperti Streamlit reference."""
    overview = image.copy()
    draw = ImageDraw.Draw(overview)
    line_width = max(3, int(round(max(image.size) / 250)))

    for r in regions:
        bbox = r.get("bbox_xyxy", [])
        if len(bbox) < 4:
            continue
        x1, y1, x2, y2 = [int(round(v)) for v in bbox]
        color = status_color(r.get("status"))
        draw.rectangle([x1, y1, x2, y2], outline=color, width=line_width)

        if show_labels:
            reg_num = r.get("region_id", 0) + 1
            label = f"#{reg_num} {farmer_status_short(r.get('status'))}"
            text_y = max(0, y1 - 16)
            try:
                text_box = draw.textbbox((x1, text_y), label)
                draw.rectangle(text_box, fill="white")
            except Exception:
                pass
            draw.text((x1, text_y), label, fill=color)

    return overview

class PredictionController:
    def __init__(self, pipeline):
        self.pipeline = pipeline

    async def predict(self, file: UploadFile) -> dict:
        content_type = file.content_type or ""
        filename = (file.filename or "").lower()
        is_image = (
            content_type.startswith("image/") or 
            content_type in ["application/octet-stream", "binary/octet-stream"] or 
            any(filename.endswith(ext) for ext in [".jpg", ".jpeg", ".png", ".webp", ".bmp"])
        )
        if not is_image:
            raise HTTPException(status_code=400, detail="File must be an image (JPEG/PNG)")

        image_bytes = await file.read()
        if len(image_bytes) == 0:
            raise HTTPException(status_code=400, detail="Empty file uploaded")

        try:
            start_time = time.perf_counter()
            image_pil = Image.open(io.BytesIO(image_bytes)).convert("RGB")

            # Plant Tissue Gate: Tolak foto non-tanaman (Prabowo, kantor, logo, perabot)
            is_plant, plant_ratio = is_likely_tomato_plant(image_pil)
            if not is_plant:
                overview_b64 = pil_to_base64(image_pil, quality=85, max_dim=1200)
                return {
                    "branch": "NO_BOX",
                    "num_regions_found": 0,
                    "num_eligible_regions": 0,
                    "num_sufficient_support": 0,
                    "accepted_count": 0,
                    "review_count": 0,
                    "inference_seconds": round(time.perf_counter() - start_time, 3),
                    "overall_status": "REJECTED_NON_PLANT",
                    "final_diagnosis": None,
                    "overview_image": overview_b64,
                    "gradcam_overlay": None,
                    "regions": [],
                    "whole_image": {
                        "status": "REJECTED_NON_PLANT",
                        "decision": "NON_PLANT_REJECTED",
                        "candidate_diagnosis": None,
                        "plant_ratio": round(plant_ratio * 100, 2),
                        "message": "Foto tidak teridentifikasi sebagai daun tanaman tomat."
                    }
                }

            raw_result = self.pipeline.predict(image_bytes)

            branch = raw_result.get("branch", "NO_BOX")
            inference_seconds = float(raw_result.get("inference_seconds", 0.0))

            if branch == "BOX":
                regions_raw = raw_result.get("regions", [])
                regions_formatted = []
                accepted_count = 0
                review_count = 0

                # Precompute Grad-CAM langsung untuk region pertama (index 0) agar langsung tampil di UI
                target_gradcam_idx = 0

                precomputed_gradcam = None
                if len(regions_raw) > 0 and regions_raw[target_gradcam_idx].get("resnet_class_id") is not None:
                    try:
                        exp = self.pipeline.explain_region(
                            image_bytes,
                            raw_result,
                            regions_raw[target_gradcam_idx]["region_id"] + 1
                        )
                        if exp.get("overlay"):
                            precomputed_gradcam = pil_to_base64(exp["overlay"], quality=85)
                    except Exception as eg:
                        print(f"[WARN] Failed to precompute Grad-CAM for region #{target_gradcam_idx+1}: {eg}")

                for idx, r in enumerate(regions_raw):
                    is_accepted = r.get("status") == "SUPPORTED_AGREEMENT"
                    if is_accepted:
                        accepted_count += 1
                    else:
                        review_count += 1

                    # Preprocess region untuk crop & IACE
                    crop_b64 = None
                    iace_b64 = None
                    try:
                        pre = self.pipeline.preprocess_region(image_pil, r.get("bbox_xyxy", []))
                        if pre.get("crop"):
                            crop_b64 = pil_to_base64(pre["crop"], quality=85)
                        if pre.get("iace_image"):
                            iace_b64 = pil_to_base64(pre["iace_image"], quality=85)
                    except Exception as ep:
                        print(f"[WARN] Preprocess crop failed for region {r.get('region_id')}: {ep}")

                    # Attach gradcam jika ini target index
                    grad_b64 = precomputed_gradcam if idx == target_gradcam_idx else None

                    regions_formatted.append({
                        "region_id": r.get("region_id", 0),
                        "bbox_xyxy": r.get("bbox_xyxy", []),
                        "eligible": r.get("eligible", True),
                        "status": r.get("status", "UNCERTAIN_REVIEW"),
                        "decision": r.get("decision"),
                        "yolo_label": r.get("yolo_class"),
                        "yolo_confidence": r.get("yolo_confidence"),
                        "resnet_label": r.get("resnet_class"),
                        "resnet_confidence": r.get("resnet_confidence"),
                        "resnet_conf": r.get("resnet_confidence"),
                        "yolo_conf": r.get("yolo_confidence"),
                        "gamma": pre.get("iace_diagnostics", {}).get("gamma") if (pre and isinstance(pre.get("iace_diagnostics"), dict)) else None,
                        "deepknn_score": r.get("deepknn_score"),
                        "deepknn_threshold": r.get("deepknn_threshold"),
                        "agreement": r.get("agreement"),
                        "sufficient_support": r.get("sufficient_region_support"),
                        "final_diagnosis": r.get("final_diagnosis"),
                        "quality_status": r.get("quality", {}).get("status") if isinstance(r.get("quality"), dict) else None,
                        "quality_metrics": r.get("quality"),
                        "crop_image": crop_b64,
                        "iace_image": iace_b64,
                        "gradcam_overlay": grad_b64
                    })

                # Overview image dengan bounding box
                overview_img = create_region_overview(image_pil, regions_raw, show_labels=True)
                overview_b64 = pil_to_base64(overview_img, quality=85, max_dim=1200)

                # Tentukan overall status & diagnosis
                accepted_diagnoses = [
                    r["final_diagnosis"] for r in regions_formatted if r["final_diagnosis"] is not None
                ]

                if len(accepted_diagnoses) > 0:
                    dominant_diag, _ = Counter(accepted_diagnoses).most_common(1)[0]
                    overall_status = "SUPPORTED_AGREEMENT"
                    final_diagnosis = dominant_diag
                else:
                    overall_status = "SUPPORTED_DISAGREEMENT" if any(r.get("status") == "SUPPORTED_DISAGREEMENT" for r in regions_raw) else "LOW_REGION_SUPPORT_UNCERTAIN"
                    final_diagnosis = None

                return {
                    "branch": "BOX",
                    "num_regions_found": raw_result.get("num_yolo_regions", len(regions_formatted)),
                    "num_eligible_regions": raw_result.get("num_eligible_regions", 0),
                    "num_sufficient_support": raw_result.get("num_sufficient_support", 0),
                    "accepted_count": accepted_count,
                    "review_count": review_count,
                    "inference_seconds": round(inference_seconds, 3),
                    "overall_status": overall_status,
                    "final_diagnosis": final_diagnosis,
                    "overview_image": overview_b64,
                    "initial_selected_idx": target_gradcam_idx,
                    "regions": regions_formatted,
                    "status_counts": raw_result.get("status_counts", {})
                }

            else:
                # Branch NO_BOX
                whole = raw_result.get("whole_image", {})
                status = whole.get("status", "UNKNOWN")
                final_diagnosis = whole.get("final_diagnosis") if status == "KNOWN" else None

                gradcam_overlay = None
                if status == "KNOWN":
                    try:
                        exp_w = self.pipeline.explain_whole(image_bytes, raw_result)
                        if exp_w.get("overlay"):
                            gradcam_overlay = pil_to_base64(exp_w["overlay"], quality=85)
                    except Exception as ew:
                        print(f"[WARN] Explain whole image failed: {ew}")

                overview_b64 = pil_to_base64(image_pil, quality=85, max_dim=1200)

                return {
                    "branch": "NO_BOX",
                    "num_regions_found": 0,
                    "num_eligible_regions": 0,
                    "num_sufficient_support": 0,
                    "accepted_count": 0,
                    "review_count": 0,
                    "inference_seconds": round(inference_seconds, 3),
                    "overall_status": status,
                    "final_diagnosis": final_diagnosis,
                    "overview_image": overview_b64,
                    "gradcam_overlay": gradcam_overlay,
                    "regions": [],
                    "whole_image": whole
                }

        except HTTPException:
            raise
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Inference error: {str(e)}")

    async def explain_region(self, file: UploadFile, region_number: int) -> dict:
        image_bytes = await file.read()
        if len(image_bytes) == 0:
            raise HTTPException(status_code=400, detail="Empty file uploaded")

        try:
            raw_result = self.pipeline.predict(image_bytes)
            exp = self.pipeline.explain_region(image_bytes, raw_result, region_number)
            return {
                "region_number": region_number,
                "target_class": exp.get("target_class"),
                "pipeline_status": exp.get("pipeline_status"),
                "final_diagnosis": exp.get("final_diagnosis"),
                "crop_image": pil_to_base64(exp["crop"], quality=85) if exp.get("crop") else None,
                "iace_image": pil_to_base64(exp["iace_image"], quality=85) if exp.get("iace_image") else None,
                "gradcam_overlay": pil_to_base64(exp["overlay"], quality=85) if exp.get("overlay") else None
            }
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Explain region error: {str(e)}")
