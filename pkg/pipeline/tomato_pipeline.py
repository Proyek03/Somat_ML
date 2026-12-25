
import io
import json
import hashlib
import time
from pathlib import Path
from collections import Counter

import cv2
import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms

from ultralytics import YOLO
from sklearn.neighbors import NearestNeighbors


# ================================================================
# RESNET9
# ================================================================

def conv_block(in_channels, out_channels, pool=False):

    layers = [
        nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            padding=1,
            bias=True
        ),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True)
    ]

    if pool:
        layers.append(
            nn.MaxPool2d(4)
        )

    return nn.Sequential(*layers)


class ResNet9(nn.Module):

    def __init__(self, in_channels=3, num_classes=5):

        super().__init__()

        self.conv1 = conv_block(
            in_channels, 64
        )

        self.conv2 = conv_block(
            64, 128, pool=True
        )

        self.res1 = nn.Sequential(
            conv_block(128, 128),
            conv_block(128, 128)
        )

        self.conv3 = conv_block(
            128, 256, pool=True
        )

        self.conv4 = conv_block(
            256, 512, pool=True
        )

        self.res2 = nn.Sequential(
            conv_block(512, 512),
            conv_block(512, 512)
        )

        self.classifier = nn.Sequential(
            nn.MaxPool2d(4),
            nn.Flatten(),
            nn.Linear(
                512,
                num_classes
            )
        )


    def forward_features(self, x):

        out = self.conv1(x)
        out = self.conv2(out)

        out = self.res1(out) + out

        out = self.conv3(out)
        out = self.conv4(out)

        out = self.res2(out) + out

        out = self.classifier[0](out)
        out = self.classifier[1](out)

        return out


    def forward(self, x):

        return self.classifier[-1](
            self.forward_features(x)
        )


# ================================================================
# HELPERS
# ================================================================

def load_json(path):

    with open(
        path,
        "r",
        encoding="utf-8"
    ) as f:

        return json.load(f)


def sha256_file(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        while True:

            chunk = f.read(
                1024 * 1024
            )

            if not chunk:
                break

            h.update(chunk)

    return h.hexdigest()


def load_state_dict(path):

    try:

        checkpoint = torch.load(
            path,
            map_location="cpu",
            weights_only=True
        )

    except TypeError:

        checkpoint = torch.load(
            path,
            map_location="cpu"
        )


    if not isinstance(
        checkpoint,
        dict
    ):

        raise RuntimeError(
            f"Unsupported checkpoint: {path}"
        )


    for key in [
        "state_dict",
        "model_state_dict"
    ]:

        if (
            key in checkpoint
            and
            isinstance(
                checkpoint[key],
                dict
            )
        ):

            checkpoint = checkpoint[key]
            break


    cleaned = {}

    for key, value in checkpoint.items():

        if key.startswith("module."):
            key = key[7:]

        cleaned[key] = value

    return cleaned


# ================================================================
# PIPELINE
# ================================================================

class TomatoDiseasePipeline:

    def __init__(
        self,
        package_dir,
        device="auto",
        verify_assets=True
    ):

        self.package_dir = Path(
            package_dir
        )

        self.asset_dir = (
            self.package_dir
            /
            "assets"
        )

        if not self.asset_dir.is_dir():

            raise FileNotFoundError(
                f"Assets not found: {self.asset_dir}"
            )


        # --------------------------------------------------------
        # Device
        # --------------------------------------------------------

        if device == "auto":

            self.device = torch.device(
                "cuda"
                if torch.cuda.is_available()
                else
                "cpu"
            )

        else:

            self.device = torch.device(
                device
            )


        self.manifest = load_json(
            self.package_dir
            /
            "runtime_manifest.json"
        )


        if verify_assets:
            self.verify_assets()


        self.config = load_json(
            self.asset_dir
            /
            "final_pipeline_config.json"
        )


        self.load_parameters()
        self.load_classes()
        self.load_models()
        self.load_knn()
        self.build_transform()


    # ============================================================
    # ASSET VERIFICATION
    # ============================================================

    def verify_assets(self):

        for filename, info in (
            self.manifest[
                "assets"
            ].items()
        ):

            path = (
                self.asset_dir
                /
                filename
            )

            if not path.is_file():

                raise FileNotFoundError(
                    f"Missing asset: {filename}"
                )

            actual = sha256_file(path)

            if actual != info["sha256"]:

                raise RuntimeError(
                    f"SHA256 mismatch: {filename}"
                )


    # ============================================================
    # PARAMETERS
    # ============================================================

    def load_parameters(self):

        cfg = self.config


        self.yolo_conf = float(
            cfg["yolo"][
                "confidence_threshold"
            ]
        )

        self.yolo_iou = float(
            cfg["yolo"]["nms_iou"]
        )

        self.yolo_imgsz = int(
            cfg["yolo"]["image_size"]
        )


        self.region_k = int(
            cfg["region_reliability"]["k"]
        )

        self.region_threshold = float(
            cfg[
                "region_reliability"
            ][
                "threshold"
            ]
        )


        self.whole_k = int(
            cfg["whole_image"]["k"]
        )

        self.whole_threshold = float(
            cfg["whole_image"][
                "threshold"
            ]
        )


        # IACE
        self.iace_clip = float(
            cfg["iace"][
                "clahe_clip_limit"
            ]
        )

        self.iace_grid = tuple(
            cfg["iace"][
                "clahe_tile_grid"
            ]
        )

        self.iace_target = float(
            cfg["iace"][
                "adaptive_gamma_target_brightness"
            ]
        )

        self.gamma_min = float(
            cfg["iace"]["gamma_min"]
        )

        self.gamma_max = float(
            cfg["iace"]["gamma_max"]
        )


        # Context crop
        context = cfg[
            "region_crop"
        ][
            "context_scale"
        ]

        self.scale_small = float(
            context[
                "bbox_area_lt_0.01"
            ]
        )

        self.scale_medium = float(
            context[
                "bbox_area_lt_0.03"
            ]
        )

        self.scale_default = float(
            context["otherwise"]
        )

        self.min_context_fraction = float(
            cfg["region_crop"][
                "minimum_context_side_fraction"
            ]
        )


        # Quality
        quality = cfg[
            "quality_gate"
        ]

        self.pass_side = int(
            quality["PASS"]["min_side"]
        )

        self.pass_sharp = float(
            quality["PASS"][
                "min_laplacian_variance"
            ]
        )

        self.pass_contrast = float(
            quality["PASS"][
                "min_contrast_std"
            ]
        )

        self.review_side = int(
            quality["REVIEW"]["min_side"]
        )

        self.review_sharp = float(
            quality["REVIEW"][
                "min_laplacian_variance"
            ]
        )

        self.review_contrast = float(
            quality["REVIEW"][
                "min_contrast_std"
            ]
        )


    # ============================================================
    # CLASSES
    # ============================================================

    def load_classes(self):

        region_cfg = load_json(
            self.asset_dir
            /
            "region_resnet9_config.json"
        )

        self.region_classes = {
            int(k): v
            for k, v
            in region_cfg["classes"].items()
        }


        raw = load_json(
            self.asset_dir
            /
            "whole_class_names.json"
        )

        if isinstance(raw, list):

            self.whole_classes = {
                i: value
                for i, value
                in enumerate(raw)
            }

        else:

            self.whole_classes = {
                int(k): value
                for k, value
                in raw.items()
            }


        self.region_display = {
            0: "Bacterial Spot",
            1: "Early Blight",
            2: "Late Blight",
            3: "Leaf Mold"
        }

        self.whole_display = {
            0: "Bacterial Spot",
            1: "Early Blight",
            2: "Late Blight",
            3: "Leaf Mold",
            4: "Healthy"
        }


    # ============================================================
    # MODELS
    # ============================================================

    def load_models(self):

        self.yolo = YOLO(
            str(
                self.asset_dir
                /
                "yolo_best.pt"
            )
        )


        self.region_model = ResNet9(
            3,
            4
        )

        self.region_model.load_state_dict(
            load_state_dict(
                self.asset_dir
                /
                "region_resnet9.pth"
            ),
            strict=True
        )


        self.whole_model = ResNet9(
            3,
            5
        )

        self.whole_model.load_state_dict(
            load_state_dict(
                self.asset_dir
                /
                "whole_resnet9.pth"
            ),
            strict=True
        )


        region_params = sum(
            p.numel()
            for p in
            self.region_model.parameters()
        )

        whole_params = sum(
            p.numel()
            for p in
            self.whole_model.parameters()
        )


        assert region_params == 6_572_292
        assert whole_params == 6_572_805


        self.region_model.to(
            self.device
        ).eval()

        self.whole_model.to(
            self.device
        ).eval()


    # ============================================================
    # KNN
    # ============================================================

    def load_knn(self):

        self.region_reference = np.load(
            self.asset_dir
            /
            "region_reference_features.npy"
        ).astype(np.float32)


        self.whole_reference = np.load(
            self.asset_dir
            /
            "whole_reference_features.npy"
        ).astype(np.float32)


        assert self.region_reference.shape == (
            2894,
            512
        )

        assert self.whole_reference.shape == (
            6448,
            512
        )


        self.region_knn = NearestNeighbors(
            n_neighbors=self.region_k,
            metric="euclidean",
            n_jobs=-1
        )

        self.region_knn.fit(
            self.region_reference
        )


        self.whole_knn = NearestNeighbors(
            n_neighbors=self.whole_k,
            metric="euclidean",
            n_jobs=-1
        )

        self.whole_knn.fit(
            self.whole_reference
        )


    # ============================================================
    # TRANSFORM
    # ============================================================

    def build_transform(self):

        self.transform = transforms.Compose([
            transforms.Resize(
                (256, 256)
            ),
            transforms.ToTensor()
        ])


    # ============================================================
    # INPUT
    # ============================================================

    def load_image(self, image_input):

        if isinstance(
            image_input,
            Image.Image
        ):

            return image_input.convert(
                "RGB"
            )


        if isinstance(
            image_input,
            bytes
        ):

            return Image.open(
                io.BytesIO(image_input)
            ).convert("RGB")


        if isinstance(
            image_input,
            (str, Path)
        ):

            return Image.open(
                image_input
            ).convert("RGB")


        if hasattr(
            image_input,
            "read"
        ):

            return Image.open(
                image_input
            ).convert("RGB")


        raise TypeError(
            "Unsupported image input."
        )


    # ============================================================
    # IACE
    # ============================================================

    def apply_iace(self, image):

        rgb = np.array(
            image.convert("RGB"),
            dtype=np.uint8
        )


        lab = cv2.cvtColor(
            rgb,
            cv2.COLOR_RGB2LAB
        )

        L, A, B = cv2.split(lab)


        clahe = cv2.createCLAHE(
            clipLimit=self.iace_clip,
            tileGridSize=self.iace_grid
        )

        L = clahe.apply(L)


        enhanced = cv2.cvtColor(
            cv2.merge([L, A, B]),
            cv2.COLOR_LAB2RGB
        )


        gray = cv2.cvtColor(
            enhanced,
            cv2.COLOR_RGB2GRAY
        )


        brightness = float(
            gray.mean() / 255.0
        )


        safe = np.clip(
            brightness,
            1e-6,
            1 - 1e-6
        )


        gamma = (
            np.log(self.iace_target)
            /
            np.log(safe)
        )


        gamma = float(
            np.clip(
                gamma,
                self.gamma_min,
                self.gamma_max
            )
        )


        lut = (
            (
                np.arange(
                    256,
                    dtype=np.float32
                )
                /
                255.0
            )
            ** gamma
            *
            255.0
        )

        lut = np.clip(
            lut,
            0,
            255
        ).astype(np.uint8)


        corrected = cv2.LUT(
            enhanced,
            lut
        )


        output = Image.fromarray(
            corrected
        )


        diagnostics = {

            "input_mean_brightness":
                float(
                    np.array(
                        image.convert("L")
                    ).mean() / 255.0
                ),

            "clahe_mean_brightness":
                brightness,

            "gamma":
                gamma,

            "output_mean_brightness":
                float(
                    np.array(
                        output.convert("L")
                    ).mean() / 255.0
                )
        }


        return output, diagnostics


    # ============================================================
    # CONTEXT CROP
    # ============================================================

    def get_context_scale(
        self,
        relative_area
    ):

        if relative_area < 0.01:
            return self.scale_small

        if relative_area < 0.03:
            return self.scale_medium

        return self.scale_default


    def crop_region(
        self,
        image,
        bbox
    ):

        W, H = image.size

        x1, y1, x2, y2 = map(
            float,
            bbox
        )


        box_area = max(
            0.0,
            (x2 - x1)
            *
            (y2 - y1)
        )

        relative_area = (
            box_area
            /
            max(
                float(W * H),
                1.0
            )
        )


        box_w = x2 - x1
        box_h = y2 - y1

        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2


        side = (
            max(box_w, box_h)
            *
            self.get_context_scale(
                relative_area
            )
        )


        side = max(
            side,
            min(W, H)
            *
            self.min_context_fraction
        )

        side = min(
            side,
            W,
            H
        )


        cx1 = cx - side / 2
        cy1 = cy - side / 2
        cx2 = cx + side / 2
        cy2 = cy + side / 2


        if cx1 < 0:
            cx2 -= cx1
            cx1 = 0

        if cy1 < 0:
            cy2 -= cy1
            cy1 = 0

        if cx2 > W:
            shift = cx2 - W
            cx1 -= shift
            cx2 = W

        if cy2 > H:
            shift = cy2 - H
            cy1 -= shift
            cy2 = H


        ix1 = max(
            0,
            int(np.floor(cx1))
        )

        iy1 = max(
            0,
            int(np.floor(cy1))
        )

        ix2 = min(
            W,
            int(np.ceil(cx2))
        )

        iy2 = min(
            H,
            int(np.ceil(cy2))
        )


        return {

            "crop":
                image.crop(
                    (ix1, iy1, ix2, iy2)
                ),

            "classification_crop_bbox":
                [ix1, iy1, ix2, iy2],

            "relative_area":
                float(relative_area),

            "context_scale":
                float(
                    self.get_context_scale(
                        relative_area
                    )
                )
        }


    # ============================================================
    # QUALITY
    # ============================================================

    def quality_gate(self, crop):

        rgb = np.array(
            crop.convert("RGB"),
            dtype=np.uint8
        )

        gray = cv2.cvtColor(
            rgb,
            cv2.COLOR_RGB2GRAY
        )

        h, w = gray.shape

        min_side = min(w, h)

        sharpness = float(
            cv2.Laplacian(
                gray,
                cv2.CV_64F
            ).var()
        )

        contrast = float(
            gray.std()
        )


        if (
            min_side >= self.pass_side
            and
            sharpness >= self.pass_sharp
            and
            contrast >= self.pass_contrast
        ):

            status = "PASS"


        elif (
            min_side >= self.review_side
            and
            sharpness >= self.review_sharp
            and
            contrast >= self.review_contrast
        ):

            status = "REVIEW"


        else:

            status = "LOW_QUALITY"


        return {

            "status":
                status,

            "eligible_for_resnet":
                status in {
                    "PASS",
                    "REVIEW"
                },

            "min_side":
                min_side,

            "laplacian_variance":
                sharpness,

            "contrast_std":
                contrast
        }


    # ============================================================
    # PREPROCESS
    # ============================================================

    def preprocess_region(
        self,
        image,
        bbox
    ):

        crop_info = self.crop_region(
            image,
            bbox
        )

        crop = crop_info["crop"]

        quality = self.quality_gate(
            crop
        )


        if not quality[
            "eligible_for_resnet"
        ]:

            return {
                "eligible": False,
                "crop_info": crop_info,
                "crop": crop,
                "quality": quality,
                "tensor": None,
                "iace_image": None,
                "iace_diagnostics": None
            }


        iace_image, diag = (
            self.apply_iace(
                crop
            )
        )


        return {

            "eligible":
                True,

            "crop_info":
                crop_info,

            "crop":
                crop,

            "quality":
                quality,

            "iace_image":
                iace_image,

            "iace_diagnostics":
                diag,

            "tensor":
                self.transform(
                    iace_image
                )
        }


    def preprocess_whole(
        self,
        image
    ):

        iace_image, diag = (
            self.apply_iace(
                image
            )
        )


        return {

            "iace_image":
                iace_image,

            "iace_diagnostics":
                diag,

            "tensor":
                self.transform(
                    iace_image
                )
        }


    # ============================================================
    # DEEPKNN
    # ============================================================

    @staticmethod
    def normalize_features(x):

        x = np.asarray(
            x,
            dtype=np.float32
        )

        if x.ndim == 1:
            x = x[None, :]

        norm = np.linalg.norm(
            x,
            axis=1,
            keepdims=True
        )

        return (
            x
            /
            np.maximum(
                norm,
                1e-12
            )
        ).astype(np.float32)


    def region_score(self, features):

        x = self.normalize_features(
            features
        )

        distances, _ = (
            self.region_knn.kneighbors(
                x,
                n_neighbors=self.region_k
            )
        )

        return -distances.mean(
            axis=1
        )


    def whole_score(self, features):

        x = self.normalize_features(
            features
        )

        distances, _ = (
            self.whole_knn.kneighbors(
                x,
                n_neighbors=self.whole_k
            )
        )

        return -distances.mean(
            axis=1
        )


    # ============================================================
    # YOLO
    # ============================================================

    def detect_regions(self, image):

        device_arg = (
            0
            if self.device.type == "cuda"
            else "cpu"
        )


        output = self.yolo.predict(

            source=image,

            conf=self.yolo_conf,

            iou=self.yolo_iou,

            imgsz=self.yolo_imgsz,

            device=device_arg,

            verbose=False
        )[0]


        if (
            output.boxes is None
            or
            len(output.boxes) == 0
        ):

            return []


        xyxy = (
            output.boxes.xyxy
            .detach()
            .cpu()
            .numpy()
        )

        conf = (
            output.boxes.conf
            .detach()
            .cpu()
            .numpy()
        )

        cls = (
            output.boxes.cls
            .detach()
            .cpu()
            .numpy()
            .astype(int)
        )


        return [

            {
                "bbox_xyxy":
                    [float(v) for v in bbox],

                "yolo_class_id":
                    int(class_id),

                "yolo_class":
                    self.region_display[
                        int(class_id)
                    ],

                "yolo_confidence":
                    float(score)
            }

            for bbox, score, class_id
            in zip(xyxy, conf, cls)
        ]


    # ============================================================
    # REGION DECISION
    # ============================================================

    @staticmethod
    def region_decision(
        quality,
        supported,
        agreement
    ):

        if quality == "LOW_QUALITY":

            return (
                "LOW_QUALITY",
                "UNCERTAIN_REVIEW",
                False
            )

        if not supported:

            return (
                "LOW_REGION_SUPPORT_UNCERTAIN",
                "UNCERTAIN_REVIEW",
                False
            )

        if agreement:

            return (
                "SUPPORTED_AGREEMENT",
                "SUPPORTED_DIAGNOSIS",
                True
            )

        return (
            "SUPPORTED_DISAGREEMENT",
            "MODEL_DISAGREEMENT_REVIEW",
            False
        )


    # ============================================================
    # WHOLE BRANCH
    # ============================================================

    def infer_whole(self, image):

        pre = self.preprocess_whole(
            image
        )

        tensor = (
            pre["tensor"]
            .unsqueeze(0)
            .to(self.device)
        )


        with torch.no_grad():

            features = (
                self.whole_model
                .forward_features(
                    tensor
                )
            )

            logits = (
                self.whole_model
                .classifier[-1](
                    features
                )
            )

            probs = torch.softmax(
                logits,
                dim=1
            )


        pred_id = int(
            probs.argmax(
                dim=1
            ).item()
        )

        confidence = float(
            probs[0, pred_id].item()
        )


        score = float(
            self.whole_score(
                features.detach()
                .cpu()
                .numpy()
            )[0]
        )


        known = (
            score
            >=
            self.whole_threshold
        )


        candidate = (
            self.whole_display[
                pred_id
            ]
        )


        return {

            "status":
                "KNOWN"
                if known
                else "UNKNOWN",

            "decision":
                (
                    "WHOLE_IMAGE_DIAGNOSIS_ACCEPTED"
                    if known
                    else
                    "UNKNOWN_REJECTED"
                ),

            "known":
                bool(known),

            "predicted_class_id":
                pred_id,

            "predicted_class_raw":
                self.whole_classes[
                    pred_id
                ],

            "candidate_diagnosis":
                candidate,

            "final_diagnosis":
                candidate
                if known
                else None,

            "resnet_confidence":
                confidence,

            "deepknn_score":
                score,

            "deepknn_threshold":
                self.whole_threshold,

            "iace_diagnostics":
                pre[
                    "iace_diagnostics"
                ]
        }


    # ============================================================
    # REGION BRANCH
    # ============================================================

    def infer_regions(
        self,
        image,
        detections
    ):

        outputs = []
        eligible_ids = []
        tensors = []


        for region_id, detection in enumerate(
            detections
        ):

            pre = self.preprocess_region(
                image,
                detection["bbox_xyxy"]
            )


            item = {

                "region_id":
                    region_id,

                **detection,

                "relative_area":
                    pre["crop_info"][
                        "relative_area"
                    ],

                "context_scale":
                    pre["crop_info"][
                        "context_scale"
                    ],

                "classification_crop_bbox":
                    pre["crop_info"][
                        "classification_crop_bbox"
                    ],

                "quality":
                    pre["quality"],

                "eligible":
                    pre["eligible"],

                "resnet_class_id":
                    None,

                "resnet_class":
                    None,

                "resnet_confidence":
                    None,

                "deepknn_score":
                    None,

                "deepknn_threshold":
                    self.region_threshold,

                "sufficient_region_support":
                    False,

                "agreement":
                    None,

                "status":
                    None,

                "decision":
                    None,

                "candidate_diagnosis":
                    None,

                "final_diagnosis":
                    None,

                "iace_diagnostics":
                    pre[
                        "iace_diagnostics"
                    ]
            }


            outputs.append(item)


            if pre["eligible"]:

                eligible_ids.append(
                    region_id
                )

                tensors.append(
                    pre["tensor"]
                )

            else:

                item["status"] = (
                    "LOW_QUALITY"
                )

                item["decision"] = (
                    "UNCERTAIN_REVIEW"
                )


        if not tensors:
            return outputs


        batch = torch.stack(
            tensors
        ).to(self.device)


        with torch.no_grad():

            features = (
                self.region_model
                .forward_features(
                    batch
                )
            )

            logits = (
                self.region_model
                .classifier[-1](
                    features
                )
            )

            probs = torch.softmax(
                logits,
                dim=1
            )


        pred_ids = (
            probs.argmax(dim=1)
            .detach()
            .cpu()
            .numpy()
        )

        confidences = (
            probs.max(dim=1)
            .values
            .detach()
            .cpu()
            .numpy()
        )

        scores = self.region_score(
            features.detach()
            .cpu()
            .numpy()
        )


        for batch_idx, region_id in enumerate(
            eligible_ids
        ):

            item = outputs[
                region_id
            ]

            pred_id = int(
                pred_ids[
                    batch_idx
                ]
            )

            confidence = float(
                confidences[
                    batch_idx
                ]
            )

            score = float(
                scores[
                    batch_idx
                ]
            )


            supported = (
                score
                >=
                self.region_threshold
            )

            agreement = (
                pred_id
                ==
                item[
                    "yolo_class_id"
                ]
            )


            (
                status,
                decision,
                accepted
            ) = self.region_decision(

                item["quality"][
                    "status"
                ],

                supported,

                agreement
            )


            candidate = (
                self.region_display[
                    pred_id
                ]
            )


            item.update({

                "resnet_class_id":
                    pred_id,

                "resnet_class":
                    candidate,

                "resnet_confidence":
                    confidence,

                "deepknn_score":
                    score,

                "sufficient_region_support":
                    bool(supported),

                "agreement":
                    bool(agreement),

                "status":
                    status,

                "decision":
                    decision,

                "candidate_diagnosis":
                    candidate,

                "final_diagnosis":
                    candidate
                    if accepted
                    else None
            })


        return outputs


    # ============================================================
    # FINAL PREDICT
    # ============================================================

    def predict(self, image_input):

        start = time.perf_counter()

        image = self.load_image(
            image_input
        )

        width, height = image.size


        detections = self.detect_regions(
            image
        )


        if len(detections) == 0:

            whole = self.infer_whole(
                image
            )

            return {

                "branch":
                    "NO_BOX",

                "device":
                    str(self.device),

                "image_size": {
                    "width": width,
                    "height": height
                },

                "num_yolo_regions":
                    0,

                "regions":
                    [],

                "whole_image":
                    whole,

                "inference_seconds":
                    float(
                        time.perf_counter()
                        -
                        start
                    )
            }


        regions = self.infer_regions(
            image,
            detections
        )


        statuses = Counter(
            r["status"]
            for r in regions
        )


        return {

            "branch":
                "BOX",

            "device":
                str(self.device),

            "image_size": {
                "width": width,
                "height": height
            },

            "num_yolo_regions":
                len(regions),

            "num_eligible_regions":
                sum(
                    int(r["eligible"])
                    for r in regions
                ),

            "num_sufficient_support":
                sum(
                    int(
                        r[
                            "sufficient_region_support"
                        ]
                    )
                    for r in regions
                ),

            "status_counts":
                dict(statuses),

            "supported_diagnoses":
                [
                    r["final_diagnosis"]
                    for r in regions
                    if r[
                        "final_diagnosis"
                    ] is not None
                ],

            "regions":
                regions,

            "whole_image":
                None,

            "inference_seconds":
                float(
                    time.perf_counter()
                    -
                    start
                )
        }


    # ============================================================
    # GRAD-CAM
    # ============================================================

    def _gradcam(
        self,
        model,
        input_tensor,
        target_id
    ):

        holder = {}


        def hook(
            module,
            inputs,
            output
        ):

            holder[
                "activation"
            ] = output

            output.retain_grad()


        handle = (
            model.res2
            .register_forward_hook(
                hook
            )
        )


        try:

            with torch.enable_grad():

                model.zero_grad(
                    set_to_none=True
                )

                logits = model(
                    input_tensor
                )

                logits[
                    0,
                    target_id
                ].backward()


            activation = holder[
                "activation"
            ]

            gradients = (
                activation.grad
            )


            weights = gradients.mean(
                dim=(2, 3),
                keepdim=True
            )


            cam = (
                weights
                *
                activation
            ).sum(
                dim=1,
                keepdim=True
            )


            cam = F.relu(cam)


            cam = F.interpolate(
                cam,
                size=input_tensor.shape[-2:],
                mode="bilinear",
                align_corners=False
            )[0, 0]


            cam = (
                cam - cam.min()
            ) / (
                cam.max()
                -
                cam.min()
                +
                1e-8
            )


            return (
                cam.detach()
                .cpu()
                .numpy()
                .astype(np.float32)
            )


        finally:

            handle.remove()


    @staticmethod
    def gradcam_overlay(
        image,
        cam,
        alpha=0.45
    ):

        rgb = np.array(
            image.convert("RGB"),
            dtype=np.uint8
        )

        h, w = rgb.shape[:2]

        resized = cv2.resize(
            cam,
            (w, h)
        )

        heat = np.uint8(
            np.clip(
                resized,
                0,
                1
            ) * 255
        )

        heat = cv2.applyColorMap(
            heat,
            cv2.COLORMAP_JET
        )

        heat = cv2.cvtColor(
            heat,
            cv2.COLOR_BGR2RGB
        )


        overlay = (
            (1 - alpha)
            *
            rgb.astype(np.float32)
            +
            alpha
            *
            heat.astype(np.float32)
        )


        return Image.fromarray(
            np.clip(
                overlay,
                0,
                255
            ).astype(np.uint8)
        )


    def explain_region(
        self,
        image_input,
        pipeline_result,
        region_number,
        alpha=0.45
    ):

        if pipeline_result[
            "branch"
        ] != "BOX":

            raise ValueError(
                "Not a BOX result."
            )


        idx = (
            int(region_number)
            -
            1
        )


        region = pipeline_result[
            "regions"
        ][idx]


        if region[
            "resnet_class_id"
        ] is None:

            raise ValueError(
                "Region has no ResNet prediction."
            )


        image = self.load_image(
            image_input
        )


        pre = self.preprocess_region(
            image,
            region["bbox_xyxy"]
        )


        tensor = (
            pre["tensor"]
            .unsqueeze(0)
            .to(self.device)
        )


        target_id = int(
            region[
                "resnet_class_id"
            ]
        )


        cam = self._gradcam(
            self.region_model,
            tensor,
            target_id
        )


        return {

            "region_number":
                int(region_number),

            "target_class":
                self.region_display[
                    target_id
                ],

            "pipeline_status":
                region["status"],

            "final_diagnosis":
                region[
                    "final_diagnosis"
                ],

            "crop":
                pre["crop"],

            "iace_image":
                pre[
                    "iace_image"
                ],

            "cam":
                cam,

            "overlay":
                self.gradcam_overlay(
                    pre[
                        "iace_image"
                    ],
                    cam,
                    alpha
                )
        }


    def explain_whole(
        self,
        image_input,
        pipeline_result,
        alpha=0.45
    ):

        if pipeline_result[
            "branch"
        ] != "NO_BOX":

            raise ValueError(
                "Not a NO_BOX result."
            )


        image = self.load_image(
            image_input
        )

        whole = pipeline_result[
            "whole_image"
        ]


        pre = self.preprocess_whole(
            image
        )


        tensor = (
            pre["tensor"]
            .unsqueeze(0)
            .to(self.device)
        )


        target_id = int(
            whole[
                "predicted_class_id"
            ]
        )


        cam = self._gradcam(
            self.whole_model,
            tensor,
            target_id
        )


        return {

            "target_class":
                self.whole_display[
                    target_id
                ],

            "ood_status":
                whole["status"],

            "final_diagnosis":
                whole[
                    "final_diagnosis"
                ],

            "iace_image":
                pre[
                    "iace_image"
                ],

            "cam":
                cam,

            "overlay":
                self.gradcam_overlay(
                    pre[
                        "iace_image"
                    ],
                    cam,
                    alpha
                )
        }


    # ============================================================
    # STATUS
    # ============================================================

    def status(self):

        return {

            "device":
                str(self.device),

            "yolo":
                True,

            "region_resnet9":
                True,

            "region_deepknn":
                True,

            "whole_resnet9":
                True,

            "whole_deepknn":
                True,

            "iace":
                True,

            "gradcam":
                True,

            "yolo_conf":
                self.yolo_conf,

            "region_threshold":
                self.region_threshold,

            "whole_threshold":
                self.whole_threshold
        }
