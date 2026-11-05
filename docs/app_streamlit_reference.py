
import io
import hashlib
from pathlib import Path
from collections import Counter

import pandas as pd
import streamlit as st

from PIL import (
    Image,
    ImageDraw
)

from tomato_pipeline import TomatoDiseasePipeline


# =================================================================
# PAGE CONFIG
# =================================================================

st.set_page_config(
    page_title="Pemeriksaan Penyakit Daun Tomat",
    page_icon="🍅",
    layout="wide",
    initial_sidebar_state="expanded"
)


PACKAGE_DIR = Path(__file__).resolve().parent


# =================================================================
# LOAD PIPELINE ONCE
# =================================================================

@st.cache_resource(
    show_spinner="Menyiapkan sistem pemeriksaan tanaman..."
)
def load_pipeline():

    return TomatoDiseasePipeline(
        package_dir=PACKAGE_DIR,
        device="auto",
        verify_assets=True
    )


pipeline = load_pipeline()


# =================================================================
# BASIC HELPERS
# =================================================================

def image_hash(image_bytes):

    return hashlib.sha256(
        image_bytes
    ).hexdigest()


def load_image_bytes(image_bytes):

    return Image.open(
        io.BytesIO(
            image_bytes
        )
    ).convert("RGB")


# =================================================================
# FRIENDLY DISEASE NAMES
# =================================================================

def friendly_disease_name(name):

    if name is None:
        return "Belum dapat disimpulkan"

    mapping = {

        "Bacterial Spot":
            "Bercak Bakteri (Bacterial Spot)",

        "Early Blight":
            "Hawar Awal (Early Blight)",

        "Late Blight":
            "Hawar Akhir (Late Blight)",

        "Leaf Mold":
            "Kapang Daun (Leaf Mold)",

        "Healthy":
            "Sehat"
    }

    return mapping.get(
        name,
        name
    )


# =================================================================
# FARMER-FRIENDLY STATUS
# =================================================================

def farmer_status_text(status):

    mapping = {

        "SUPPORTED_AGREEMENT":
            "Hasil cukup meyakinkan",

        "SUPPORTED_DISAGREEMENT":
            "Perlu diperiksa kembali",

        "LOW_REGION_SUPPORT_UNCERTAIN":
            "Belum cukup meyakinkan",

        "LOW_QUALITY":
            "Kualitas gambar kurang baik",

        "KNOWN":
            "Pola tanaman berhasil dikenali",

        "UNKNOWN":
            "Pola tanaman belum dikenali dengan baik"
    }

    return mapping.get(
        status,
        "Perlu diperiksa"
    )


def farmer_status_short(status):

    mapping = {

        "SUPPORTED_AGREEMENT":
            "Didukung",

        "SUPPORTED_DISAGREEMENT":
            "Perlu cek",

        "LOW_REGION_SUPPORT_UNCERTAIN":
            "Belum yakin",

        "LOW_QUALITY":
            "Foto kurang baik"
    }

    return mapping.get(
        status,
        "Perlu cek"
    )


def farmer_status_icon(status):

    mapping = {

        "SUPPORTED_AGREEMENT":
            "✅",

        "SUPPORTED_DISAGREEMENT":
            "⚠️",

        "LOW_REGION_SUPPORT_UNCERTAIN":
            "⚠️",

        "LOW_QUALITY":
            "📷",

        "KNOWN":
            "✅",

        "UNKNOWN":
            "⚠️"
    }

    return mapping.get(
        status,
        "ℹ️"
    )


# =================================================================
# TECHNICAL STATUS
# =================================================================

def technical_status_label(status):

    mapping = {

        "SUPPORTED_AGREEMENT":
            "Supported Agreement",

        "SUPPORTED_DISAGREEMENT":
            "Supported Disagreement",

        "LOW_REGION_SUPPORT_UNCERTAIN":
            "Low Region Support",

        "LOW_QUALITY":
            "Low Quality",

        "KNOWN":
            "Known",

        "UNKNOWN":
            "Unknown"
    }

    return mapping.get(
        status,
        status
    )


# =================================================================
# REGION COLOR
# =================================================================

def status_color(status):

    mapping = {

        "SUPPORTED_AGREEMENT":
            "#18a558",

        "SUPPORTED_DISAGREEMENT":
            "#f39c12",

        "LOW_REGION_SUPPORT_UNCERTAIN":
            "#e67e22",

        "LOW_QUALITY":
            "#c0392b"
    }

    return mapping.get(
        status,
        "#3498db"
    )


# =================================================================
# FARMER SUMMARY
# =================================================================

def build_farmer_summary(result):

    # -------------------------------------------------------------
    # NO BOX
    # -------------------------------------------------------------

    if result["branch"] == "NO_BOX":

        whole = result["whole_image"]


        if whole["status"] == "KNOWN":

            diagnosis = whole[
                "final_diagnosis"
            ]

            return {

                "level":
                    "success",

                "title":
                    "Kondisi tanaman berhasil dikenali",

                "diagnosis":
                    diagnosis,

                "message":
                    (
                        "Sistem berhasil mengenali pola "
                        "pada foto tanaman yang Anda unggah."
                    ),

                "accepted_count":
                    None,

                "review_count":
                    None
            }


        return {

            "level":
                "warning",

            "title":
                "Hasil belum cukup meyakinkan",

            "diagnosis":
                None,

            "message":
                (
                    "Sistem belum memiliki bukti yang cukup "
                    "untuk menyimpulkan kondisi tanaman dari "
                    "foto ini."
                ),

            "accepted_count":
                None,

            "review_count":
                None
        }


    # -------------------------------------------------------------
    # BOX
    # -------------------------------------------------------------

    accepted = [

        region["final_diagnosis"]

        for region in result["regions"]

        if region["final_diagnosis"]
        is not None
    ]


    review_count = sum(

        1

        for region in result["regions"]

        if region["status"]
        != "SUPPORTED_AGREEMENT"
    )


    if len(accepted) == 0:

        return {

            "level":
                "warning",

            "title":
                "Belum ada hasil yang cukup meyakinkan",

            "diagnosis":
                None,

            "message":
                (
                    "Sistem menemukan beberapa bagian daun "
                    "untuk diperiksa, tetapi belum ada hasil "
                    "yang memenuhi seluruh pemeriksaan sistem."
                ),

            "accepted_count":
                0,

            "review_count":
                review_count
        }


    counts = Counter(
        accepted
    )


    dominant_diagnosis, dominant_count = (
        counts.most_common(1)[0]
    )


    unique_diagnoses = list(
        counts.keys()
    )


    return {

        "level":
            "success",

        "title":
            "Indikasi penyakit ditemukan",

        "diagnosis":
            dominant_diagnosis,

        "support_count":
            dominant_count,

        "accepted_count":
            len(accepted),

        "review_count":
            review_count,

        "unique_diagnoses":
            unique_diagnoses,

        "message":
            (
                f"Sistem menemukan {dominant_count} bagian daun "
                f"yang mendukung indikasi "
                f"{friendly_disease_name(dominant_diagnosis)}."
            )
    }


# =================================================================
# FARMER REGION TABLE
# =================================================================

def build_farmer_region_table(result):

    rows = []


    for region in result["regions"]:

        candidate = (
            region["final_diagnosis"]
            if region["final_diagnosis"]
            is not None
            else
            region["resnet_class"]
        )


        rows.append({

            "Bagian Daun":
                f"#{region['region_id'] + 1}",

            "Indikasi":
                friendly_disease_name(
                    candidate
                ),

            "Hasil Pemeriksaan":
                (
                    f"{farmer_status_icon(region['status'])} "
                    f"{farmer_status_text(region['status'])}"
                ),

            "Perlu Dicek Lagi?":
                (
                    "Tidak"
                    if region["status"]
                    ==
                    "SUPPORTED_AGREEMENT"
                    else
                    "Ya"
                )
        })


    return pd.DataFrame(
        rows
    )


# =================================================================
# TECHNICAL REGION TABLE
# =================================================================

def build_technical_region_table(result):

    rows = []


    for region in result["regions"]:

        rows.append({

            "Region":
                region["region_id"] + 1,

            "YOLO":
                region["yolo_class"],

            "YOLO Confidence":
                round(
                    region[
                        "yolo_confidence"
                    ],
                    4
                ),

            "Region ResNet":
                region[
                    "resnet_class"
                ],

            "ResNet Confidence":
                (
                    round(
                        region[
                            "resnet_confidence"
                        ],
                        4
                    )
                    if region[
                        "resnet_confidence"
                    ] is not None
                    else None
                ),

            "DeepKNN Score":
                (
                    round(
                        region[
                            "deepknn_score"
                        ],
                        6
                    )
                    if region[
                        "deepknn_score"
                    ] is not None
                    else None
                ),

            "Support":
                region[
                    "sufficient_region_support"
                ],

            "Agreement":
                region[
                    "agreement"
                ],

            "Status":
                technical_status_label(
                    region[
                        "status"
                    ]
                ),

            "Final Diagnosis":
                region[
                    "final_diagnosis"
                ]
        })


    return pd.DataFrame(
        rows
    )


# =================================================================
# REGION OVERVIEW IMAGE
# =================================================================

def create_region_overview(
    image,
    result,
    show_labels=True
):

    image = image.copy()

    draw = ImageDraw.Draw(
        image
    )


    if result["branch"] != "BOX":

        return image


    for region in result["regions"]:

        x1, y1, x2, y2 = region[
            "bbox_xyxy"
        ]


        x1 = int(round(x1))
        y1 = int(round(y1))
        x2 = int(round(x2))
        y2 = int(round(y2))


        color = status_color(
            region["status"]
        )


        draw.rectangle(
            [
                x1,
                y1,
                x2,
                y2
            ],
            outline=color,
            width=3
        )


        if show_labels:

            region_number = (
                region["region_id"]
                +
                1
            )


            if (
                region["status"]
                ==
                "SUPPORTED_AGREEMENT"
            ):

                label = (
                    f"#{region_number} "
                    f"{farmer_status_short(region['status'])}"
                )

            else:

                label = (
                    f"#{region_number} "
                    f"{farmer_status_short(region['status'])}"
                )


            text_y = max(
                0,
                y1 - 14
            )


            try:

                text_box = draw.textbbox(
                    (
                        x1,
                        text_y
                    ),
                    label
                )


                draw.rectangle(
                    text_box,
                    fill="white"
                )

            except Exception:

                pass


            draw.text(
                (
                    x1,
                    text_y
                ),
                label,
                fill=color
            )


    return image


# =================================================================
# HEADER
# =================================================================

st.title(
    "🍅 Pemeriksaan Penyakit Daun Tomat"
)


st.markdown(
    """
    Unggah foto tanaman tomat untuk membantu melakukan
    **pemeriksaan awal kondisi daun**.

    Sistem akan menandai bagian daun yang perlu diperhatikan
    dan memberi tahu apakah hasilnya sudah cukup meyakinkan
    atau masih perlu diperiksa kembali.
    """
)


# =================================================================
# SIDEBAR
# =================================================================

with st.sidebar:

    st.header(
        "🍅 Tentang Aplikasi"
    )


    st.write(
        "Aplikasi ini membantu mengenali indikasi "
        "penyakit daun tomat berdasarkan foto."
    )


    st.divider()


    st.subheader(
        "📷 Tips Mengambil Foto"
    )


    st.markdown(
        """
        ✅ Ambil foto dari jarak cukup dekat

        ✅ Pastikan daun terlihat jelas

        ✅ Gunakan cahaya yang cukup

        ✅ Hindari foto yang buram

        ✅ Jika memungkinkan, arahkan kamera pada daun yang bergejala
        """
    )


    st.divider()


    st.warning(
        "Hasil aplikasi merupakan pemeriksaan awal "
        "berbasis gambar dan bukan pengganti pemeriksaan "
        "langsung oleh ahli tanaman."
    )


    # -------------------------------------------------------------
    # TECHNICAL SYSTEM INFORMATION
    # -------------------------------------------------------------

    with st.expander(
        "🔬 Informasi Teknis Sistem"
    ):

        system_status = pipeline.status()


        st.write(
            "**Device:**",
            system_status[
                "device"
            ]
        )


        st.write(
            "**YOLO confidence:**",
            f"{system_status['yolo_conf']:.2f}"
        )


        st.write(
            "**Region DeepKNN threshold:**",
            f"{system_status['region_threshold']:.6f}"
        )


        st.write(
            "**Whole-image DeepKNN threshold:**",
            f"{system_status['whole_threshold']:.6f}"
        )


        st.markdown(
            """
            **Pipeline BOX**

            YOLO → Context Crop → Quality Gate → IACE →
            Region ResNet9 → Region DeepKNN

            **Pipeline NO BOX**

            Whole Image → IACE →
            Whole ResNet9 → Whole DeepKNN
            """
        )


# =================================================================
# UPLOAD IMAGE
# =================================================================

st.divider()

st.header(
    "1️⃣ Unggah Foto Tanaman"
)


uploaded_file = st.file_uploader(
    "Pilih foto tanaman tomat",
    type=[
        "jpg",
        "jpeg",
        "png"
    ],
    help=(
        "Gunakan foto JPG, JPEG, atau PNG."
    )
)


if uploaded_file is None:

    st.info(
        "Silakan unggah foto untuk memulai pemeriksaan."
    )

    st.stop()


image_bytes = uploaded_file.getvalue()


current_hash = image_hash(
    image_bytes
)


# =================================================================
# RESET RESULT WHEN IMAGE CHANGES
# =================================================================

if (
    "image_hash"
    not in st.session_state
    or
    st.session_state[
        "image_hash"
    ]
    != current_hash
):

    st.session_state[
        "image_hash"
    ] = current_hash

    st.session_state[
        "pipeline_result"
    ] = None

    st.session_state[
        "gradcam_result"
    ] = None


original_image = load_image_bytes(
    image_bytes
)


# =================================================================
# IMAGE PREVIEW
# =================================================================

st.image(
    original_image,
    caption="Foto yang akan diperiksa",
    width="stretch"
)


# =================================================================
# ANALYZE
# =================================================================

st.header(
    "2️⃣ Mulai Pemeriksaan"
)


if st.button(
    "🔍 Periksa Tanaman",
    type="primary",
    width="stretch"
):

    with st.spinner(
        "Sedang memeriksa foto tanaman. Mohon tunggu..."
    ):

        st.session_state[
            "pipeline_result"
        ] = pipeline.predict(
            image_bytes
        )


        st.session_state[
            "gradcam_result"
        ] = None


result = st.session_state.get(
    "pipeline_result"
)


if result is None:

    st.stop()


# =================================================================
# FARMER-FRIENDLY MAIN RESULT
# =================================================================

st.divider()

st.header(
    "3️⃣ Hasil Pemeriksaan"
)


farmer_summary = build_farmer_summary(
    result
)


if farmer_summary["level"] == "success":

    st.success(
        f"✅ {farmer_summary['title']}"
    )

else:

    st.warning(
        f"⚠️ {farmer_summary['title']}"
    )


# =================================================================
# MAIN DIAGNOSIS
# =================================================================

if farmer_summary[
    "diagnosis"
] is not None:

    st.markdown(
        "### 🌿 Indikasi Utama"
    )


    st.markdown(
        f"## {friendly_disease_name(farmer_summary['diagnosis'])}"
    )


    st.write(
        farmer_summary[
            "message"
        ]
    )


else:

    st.markdown(
        "### Belum Ada Diagnosis yang Dapat Dipastikan"
    )


    st.write(
        farmer_summary[
            "message"
        ]
    )


# =================================================================
# WHAT DOES THIS MEAN?
# =================================================================

st.markdown(
    "### 💡 Apa Artinya?"
)


if farmer_summary[
    "diagnosis"
] is not None:

    if farmer_summary[
        "diagnosis"
    ] == "Healthy":

        st.write(
            "Pola pada foto lebih sesuai dengan daun "
            "yang dikenali sistem sebagai sehat."
        )

    else:

        st.write(
            "Sistem melihat pola pada daun yang mirip dengan "
            f"**{friendly_disease_name(farmer_summary['diagnosis'])}**."
        )


    st.info(
        "Hasil ini adalah pemeriksaan awal berdasarkan gambar. "
        "Periksa juga kondisi tanaman secara langsung."
    )


else:

    st.write(
        "Sistem belum menemukan bukti yang cukup kuat "
        "untuk memberikan kesimpulan penyakit dari foto ini."
    )


# =================================================================
# NEXT STEPS
# =================================================================

st.markdown(
    "### 📋 Apa yang Sebaiknya Dilakukan?"
)


if farmer_summary[
    "diagnosis"
] is not None:

    st.markdown(
        """
        1. **Periksa langsung bagian daun yang ditandai sistem.**
        2. Bandingkan kondisi pada beberapa daun lain di tanaman yang sama.
        3. Jika hasil masih meragukan, ambil foto baru dari jarak lebih dekat.
        4. Pastikan foto terang, fokus, dan daun terlihat jelas.
        5. Jika gejala meluas atau kondisi tanaman memburuk, konsultasikan dengan petugas atau ahli tanaman.
        """
    )


else:

    st.markdown(
        """
        1. Ambil foto daun dari jarak lebih dekat.
        2. Pastikan satu atau beberapa daun terlihat jelas.
        3. Gunakan pencahayaan yang cukup.
        4. Hindari gambar buram atau terlalu gelap.
        5. Jalankan pemeriksaan kembali menggunakan foto baru.
        """
    )


# =================================================================
# NO BOX RESULT
# =================================================================

if result["branch"] == "NO_BOX":

    whole = result[
        "whole_image"
    ]


    st.divider()

    st.header(
        "4️⃣ Pemeriksaan Foto Keseluruhan"
    )


    if whole["status"] == "KNOWN":

        st.success(
            "✅ Pola pada foto berhasil dikenali sistem."
        )

    else:

        st.warning(
            "⚠️ Kondisi tanaman pada foto belum dikenali "
            "dengan cukup baik."
        )


    if whole["status"] == "UNKNOWN":

        st.info(
            "Sistem memang memiliki dugaan awal, tetapi "
            "dugaan tersebut **tidak diterima sebagai "
            "diagnosis akhir** karena bukti yang tersedia "
            "belum cukup."
        )


    # -------------------------------------------------------------
    # TECHNICAL DETAIL
    # -------------------------------------------------------------

    with st.expander(
        "🔬 Lihat Detail Teknis"
    ):

        st.write(
            "**Pipeline:** NO_BOX"
        )


        st.write(
            "**Candidate ResNet:**",
            whole[
                "candidate_diagnosis"
            ]
        )


        st.write(
            "**ResNet confidence:**",
            f"{whole['resnet_confidence']:.4f}"
        )


        st.write(
            "**DeepKNN score:**",
            f"{whole['deepknn_score']:.6f}"
        )


        st.write(
            "**DeepKNN threshold:**",
            f"{whole['deepknn_threshold']:.6f}"
        )


        st.write(
            "**OOD status:**",
            whole[
                "status"
            ]
        )


        st.write(
            "**Decision:**",
            whole[
                "decision"
            ]
        )


        st.write(
            "**IACE diagnostics:**"
        )


        st.json(
            whole[
                "iace_diagnostics"
            ]
        )


    # -------------------------------------------------------------
    # WHOLE-IMAGE GRAD-CAM
    # -------------------------------------------------------------

    st.markdown(
        "### 🔎 Lihat Bagian Gambar yang Diperhatikan Sistem"
    )


    if whole["status"] == "UNKNOWN":

        st.caption(
            "Karena hasil belum dikenali dengan baik, "
            "visualisasi ini hanya menjelaskan dugaan awal "
            "model dan bukan diagnosis."
        )


    if st.button(
        "Tampilkan Penjelasan Gambar",
        key="whole_gradcam"
    ):

        with st.spinner(
            "Membuat visualisasi perhatian model..."
        ):

            explanation = (
                pipeline.explain_whole(
                    image_bytes,
                    result
                )
            )


            st.session_state[
                "gradcam_result"
            ] = {

                "type":
                    "whole",

                "result":
                    explanation
            }


    stored_gradcam = (
        st.session_state.get(
            "gradcam_result"
        )
    )


    if (
        stored_gradcam is not None
        and
        stored_gradcam.get(
            "type"
        )
        ==
        "whole"
    ):

        explanation = stored_gradcam[
            "result"
        ]


        c1, c2, c3 = st.columns(
            3
        )


        with c1:

            st.image(
                original_image,
                caption="Foto Asli",
                width="stretch"
            )


        with c2:

            st.image(
                explanation[
                    "iace_image"
                ],
                caption=(
                    "Setelah Perbaikan Pencahayaan (IACE)"
                ),
                width="stretch"
            )


        with c3:

            st.image(
                explanation[
                    "overlay"
                ],
                caption=(
                    "Bagian yang Diperhatikan Model"
                ),
                width="stretch"
            )


# =================================================================
# BOX RESULT
# =================================================================

else:

    status_counts = result[
        "status_counts"
    ]


    st.divider()

    st.header(
        "4️⃣ Bagian Daun yang Diperiksa"
    )


    # -------------------------------------------------------------
    # SIMPLE METRICS
    # -------------------------------------------------------------

    c1, c2, c3 = st.columns(
        3
    )


    c1.metric(
        "Bagian Daun Ditemukan",
        result[
            "num_yolo_regions"
        ]
    )


    c2.metric(
        "Hasil Cukup Meyakinkan",
        status_counts.get(
            "SUPPORTED_AGREEMENT",
            0
        )
    )


    review_total = (

        status_counts.get(
            "SUPPORTED_DISAGREEMENT",
            0
        )

        +

        status_counts.get(
            "LOW_REGION_SUPPORT_UNCERTAIN",
            0
        )

        +

        status_counts.get(
            "LOW_QUALITY",
            0
        )
    )


    c3.metric(
        "Perlu Dicek Lagi",
        review_total
    )


    # -------------------------------------------------------------
    # OVERVIEW
    # -------------------------------------------------------------

    show_labels = st.checkbox(
        "Tampilkan nomor pada bagian daun",
        value=True
    )


    overview = create_region_overview(
        original_image,
        result,
        show_labels
    )


    st.image(
        overview,
        caption=(
            "Bagian daun yang ditemukan dan diperiksa sistem"
        ),
        width="stretch"
    )


    st.markdown(
        """
        **Keterangan warna**

        🟢 **Hijau** — hasil cukup meyakinkan
        🟠 **Oranye** — perlu diperiksa kembali
        🔴 **Merah** — kualitas gambar bagian tersebut kurang baik
        """
    )


    # -------------------------------------------------------------
    # FARMER TABLE
    # -------------------------------------------------------------

    st.markdown(
        "### Ringkasan Bagian Daun"
    )


    farmer_df = (
        build_farmer_region_table(
            result
        )
    )


    st.dataframe(
        farmer_df,
        width="stretch",
        hide_index=True
    )


    # -------------------------------------------------------------
    # REGION INSPECTION
    # -------------------------------------------------------------

    st.divider()

    st.header(
        "5️⃣ Periksa Bagian Daun Lebih Dekat"
    )


    region_numbers = [

        region[
            "region_id"
        ]
        +
        1

        for region
        in result[
            "regions"
        ]
    ]


    selected_number = st.selectbox(
        "Pilih bagian daun",
        region_numbers,
        format_func=lambda n:
            f"Bagian Daun #{n}"
    )


    selected_region = result[
        "regions"
    ][
        selected_number - 1
    ]


    st.markdown(
        f"### "
        f"{farmer_status_icon(selected_region['status'])} "
        f"Bagian Daun #{selected_number}"
    )


    st.markdown(
        f"**{farmer_status_text(selected_region['status'])}**"
    )


    candidate_name = (

        selected_region[
            "final_diagnosis"
        ]

        if selected_region[
            "final_diagnosis"
        ] is not None

        else selected_region[
            "resnet_class"
        ]
    )


    if candidate_name is not None:

        st.write(
            "**Indikasi:**",
            friendly_disease_name(
                candidate_name
            )
        )


    if (
        selected_region["status"]
        ==
        "SUPPORTED_AGREEMENT"
    ):

        st.success(
            "Dua komponen pemeriksaan utama memberikan "
            "hasil yang saling mendukung dan pola region "
            "juga memiliki dukungan yang cukup."
        )


    elif (
        selected_region["status"]
        ==
        "SUPPORTED_DISAGREEMENT"
    ):

        st.warning(
            "Komponen pemeriksaan memberikan hasil yang "
            "berbeda. Bagian ini sebaiknya diperiksa kembali."
        )


    elif (
        selected_region["status"]
        ==
        "LOW_REGION_SUPPORT_UNCERTAIN"
    ):

        st.warning(
            "Sistem belum memiliki dukungan pola yang "
            "cukup untuk memastikan hasil pada bagian ini."
        )


    elif (
        selected_region["status"]
        ==
        "LOW_QUALITY"
    ):

        st.error(
            "Bagian gambar ini kurang baik untuk diperiksa. "
            "Coba ambil foto yang lebih jelas."
        )


    # -------------------------------------------------------------
    # PREPROCESSING IMAGE
    # -------------------------------------------------------------

    if selected_region[
        "eligible"
    ]:

        region_pre = (
            pipeline.preprocess_region(
                original_image,
                selected_region[
                    "bbox_xyxy"
                ]
            )
        )


        before_col, after_col = (
            st.columns(2)
        )


        with before_col:

            st.image(
                region_pre[
                    "crop"
                ],
                caption=(
                    "Bagian Daun Sebelum Perbaikan Gambar"
                ),
                width="stretch"
            )


        with after_col:

            st.image(
                region_pre[
                    "iace_image"
                ],
                caption=(
                    "Setelah Perbaikan Pencahayaan (IACE)"
                ),
                width="stretch"
            )


        # ---------------------------------------------------------
        # GRAD-CAM
        # ---------------------------------------------------------

        st.markdown(
            "### 🔎 Bagian yang Diperhatikan Sistem"
        )


        st.write(
            "Visualisasi berikut membantu melihat bagian "
            "daun yang paling memengaruhi prediksi model."
        )


        if (
            selected_region[
                "status"
            ]
            !=
            "SUPPORTED_AGREEMENT"
        ):

            st.info(
                "Hasil pada region ini belum menjadi diagnosis "
                "yang diterima. Visualisasi hanya menjelaskan "
                "dugaan model."
            )


        gradcam_key = (
            f"gradcam_region_"
            f"{selected_number}"
        )


        if st.button(
            "Tampilkan Area Perhatian Model",
            key=gradcam_key
        ):

            with st.spinner(
                "Membuat visualisasi perhatian model..."
            ):

                explanation = (
                    pipeline.explain_region(
                        image_bytes,
                        result,
                        region_number=
                            selected_number
                    )
                )


                st.session_state[
                    "gradcam_result"
                ] = {

                    "type":
                        "region",

                    "region_number":
                        selected_number,

                    "result":
                        explanation
                }


        stored_gradcam = (
            st.session_state.get(
                "gradcam_result"
            )
        )


        if (
            stored_gradcam is not None
            and
            stored_gradcam.get(
                "type"
            )
            ==
            "region"
            and
            stored_gradcam.get(
                "region_number"
            )
            ==
            selected_number
        ):

            explanation = stored_gradcam[
                "result"
            ]


            g1, g2, g3 = st.columns(
                3
            )


            with g1:

                st.image(
                    explanation[
                        "crop"
                    ],
                    caption="Bagian Daun",
                    width="stretch"
                )


            with g2:

                st.image(
                    explanation[
                        "iace_image"
                    ],
                    caption=(
                        "Setelah IACE"
                    ),
                    width="stretch"
                )


            with g3:

                st.image(
                    explanation[
                        "overlay"
                    ],
                    caption=(
                        "Area yang Diperhatikan Model"
                    ),
                    width="stretch"
                )


            st.caption(
                "Warna pada visualisasi menunjukkan area "
                "yang memberi kontribusi lebih besar terhadap "
                "prediksi model. Visualisasi ini bukan "
                "pemetaan lesi secara piksel."
            )


    else:

        st.error(
            "Bagian daun ini tidak diproses lebih lanjut "
            "karena kualitas gambarnya belum memenuhi syarat."
        )


    # -------------------------------------------------------------
    # TECHNICAL DETAILS
    # -------------------------------------------------------------

    st.divider()


    with st.expander(
        "🔬 Lihat Detail Teknis untuk Peneliti"
    ):

        st.write(
            "**Pipeline Branch:**",
            result[
                "branch"
            ]
        )


        st.write(
            "**Inference Time:**",
            f"{result['inference_seconds']:.3f} detik"
        )


        st.write(
            "**Detected regions:**",
            result[
                "num_yolo_regions"
            ]
        )


        st.write(
            "**Eligible regions:**",
            result[
                "num_eligible_regions"
            ]
        )


        st.write(
            "**Sufficient-support regions:**",
            result[
                "num_sufficient_support"
            ]
        )


        st.write(
            "**Status counts:**"
        )

        st.json(
            result[
                "status_counts"
            ]
        )


        technical_df = (
            build_technical_region_table(
                result
            )
        )


        st.dataframe(
            technical_df,
            width="stretch",
            hide_index=True
        )


        if selected_region[
            "eligible"
        ]:

            st.markdown(
                "#### Selected Region Technical Detail"
            )


            st.write(
                "**YOLO prediction:**",
                selected_region[
                    "yolo_class"
                ]
            )


            st.write(
                "**YOLO confidence:**",
                selected_region[
                    "yolo_confidence"
                ]
            )


            st.write(
                "**Region ResNet:**",
                selected_region[
                    "resnet_class"
                ]
            )


            st.write(
                "**ResNet confidence:**",
                selected_region[
                    "resnet_confidence"
                ]
            )


            st.write(
                "**DeepKNN score:**",
                selected_region[
                    "deepknn_score"
                ]
            )


            st.write(
                "**DeepKNN threshold:**",
                selected_region[
                    "deepknn_threshold"
                ]
            )


            st.write(
                "**Agreement:**",
                selected_region[
                    "agreement"
                ]
            )


            st.write(
                "**Internal status:**",
                selected_region[
                    "status"
                ]
            )


            st.write(
                "**IACE diagnostics:**"
            )

            st.json(
                region_pre[
                    "iace_diagnostics"
                ]
            )


            st.write(
                "**Quality gate:**"
            )

            st.json(
                selected_region[
                    "quality"
                ]
            )


# =================================================================
# GLOBAL TECHNICAL INFORMATION
# =================================================================

st.divider()


with st.expander(
    "ℹ️ Tentang Cara Kerja Sistem"
):

    st.markdown(
        """
        Sistem menggunakan beberapa tahap pemeriksaan:

        **1. YOLO**
        Mencari bagian daun yang kemungkinan memiliki pola penyakit.

        **2. Context-Aware Crop**
        Mengambil bagian daun beserta area di sekitarnya.

        **3. Quality Gate**
        Memeriksa apakah bagian gambar cukup jelas untuk dianalisis.

        **4. IACE**
        Membantu memperbaiki kondisi pencahayaan gambar sebelum
        masuk ke model klasifikasi.

        **5. ResNet9**
        Menganalisis pola penyakit pada bagian daun.

        **6. DeepKNN**
        Memeriksa apakah pola yang ditemukan cukup mirip dengan
        contoh yang dikenal sistem.

        **7. Grad-CAM**
        Menampilkan bagian gambar yang paling berpengaruh
        terhadap prediksi model.
        """
    )


# =================================================================
# FOOTER
# =================================================================

st.divider()


st.caption(
    "🍅 Sistem Pemeriksaan Penyakit Daun Tomat — "
    "Prototype penelitian berbasis YOLO, IACE, "
    "ResNet9, DeepKNN, dan Grad-CAM."
)


st.caption(
    "Hasil sistem digunakan sebagai bantuan pemeriksaan awal "
    "dan bukan pengganti diagnosis langsung oleh ahli tanaman."
)
