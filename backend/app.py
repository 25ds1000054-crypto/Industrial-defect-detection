
import streamlit as st
import tempfile
import os
import numpy as np
from PIL import Image

from backend.inference import load_models, predict, CLASS_NAMES

# --------------------------------------------------
# Page configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Industrial Defect Detection",
    page_icon="🏭",
    layout="wide"
)

st.title("🏭 Industrial Surface Defect Detection")

st.markdown(
    """
    Upload an industrial surface image to detect defects
    using a weighted ensemble of SegFormer-B2,
    SegFormer-B4 and U-Net.
    """
)

# --------------------------------------------------
# Load models once
# --------------------------------------------------

@st.cache_resource
def get_models():
    return load_models()


try:
    with st.spinner("Loading AI models..."):
        models = get_models()

    st.success("All three models loaded successfully!")

except Exception as error:
    st.error(f"Model loading failed: {error}")
    st.stop()


# --------------------------------------------------
# Image upload
# --------------------------------------------------

uploaded_file = st.file_uploader(
    "Upload an industrial surface image",
    type=["jpg", "jpeg", "png", "bmp"]
)

CLASS_COLORS = {
    "defect_a": [255, 0, 0],
    "defect_b": [0, 180, 255],
    "defect_c": [255, 210, 0],
    "defect_d": [0, 220, 100]
}


# --------------------------------------------------
# Prediction
# --------------------------------------------------

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Original Image")
        st.image(image, use_container_width=True)

    with col2:
        st.subheader("Image Information")
        st.write(f"Filename: {uploaded_file.name}")
        st.write(f"Original dimensions: {image.size}")

    if st.button("🔍 Predict Defects", type="primary"):

        temp_path = None

        try:
            # Save uploaded image temporarily
            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=os.path.splitext(uploaded_file.name)[1]
            ) as temp_file:

                temp_file.write(uploaded_file.getvalue())
                temp_path = temp_file.name

            with st.spinner("Running defect detection..."):

                results, masks = predict(temp_path, models)

            st.success("Prediction completed successfully!")

            # ------------------------------------------
            # Results summary
            # ------------------------------------------

            st.header("Defect Detection Results")

            result_columns = st.columns(4)

            for index, class_name in enumerate(CLASS_NAMES):

                result = results[class_name]

                with result_columns[index]:

                    st.metric(
                        label=class_name,
                        value=(
                            "Detected"
                            if result["detected"]
                            else "Not detected"
                        ),
                        delta=f'{result["pixel_count"]:,} pixels'
                        if result["detected"]
                        else None
                    )

            # ------------------------------------------
            # Individual masks
            # ------------------------------------------

            st.header("Individual Segmentation Masks")

            mask_columns = st.columns(4)

            for index, class_name in enumerate(CLASS_NAMES):

                with mask_columns[index]:

                    st.subheader(class_name)

                    mask_image = (
                        masks[class_name].astype(np.uint8) * 255
                    )

                    st.image(
                        mask_image,
                        caption=f'{results[class_name]["pixel_count"]:,} pixels',
                        use_container_width=True
                    )

            # ------------------------------------------
            # Combined colored overlay
            # ------------------------------------------

            st.header("Combined Defect Overlay")

            original = Image.open(temp_path).convert("L")
            original = original.resize((800, 128))

            original_array = np.array(original)

            overlay = np.repeat(
                original_array[:, :, None],
                3,
                axis=2
            ).astype(np.float32)

            for class_name in CLASS_NAMES:

                mask = masks[class_name].astype(bool)

                color = np.array(
                    CLASS_COLORS[class_name],
                    dtype=np.float32
                )

                overlay[mask] = (
                    0.5 * overlay[mask]
                    + 0.5 * color
                )

            overlay = np.clip(
                overlay, 0, 255
            ).astype(np.uint8)

            st.image(
                overlay,
                caption="Combined colored defect segmentation",
                use_container_width=True
            )

            # ------------------------------------------
            # Legend
            # ------------------------------------------

            st.subheader("Defect Color Legend")

            for class_name, color in CLASS_COLORS.items():

                st.markdown(
                    f"""
                    <div style="display:flex;align-items:center;gap:10px;">
                        <div style="
                            width:18px;
                            height:18px;
                            background:rgb({color[0]},{color[1]},{color[2]});
                            border-radius:4px;">
                        </div>
                        <span>{class_name}</span>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

        except Exception as error:
            st.error(f"Prediction failed: {error}")

        finally:
            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)
