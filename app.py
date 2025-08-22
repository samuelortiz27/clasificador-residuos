import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# ================================
# 1. Cargar el modelo .h5
# ================================
@st.cache_resource
def load_model():
    model = tf.keras.models.load_model("modelo_finetuned_continuado_v3.h5")
    return model

model = load_model()

# ================================
# 2. Diccionario de clases
# ================================
class_labels = ['cardboard', 'glass', 'metal', 'organic', 'paper', 'plastic', 'trash']

class_mapping = {
    "cardboard": "Reciclable",
    "glass": "Reciclable",
    "metal": "Reciclable",
    "organic": "Orgánico",
    "paper": "Reciclable",
    "plastic": "Reciclable",
    "trash": "No reciclable",
}

# ================================
# 3. Encabezado con logo
# ================================
col1, col2 = st.columns([1, 4])

with col1:
    st.image("D:/Documents/app_clasificador/contenedores/logo_u.jpg", width=180)  # Ruta del logo de la U

with col2:
    st.markdown(
        """
        ### ♻️ Clasificador de Residuos ♻️  
        """
    )

st.write("---")  # Separador

# ================================
# 4. Descripción general
# ================================
st.write("Sube una imagen y el modelo predecirá si es **Reciclable**, **Orgánico** o **No reciclable**.")

# Mostrar imagen general al inicio
st.image(r"D:\Documents\app_clasificador\contenedores\contenedores_generales.jpg",
            caption="Contenedores de separación",
            use_container_width=True)

# ================================
# 5. Subir imagen
# ================================
uploaded_file = st.file_uploader("📤 Sube una imagen", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    # Mostrar imagen cargada
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="🖼️ Imagen cargada", use_container_width=True)

    # Preprocesar
    img = image.resize((224, 224))  
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # ================================
    # 6. Predicción
    # ================================
    prediction = model.predict(img_array)
    pred_class = np.argmax(prediction, axis=1)[0]
    class_name = class_labels[pred_class]
    reciclaje_status = class_mapping[class_name]

    # ================================
    # 7. Mostrar resultado
    # ================================
    st.write("### 📊 Resultado:")
    st.success(f"El residuo es: **{reciclaje_status}**")
    st.write(f"Confianza del modelo: **{np.max(prediction)*100:.2f}%**")

    # ================================
    # 8. Mostrar contenedor específico
    # ================================
    if reciclaje_status == "Reciclable":
        col1, col2, col3 = st.columns([1,2,1])
        with col2:
            st.image("D:/Documents/app_clasificador/contenedores/contenedor_reciclable.jpg",
                    caption="Contenedor Blanco - Reciclables", width=250)

    elif reciclaje_status == "Orgánico":
        col1, col2, col3 = st.columns([1,2,1])
        with col2:
            st.image("D:/Documents/app_clasificador/contenedores/contenedor_organico.jpg",
                    caption="Contenedor Verde - Orgánicos", width=250)

    elif reciclaje_status == "No reciclable":
        col1, col2, col3 = st.columns([1,2,1])
        with col2:
            st.image("D:/Documents/app_clasificador/contenedores/contenedor_no_reciclable.jpg",
                    caption="Contenedor Negro - No reciclables", width=250)


# ================================
# 9. Pie de página con créditos
# ================================
st.write("---")
st.markdown(
    """
        **Creadores:**  
    - Samuel Esteban Ortiz  
    - David Santiago Grisales  

    *Universidad Cooperativa de Colombia - Ingeniería de Sistemas*  
    """
)
