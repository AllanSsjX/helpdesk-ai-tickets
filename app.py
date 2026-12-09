import os
import json
import re

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd
import streamlit as st
from tensorflow import keras

# Configuración de la página
st.set_page_config(page_title="Enrutador de Tickets NLP", layout="centered")

st.title("Enrutador Inteligente de Tickets - Allan Avila - UTH")
st.caption("Computación en la Nube | HelpDesk AI (Opción B - NLP)")
st.write("Escribe o pega un correo, queja o ticket en inglés para clasificarlo por departamento, prioridad y obtener una respuesta sugerida.")

# Cargar el modelo y vocabulario
@st.cache_resource
def cargar_modelo():
    modelo = keras.models.load_model("modelo.keras", compile=False)
    with open("tokenizer.json", "r", encoding="utf-8") as f:
        tokenizer = json.load(f)
    return modelo, tokenizer

# Función de limpieza (idéntica a la usada en entrenamiento)
def limpiar_texto(texto):
    texto = str(texto).lower()
    texto = re.sub(r'<.*?>', '', texto)
    texto = re.sub(r'[^a-z\s]', '', texto)
    texto = re.sub(r'\s+', ' ', texto).strip()
    return texto

def convertir_secuencia(texto, word_index, max_len):
    secuencia = np.zeros((1, max_len), dtype=np.int32)
    tokens = [word_index.get(p, 1) for p in texto.split()[:max_len]]
    secuencia[0, :len(tokens)] = tokens
    return secuencia

# Información de enrutamiento y respuestas sugeridas por departamento
EN_RUTAMIENTO = {
    "Urgente": {
        "prioridad": "Alta / Urgente (SLA: 15 minutos)",
        "area": "Seguridad y Prevención de Fraudes",
        "accion": "Bloquear preventivamente la tarjeta o cuenta comprometida y contactar al cliente de inmediato para validar los movimientos.",
        "respuesta": (
            "Estimado cliente,\n\n"
            "Hemos recibido su reporte y lo marcamos con prioridad URGENTE en el área de Seguridad y Fraudes. "
            "Como medida preventiva ya iniciamos la revisión de su cuenta y un agente especializado se comunicará con usted "
            "en menos de 15 minutos para asegurar su tarjeta y resolver el inconveniente.\n\n"
            "Saludos cordiales,\nSoporte de Seguridad"
        )
    },
    "Facturación": {
        "prioridad": "Alta (SLA: 2 horas)",
        "area": "Departamento de Facturación y Reembolsos",
        "accion": "Verificar el cargo, comisión o tipo de cambio aplicado en la transacción y gestionar el ajuste o reembolso correspondiente.",
        "respuesta": (
            "Estimado cliente,\n\n"
            "Gracias por contactarnos. Su caso fue asignado al departamento de Facturación y Reembolsos. "
            "Nuestro equipo está verificando el detalle del cobro o reembolso reportado y le enviaremos una respuesta "
            "con la resolución en un plazo máximo de 2 horas.\n\n"
            "Saludos cordiales,\nDepartamento de Facturación"
        )
    },
    "Cancelaciones y Tarjetas": {
        "prioridad": "Media (SLA: 4 horas)",
        "area": "Gestión de Tarjetas y Cancelaciones",
        "accion": "Consultar el estado de entrega o activación de la tarjeta, o validar saldos pendientes antes de procesar la cancelación.",
        "respuesta": (
            "Estimado cliente,\n\n"
            "Hemos recibido su solicitud y fue dirigida al equipo de Gestión de Tarjetas y Cancelaciones. "
            "Estamos revisando el estado de su tarjeta o trámite de cancelación y le confirmaremos los detalles "
            "en un plazo máximo de 4 horas.\n\n"
            "Saludos cordiales,\nOperaciones de Tarjetas"
        )
    },
    "Soporte Técnico": {
        "prioridad": "Normal (SLA: 8 horas)",
        "area": "Mesa de Soporte Técnico y Cuentas",
        "accion": "Revisar configuración de la cuenta, verificación de identidad o consulta en la aplicación y enviar guía de solución.",
        "respuesta": (
            "Estimado cliente,\n\n"
            "Su consulta ha sido registrada y enrutada a nuestra Mesa de Soporte Técnico. "
            "Un agente revisará los datos de su cuenta y le enviará las instrucciones para resolver su solicitud "
            "en menos de 8 horas.\n\n"
            "Saludos cordiales,\nMesa de Soporte Técnico"
        )
    }
}

ejemplos = {
    "Escribir ticket propio": "",
    "Ejemplo - Urgente (tarjeta robada)": "Someone stole my card and there is a payment I do not recognize on my account.",
    "Ejemplo - Facturación (cobro extra)": "I was charged an extra fee on my payment and I would like a refund.",
    "Ejemplo - Cancelaciones y Tarjetas": "I ordered a physical card two weeks ago and it still has not arrived, I want to cancel it.",
    "Ejemplo - Soporte Técnico (cuenta/app)": "How can I verify my identity in the app and update my address?"
}

if not os.path.exists("modelo.keras") or not os.path.exists("tokenizer.json"):
    st.error("Faltan los archivos modelo.keras y tokenizer.json en la raíz del proyecto.")
    st.stop()

modelo, tokenizer = cargar_modelo()

ejemplo_sel = st.selectbox("Probar con un ejemplo rápido (opcional):", list(ejemplos.keys()))

ticket = st.text_area(
    "Ingresa el correo o ticket aquí:",
    value=ejemplos[ejemplo_sel],
    height=140,
    placeholder="Ejemplo: I was charged twice for the same purchase and need a refund."
)

if st.button("Clasificar Ticket"):
    if ticket.strip() == "":
        st.warning("Por favor, escribe un ticket antes de analizar.")
    else:
        texto_limpio = limpiar_texto(ticket)
        secuencia = convertir_secuencia(texto_limpio, tokenizer["word_index"], tokenizer["max_length"])
        probabilidades = modelo.predict(secuencia, verbose=0)[0]

        clases = tokenizer["classes"]
        indice = int(np.argmax(probabilidades))
        prediccion = clases[indice]
        confianza = float(probabilidades[indice]) * 100
        info = EN_RUTAMIENTO[prediccion]

        st.subheader("Resultado del Enrutamiento:")
        if prediccion == "Urgente":
            st.error(f"**Departamento:** {prediccion} | **Prioridad:** {info['prioridad']} | **Confianza:** {confianza:.2f}%")
        elif prediccion == "Facturación":
            st.warning(f"**Departamento:** {prediccion} | **Prioridad:** {info['prioridad']} | **Confianza:** {confianza:.2f}%")
        elif prediccion == "Cancelaciones y Tarjetas":
            st.info(f"**Departamento:** {prediccion} | **Prioridad:** {info['prioridad']} | **Confianza:** {confianza:.2f}%")
        else:
            st.success(f"**Departamento:** {prediccion} | **Prioridad:** {info['prioridad']} | **Confianza:** {confianza:.2f}%")

        st.write(f"**Área asignada:** {info['area']}")
        st.write(f"**Acción recomendada:** {info['accion']}")

        st.subheader("Respuesta sugerida lista para enviar:")
        st.text_area("Puedes editar o copiar esta respuesta:", value=info["respuesta"], height=180)

        st.divider()
        st.write("Probabilidad por departamento:")
        df_probs = pd.DataFrame({
            "Departamento": clases,
            "Probabilidad (%)": [round(float(p) * 100, 2) for p in probabilidades]
        }).sort_values("Probabilidad (%)", ascending=False)
        st.dataframe(df_probs, use_container_width=True, hide_index=True)
