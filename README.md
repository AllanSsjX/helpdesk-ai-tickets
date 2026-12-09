# Servicio Web de Enrutamiento Inteligente de Tickets (HelpDesk AI)

**Estudiante:** Allan David Avila Perez  
**Asignatura:** Computación en la Nube  
**Universidad:** UTH  
**Docente:** Ing. Asalia Zavala  

---

## Descripción del Servicio

Aplicación web de Procesamiento de Lenguaje Natural (NLP) desarrollada con **Python**, **TensorFlow/Keras** y **Streamlit** correspondiente a la **Opción B (HelpDesk AI)**. Permite ingresar un correo, queja o ticket de soporte en inglés, clasificarlo automáticamente en uno de cuatro departamentos (**Urgente**, **Facturación**, **Cancelaciones y Tarjetas** o **Soporte Técnico**), asignar su nivel de prioridad/SLA, mostrar la acción recomendada y generar una respuesta sugerida lista para enviar.

El modelo fue entrenado en Google Colab utilizando una red neuronal en Keras (`Embedding` + `GlobalAveragePooling1D` + `Dense` + `Dropout` + `Dense softmax`) con el dataset real **Banking77** de Hugging Face, usando una división de 80% entrenamiento y 20% prueba durante 5 epochs.

---

## Enlaces del Proyecto

- **Aplicación en Producción (Streamlit):** [https://appdesk-ai-tickets-xkcvzjrpkjc3erxfbcbx4s.streamlit.app/](https://appdesk-ai-tickets-xkcvzjrpkjc3erxfbcbx4s.streamlit.app/)
- **Notebook de Entrenamiento (Google Colab):** [Ver notebook en Google Colab](https://colab.research.google.com/drive/154P3OP2RmRF_1ZfLsEO79a_i2stSNvkQ?usp=sharing)
- **Dataset Utilizado (Hugging Face):** [Banking77 (`mteb/banking77`)](https://huggingface.co/datasets/mteb/banking77)
- **Repositorio en GitHub:** [https://github.com/AllanSsjX/helpdesk-ai-tickets](https://github.com/AllanSsjX/helpdesk-ai-tickets)

---

## Estructura del Repositorio

```text
helpdesk-ai-tickets/
├── app.py                    # Aplicación web en Streamlit (interfaz, inferencia y servicio)
├── notebook_examen.ipynb     # Notebook ejecutado en Google Colab con salidas visibles
├── modelo.keras              # Modelo entrenado exportado en formato Keras
├── tokenizer.json            # Vocabulario, longitud máxima y clases para inferencia
├── requirements.txt          # Librerías necesarias para ejecutar la app en la nube
└── README.md                 # Documentación del proyecto y enlace a la app desplegada
```

---

## Resultados de Evaluación del Modelo

Sobre el conjunto de prueba (2,614 tickets):

- **Exactitud (Accuracy):** `93.34%` (`0.9334`)

| Departamento | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **Cancelaciones y Tarjetas** | 0.93 | 0.94 | 0.93 | 673 |
| **Facturación** | 0.94 | 0.94 | 0.94 | 953 |
| **Soporte Técnico** | 0.93 | 0.92 | 0.92 | 658 |
| **Urgente** | 0.93 | 0.93 | 0.93 | 330 |
| **Promedio Macro / Ponderado** | **0.93** | **0.93** | **0.93** | **2614** |

---

## Ejecución Local

```bash
pip install -r requirements.txt
streamlit run app.py
```
