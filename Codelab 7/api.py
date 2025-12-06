from fastapi import FastAPI
import joblib
import uvicorn
import re
from unidecode import unidecode

app = FastAPI()


modelo = joblib.load("modelo_sentimientos.joblib")


def limpiar(texto):
    texto = texto.lower()
    texto = unidecode(texto)
    texto = re.sub(r"http\S+|www\S+", " URL ", texto)
    texto = re.sub(r"[^\w\s]", " ", texto)
    texto = re.sub(r"\d+", " NUM ", texto)
    texto = re.sub(r"\s+", " ", texto).strip()
    return texto

@app.get("/")
def home():
    return {"mensaje": "API de análisis de sentimientos lista"}

@app.post("/predecir/")
def predecir(texto: str):
    t = limpiar(texto)
    pred = modelo.predict([t])[0]
    return {"sentimiento": "positivo" if pred == 1 else "negativo"}



