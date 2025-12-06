

import re, random, numpy as np, pandas as pd
from unidecode import unidecode
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.pipeline import Pipeline
import joblib

random.seed(42); np.random.seed(42)



positivos = [
    "Excelente servicio", "Muy buena atención", "Me encantó el producto",
    "Rápido y confiable", "Todo llegó perfecto", "Calidad superior",
    "Lo recomiendo totalmente", "Volveré a comprar", "Precio justo y buena calidad",
    "El soporte fue amable", "Experiencia increíble", "Funcionó mejor de lo esperado",
    "Entregado a tiempo", "Muy satisfecho", "Cinco estrellas",
    "La comida estaba deliciosa", "El empaque impecable", "Súper recomendable",
    "Buen trato del personal", "Gran experiencia",
   
    "Maravillosa calidad", "Atención espectacular", "Volveré sin duda"
]

negativos = [
    "Pésimo servicio","Muy mala atención","Odio este producto",
    "Lento y poco confiable","Llegó dañado","Calidad terrible",
    "No lo recomiendo","No vuelvo a comprar","Caro y mala calidad",
    "El soporte fue grosero","Experiencia horrible","Peor de lo esperado",
    "Entregado tarde","Muy decepcionado","Una estrella",
    "La comida estaba fría","El empaque roto","Nada recomendable",
    "Mal trato del personal","Mala experiencia",
    
    "Horrible experiencia desde el inicio", "No sirve para nada", "Una completa estafa"
]

def variantes(frase):
    extras = ["", "!", "!!", " 🙂", " 😡", " de verdad", " en serio", " 10/10", " 1/10"]
    return frase + random.choice(extras)

pos = [variantes(p) for _ in range(10) for p in positivos] 
neg = [variantes(n) for _ in range(10) for n in negativos]

df = pd.DataFrame({
    "texto": pos + neg,
    "etiqueta": [1]*len(pos) + [0]*len(neg)
}).sample(frac=1, random_state=42).reset_index(drop=True)

print(df.head())



def limpiar(texto):
    texto = texto.lower()
    texto = unidecode(texto)                        # normalizar acentos
    texto = re.sub(r"http\S+|www\S+", " URL ", texto)  # eliminar URLs
    texto = re.sub(r"[^\w\s]", " ", texto)         # quitar símbolos excepto letras/números
    texto = re.sub(r"\d+", " NUM ", texto)         # reemplazar números
    texto = re.sub(r"\s+", " ", texto).strip()
    return texto

df["clean"] = df["texto"].apply(limpiar)



X_train, X_test, y_train, y_test = train_test_split(
    df["clean"], df["etiqueta"],
    test_size=0.2, random_state=42, stratify=df["etiqueta"]
)



modelos = {
    "LinearSVC": LinearSVC(class_weight="balanced", random_state=42),
    "LogReg": LogisticRegression(max_iter=300, class_weight="balanced"),
    "SGD": SGDClassifier(loss="hinge", max_iter=2000, class_weight="balanced")
}

for nombre, modelo in modelos.items():
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("clf", modelo)
    ])
    scores = cross_val_score(pipe, df["clean"], df["etiqueta"], cv=5, scoring="f1_macro")
    print(f"{nombre} -> F1_macro: {scores.mean():.3f} ± {scores.std():.3f}")




param_grid = {
    "tfidf__ngram_range": [(1,1), (1,2)],
    "tfidf__min_df": [2, 3, 5],
    "tfidf__max_features": [10000, 30000, None],
    "clf__C": [0.5, 1, 2]  # para LinearSVC o LogisticRegression
}

pipe = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("clf", LinearSVC(class_weight="balanced"))
])

grid = GridSearchCV(
    pipe, param_grid, cv=5, scoring="f1_macro", n_jobs=-1, verbose=2
)
grid.fit(df["clean"], df["etiqueta"])

print("\nMejores parámetros:", grid.best_params_)
print("Mejor F1_macro:", grid.best_score_)




mejor = grid.best_estimator_

pred = mejor.predict(X_test)
print("\nReporte final:")
print(classification_report(y_test, pred))

joblib.dump(mejor, "modelo_sentimientos.joblib")
print("Modelo guardado con éxito.")
