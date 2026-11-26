"""
Limpieza del Speed Dating dataset -> data/speed_dating_clean.csv

Cada cita aparece dos veces (A->B y B->A), así que nos quedamos solo con las
filas de mujeres (gender == 0): cada fila es una cita vista desde ella.

Features (todas las puntuaciones son 1-10, puestas durante la cita):
    w_attr, w_sinc, w_intel, w_fun, w_amb, w_shar
        -> puntuación que ELLA le da a ÉL (atractivo, sinceridad, inteligencia,
           diversión, ambición, intereses compartidos)
    m_attr, m_sinc, m_intel, m_fun, m_amb, m_shar
        -> puntuación que ÉL le da a ELLA
    age_diff  -> edad de él - edad de ella (positivo = él es mayor)
    samerace  -> 1 si son de la misma raza
    int_corr  -> correlación entre sus intereses (hobbies) declarados

Targets:
    w_dec  -> ella dice que sí (dec)
    m_dec  -> él dice que sí (dec_o)
(match = w_dec * m_dec, se calcula cuando haga falta; no se guarda)

Se descartan `like` y `prob` (son casi la propia decisión) y los ids.
Las filas con algún valor nulo se eliminan.
"""
from pathlib import Path

import pandas as pd

DATA = Path(__file__).parent / "data"
RATINGS = ["attr", "sinc", "intel", "fun", "amb", "shar"]

df = pd.read_csv(DATA / "Speed Dating Data.csv", encoding="latin1")
women = df[df["gender"] == 0]

clean = pd.DataFrame(index=women.index)
for r in RATINGS:
    clean[f"w_{r}"] = women[r]
    clean[f"m_{r}"] = women[f"{r}_o"]
clean["age_diff"] = women["age_o"] - women["age"]
clean["samerace"] = women["samerace"]
clean["int_corr"] = women["int_corr"]
clean["w_dec"] = women["dec"]
clean["m_dec"] = women["dec_o"]

print(f"Filas de mujeres: {len(clean)}")
print("Nulos por columna (%):")
print((clean.isna().mean() * 100).round(1).to_string())

assert (women["match"] == women["dec"] * women["dec_o"]).all()
clean = clean.dropna().reset_index(drop=True)

print(f"\nFilas tras eliminar nulos: {len(clean)}")
print(clean[["w_dec", "m_dec"]].mean().round(3).rename("tasa de 'sí'").to_string())

out = DATA / "speed_dating_clean.csv"
clean.to_csv(out, index=False)
print(f"\nGuardado en {out}")
