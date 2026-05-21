import pandas as pd
import joblib

#from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier


from sklearn.model_selection import train_test_split


#abrir o arquivo csv com as coordernadas
arq = pd.read_csv("dados.csv", header=None)

y = arq[0]
x = arq.iloc[:, 1:]

x_treino, x_teste, y_treino, y_teste = train_test_split(x, y, test_size=0.2, random_state=42)

#modelo = RandomForestClassifier()
modelo = MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=1000)

modelo.fit(x_treino, y_treino)

acuracia = modelo.score(x_teste, y_teste)
print(f"Acurácia: {acuracia * 100:.2f}%")

joblib.dump(modelo, "modelo.pkl")
print("Modelo salvo!")