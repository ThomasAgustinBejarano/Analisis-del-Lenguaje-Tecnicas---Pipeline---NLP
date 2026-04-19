import nltk
import string
from nltk import word_tokenize
from nltk import FreqDist
from nltk.stem import WordNetLemmatizer
from nltk.corpus import wordnet
from sklearn.feature_extraction.text import TfidfVectorizer
from nltk.corpus import stopwords
import matplotlib.pyplot as plt 


lematizar_herramienta = WordNetLemmatizer()
vectorizar_herramienta = TfidfVectorizer()


def corpus_tokenizado(texto):
    texto_tokenizado = word_tokenize(" ".join(texto))
    return texto_tokenizado

def quitar_stopwords(texto_tokenizado):
    ingles = stopwords.words("english")
    texto_limpio = [w.lower() for w in texto_tokenizado if w.lower() not in ingles 
                    and w not in string.punctuation
                    and w not in ["'s", '|', '--', "''", "``", "“", "”", "—", "’", "‘", ".-", ".", ",", "!", "?"]
    ]
    return texto_limpio

def clasificacion_palabras(word):
    tag = nltk.pos_tag([word])[0][1][0].upper()
    tag_dict = {"J": wordnet.ADJ,
                "N": wordnet.NOUN,
                "V": wordnet.VERB,
                "R": wordnet.ADV}
    return tag_dict.get(tag, wordnet.NOUN)

def lemmatizar(texto):
    texto_lemmatizado = [lematizar_herramienta.lemmatize(w) for w in texto]
    return texto_lemmatizado

corpus = [
    "Python is an interpreted and high-level language, while CPlus is a compiled and low-level language .-",
    "JavaScript runs in web browsers, while Python is used in various applications, including data science and artificial intelligence.",
    "JavaScript is dynamically and weakly typed, while Rust is statically typed and ensures greater data security .-",
    "Python and JavaScript are interpreted languages, while Java, CPlus, and Rust require compilation before execution.",
    "JavaScript is widely used in web development, while Go is ideal for servers and cloud applications.",
    "Python is slower than CPlus and Rust due to its interpreted nature.",
    "JavaScript has a strong ecosystem with Node.js for backend development, while Python is widely used in data science .-",
    "JavaScript does not require compilation, while CPlus and Rust require code compilation before execution .-",
    "Python and JavaScript have large communities and an extensive number of available libraries.",
    "Python is ideal for beginners, while Rust and CPlus are more suitable for experienced programmers."
]

corpus_final = []

corpus_tok = corpus_tokenizado(corpus)
#print(corpus_tok)

corpus_limpio = quitar_stopwords(corpus_tok)
#print(corpus_limpio)

corpus_lemmatizado = lemmatizar(corpus_limpio)
#print(corpus_lemmatizado)



for oracion in corpus:
    tokens = word_tokenize(oracion)
    limpios = quitar_stopwords(tokens)
    lemas = [lematizar_herramienta.lemmatize(w, clasificacion_palabras(w)) for w in limpios]
    frase_lista = " ".join(lemas)
    corpus_final.append(frase_lista)


X = vectorizar_herramienta.fit_transform(corpus_final)

print("\nCorpus final:")
print(corpus_final)

print("Matriz TF-IDF:")
print(X.toarray())


print("\nVocabulario:")
print(vectorizar_herramienta.get_feature_names_out())


palabras_para_graficar = []
for frase in corpus_final:
    palabras_para_graficar.extend(frase.split())


frecuencia = FreqDist(palabras_para_graficar)
plt.figure(figsize=(10, 5)) 
frecuencia.plot(6,title="Top 6 Palabras mas usadas")
plt.show()

mas_repetida = frecuencia.max()
menos_repetida = frecuencia.most_common()[-1][0]
print(f"palabra mas repetida: '{mas_repetida}' con {frecuencia[mas_repetida]} veces")
print(f"palabra menos repetida: '{menos_repetida}' con {frecuencia[menos_repetida]} veces")

for i, oracion in enumerate(corpus_final):
    palabras = oracion.split()
    frec_interna = FreqDist(palabras)
    repetidas = [word for word, count in frec_interna.items() if count > 1]
    
    if repetidas:
        print(f"Oración {i+1}: Palabras que se repiten: {repetidas}")
    else:
        print(f"Oración {i+1}: No hay palabras repetidas internamente.")
