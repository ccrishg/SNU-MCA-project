# Milestone 1 — Cuestionario previo al paper (2 páginas ACM, doble columna)

**Objetivo de este fichero:** responder todo lo de abajo con tus palabras (sin formato, sin pulir).
Con estas respuestas se puede escribir directamente la propuesta de 2 páginas en el template
`acm-conference-proceedings-primary-article-template` (sigconf).

**Entrega:** Nov 7, domingo, 23:59:59 → quedan ~3 días.

**Cómo responder:**
- Escribe debajo de cada pregunta, en la línea `R:`.
- Las marcadas con ★ son **bloqueantes**: sin ellas no se puede escribir el paper. Responde esas primero.
- Las marcadas con ◦ mejoran la calidad pero se pueden inferir o dejar como "a decidir".
- Si no sabes algo, escribe `NO SÉ` o `DECIDE TÚ` — es una respuesta válida y útil.
- No te autocensures por longitud: cuanto más detalle, menos invención habrá después.

La columna `[→ sección]` indica en qué parte del paper acaba cada respuesta.

---

## 0. Logística y restricciones

★ 0.1 ¿Trabajas solo o en pareja? Nombre(s) completo(s), afiliación (universidad, departamento), ciudad, país y email(s) para el bloque de autores. [→ cabecera]
R:

★ 0.2 ¿Qué asignatura es exactamente (nombre completo de "MCA") y qué temas ha cubierto hasta ahora? El enunciado dice "related to our course", así que necesito saber con qué tema del curso debe conectar el proyecto. [→ Introducción, justificación del encaje]
R:

★ 0.3 ¿Qué smartphone(s) tienes disponible(s)? Modelo exacto, sistema operativo y versión, RAM, y si tiene NPU/DSP/GPU relevante (ej. Pixel con Tensor, iPhone con Neural Engine, Snapdragon con Hexagon). Esto define qué se puede medir de latencia. [→ Diseño, Evaluación]
R:

◦ 0.4 ¿Necesitas algún dispositivo extra además del móvil (smartwatch, placa con sensores, cámara externa, micro, Raspberry Pi)? Si sí, ¿cuál y para qué? (hay que pedirlo al profesor, mejor saberlo ya). [→ Diseño; acción externa]
R:

★ 0.5 ¿En qué ecosistema sabes/puedes desarrollar? Marca lo que aplique y di tu nivel real (ninguno / he tocado algo / cómodo):
- Android nativo (Kotlin/Java + Android Studio)
- iOS (Swift + Xcode, requiere Mac — tienes Mac)
- Flutter / React Native
- Python + alguna app web empaquetada
R:

★ 0.6 ¿Cuántas horas realistas puedes dedicar por semana hasta el final del proyecto? ¿Y hay otros milestones con fechas que ya conozcas (demo, paper final, presentación)? [→ Plan de trabajo / timeline]
R:

◦ 0.7 ¿Hay restricciones del profesor que no aparezcan en las slides (framework obligatorio, dataset obligatorio, prohibición de usar modelos preentrenados, etc.)? [→ transversal]
R:

---

## 1. Tema y propuesta de valor

★ 1.1 ¿Tienes ya una idea de app en mente? Descríbela en 3-5 frases, aunque esté verde. Si tienes varias, lista todas y di cuál te atrae más. [→ Abstract, Introducción]
R:

★ 1.2 Si NO tienes idea: ¿qué sensores te resultan más atractivos para trabajar? (acelerómetro/giroscopio, GPS, micrófono, cámara, luz ambiental, barómetro, Bluetooth/WiFi scan, pasos/salud). ¿Y qué dominio te interesa más: salud/fitness, movilidad y transporte, sostenibilidad/medio ambiente, accesibilidad, seguridad, audio/música, agricultura, educación? [→ Introducción]
R:

★ 1.3 ¿Cuál es la tarea de ML concreta, en una frase del tipo "dado X, predecir Y"? Ejemplo: "dadas 2 s de acelerómetro a 50 Hz, clasificar la actividad entre {andar, correr, subir escaleras, quieto}". [→ Introducción, Diseño]
R:

★ 1.4 ¿Quién es el usuario y qué decisión o acción toma con la salida del modelo? Es decir: ¿para qué sirve de verdad la app? [→ Motivación]
R:

★ 1.5 ¿Por qué esto tiene que ejecutarse **en el dispositivo** y no en un servidor? (privacidad, offline, latencia, coste de red, batería). Esta respuesta es el corazón de la motivación del paper — sé concreto, no genérico. [→ Motivación]
R:

◦ 1.6 ¿Qué es lo mínimo que tiene que funcionar para que consideres el proyecto un éxito? ¿Y qué sería el "estaría genial pero no es imprescindible"? [→ Resultados esperados, Alcance]
R:

◦ 1.7 ¿Hay apps comerciales que ya hagan algo parecido? Nómbralas y di en qué se queda corta tu versión o en qué se diferencia. [→ Motivación, Trabajo relacionado]
R:

---

## 2. Motivación (para la sección "Motivation")

★ 2.1 ¿Qué problema real existe hoy sin tu app? ¿A cuánta gente afecta y con qué consecuencia? Si tienes algún dato o estadística (aunque sea aproximada y haya que buscarle fuente después), dilo. [→ Motivación]
R:

◦ 2.2 ¿Por qué ahora es posible/interesante hacerlo? (sensores más baratos, TFLite/Core ML maduros, NPUs en móviles de gama media, modelos pequeños que antes no existían). [→ Motivación]
R:

★ 2.3 ¿Por qué importa la **optimización del modelo** en tu caso concreto? ¿El cuello de botella es tamaño del binario, latencia por inferencia, batería, o ejecutar en tiempo real a X Hz? Da el número objetivo si lo tienes (ej. "< 50 ms por inferencia", "< 5 MB de modelo", "inferencia continua 1 h sin vaciar la batería"). [→ Motivación, Evaluación]
R:

◦ 2.4 ¿Hay un ángulo de privacidad, accesibilidad o impacto social que quieras destacar? [→ Motivación]
R:

---

## 3. Revisión de literatura (sección "Related Work")

★ 3.1 ¿Te ha dado el profesor papers de lectura obligatoria o recomendada en el curso? Lista los que recuerdes o pásame el enlace del material del curso — citar material del curso suele puntuar bien. [→ Trabajo relacionado, Referencias]
R:

★ 3.2 ¿Has leído ya algún paper relacionado con tu tema? Título, autores o aunque sea una descripción vaga, y qué te quedó de él. [→ Trabajo relacionado]
R:

◦ 3.3 ¿Prefieres que la literatura se organice en (a) trabajos sobre tu tarea/dominio + (b) trabajos sobre compresión de modelos para móvil, o tienes otra estructura en mente? [→ Trabajo relacionado]
R:

◦ 3.4 ¿Cuántas referencias esperas/quieres? ¿Hay un mínimo pedido en clase? (las referencias no cuentan para el límite de 2 páginas, así que puedes ser generoso). [→ Referencias]
R:

◦ 3.5 ¿Tienes acceso a ACM DL / IEEE Xplore vía la universidad, o nos limitamos a lo que esté en abierto (arXiv, Scholar)? [→ logística de búsqueda]
R:

---

## 4. Datos: sensado y recolección

★ 4.1 ¿De dónde salen los datos de entrenamiento: dataset público existente, datos que recoges tú con el móvil, o mezcla de ambos? [→ Diseño, Retos]
R:

★ 4.2 Si usas dataset público: ¿cuál? (nombre, tamaño, licencia si la sabes). Si no sabes ninguno, dilo y te propongo candidatos para tu tarea. [→ Diseño, Referencias]
R:

★ 4.3 Si recoges datos tú: ¿qué sensor(es), a qué frecuencia de muestreo, cuánto tiempo por muestra, cuántas muestras por clase, y quién genera los datos (solo tú, amigos, familia)? [→ Diseño, Retos]
R:

★ 4.4 ¿Cuáles son exactamente las clases o el rango de salida? Lista las etiquetas una por una. Si es regresión, di unidades y rango esperado. [→ Diseño, Evaluación]
R:

★ 4.5 ¿Cómo se etiquetan los datos? (el usuario marca antes de grabar, etiquetado manual después, etiquetas que ya vienen en el dataset). [→ Diseño, Retos]
R:

◦ 4.6 ¿Qué preprocesado crees que necesitas? (ventaneo con solapamiento, normalización, FFT/espectrograma, resize de imagen, filtrado de ruido, eliminación de gravedad en el acelerómetro). Si no lo sabes, dilo. [→ Diseño]
R:

◦ 4.7 ¿Hay un problema de desbalanceo de clases o de variabilidad entre usuarios/dispositivos que ya anticipes? [→ Retos]
R:

◦ 4.8 ¿Datos personales de terceros? ¿Hace falta consentimiento, anonimización o permiso ético? ¿Cómo se almacenan (solo local, nube)? [→ Retos, Motivación-privacidad]
R:

---

## 5. Modelo de ML

★ 5.1 ¿Tienes ya un tipo de modelo en mente? (CNN pequeña, 1D-CNN, LSTM/GRU, MobileNetV2/V3 con transfer learning, random forest, MLP, transformer tiny). Si no, di tu nivel de ML y decido yo una opción defendible. [→ Diseño]
R:

★ 5.2 ¿Entrenas desde cero o haces fine-tuning de un modelo preentrenado? ¿Por qué? [→ Diseño]
R:

★ 5.3 ¿Dónde entrenas? (portátil con/sin GPU, Google Colab, servidor de la universidad). ¿Qué framework: TensorFlow/Keras, PyTorch, scikit-learn? [→ Diseño, Implementación]
R:

★ 5.4 ¿Cómo llevas el modelo al móvil? (TensorFlow Lite / LiteRT, Core ML, ONNX Runtime Mobile, PyTorch Mobile / ExecuTorch, MediaPipe). Si no lo sabes, dime solo el SO objetivo y lo elijo. [→ Diseño, Implementación]
R:

◦ 5.5 ¿Inferencia en CPU, GPU o NPU/delegado (NNAPI, Core ML delegate, GPU delegate)? ¿Vas a comparar entre ellos o fijas uno? [→ Diseño, Evaluación]
R:

◦ 5.6 ¿La inferencia es puntual (el usuario pulsa un botón) o continua en streaming (cada X ms)? Esto cambia por completo el discurso de latencia y batería. [→ Diseño, Evaluación]
R:

◦ 5.7 ¿Alguna restricción de tamaño del modelo o de memoria que te hayas fijado? [→ Evaluación]
R:

---

## 6. Optimización del modelo (pruning vs. quantization) — obligatorio en el enunciado

★ 6.1 ¿Eliges **pruning** o **quantization**? Si no lo tienes claro, dime tus prioridades (menos tamaño / menos latencia / menos esfuerzo de implementación / más interesante de contar) y lo justifico. [→ Diseño, Motivación]
R:

★ 6.2 Si eliges cuantización: ¿post-training (dinámica, full-integer INT8, float16) o quantization-aware training? ¿Tienes un dataset representativo para la calibración? [→ Diseño]
R:

★ 6.3 Si eliges pruning: ¿no estructurado (magnitud, por pesos) o estructurado (canales/filtros)? ¿Qué nivel de sparsity objetivo (50%, 80%, 90%)? Ojo: el pruning no estructurado reduce tamaño comprimido pero a menudo **no** la latencia real en móvil — ¿eres consciente de eso y te vale? [→ Diseño, Retos]
R:

◦ 6.4 ¿Quieres comparar varios niveles/configuraciones de optimización (ej. INT8 vs float16 vs baseline) o basta con "antes vs después"? [→ Evaluación]
R:

◦ 6.5 ¿Cuánta caída de accuracy estás dispuesto a aceptar a cambio de la mejora de tamaño/latencia? Da un número (ej. "hasta 2 puntos de F1"). Esto queda muy bien como criterio de éxito explícito en el paper. [→ Resultados esperados]
R:

---

## 7. App móvil y prototipo

★ 7.1 ¿Cuáles son las pantallas de la app? Descríbelas una por una, aunque sea en plan "pantalla 1: botón de grabar y gráfica en vivo". [→ Diseño, Figura 1]
R:

★ 7.2 ¿Qué hace el usuario, paso a paso, en una sesión típica de uso? [→ Diseño]
R:

★ 7.3 ¿Qué partes corren en el dispositivo y qué partes (si alguna) fuera? ¿Necesita red en algún momento? [→ Diseño, arquitectura]
R:

◦ 7.4 ¿Guarda histórico la app? (base de datos local, exportar CSV, nada). [→ Diseño]
R:

◦ 7.5 ¿Qué incluye el prototipo de este milestone frente a la versión final? Es decir: ¿qué estará hecho y qué no? [→ Expected outcomes, Plan]
R:

◦ 7.6 ¿Tienes ya algo de código escrito o partimos de cero? [→ Plan]
R:

---

## 8. Visualización de resultados — obligatorio en el enunciado

★ 8.1 ¿Qué se visualiza **dentro de la app**? (serie temporal del sensor en vivo, barras de probabilidad por clase, etiqueta predicha grande, matriz de confusión, mapa, histórico por horas/días). [→ Diseño, Figura]
R:

◦ 8.2 ¿Quieres mostrar también en la app la comparativa antes/después de la optimización (ej. una pantalla de "benchmark" con ms y accuracy de cada modelo)? Queda muy bien para la demo y cubre dos requisitos de golpe. [→ Diseño, Evaluación]
R:

◦ 8.3 ¿Qué librería de gráficas usarás si ya lo sabes? (MPAndroidChart, Vico, Swift Charts, fl_chart). [→ Implementación]
R:

◦ 8.4 ¿Qué figuras quieres que lleve el **paper**? Candidatas: diagrama de arquitectura del sistema, pipeline de datos, mockup de la UI, tabla de resultados esperados, timeline del proyecto. En 2 páginas caben ~1-2 figuras + 1 tabla, hay que elegir. [→ Figuras]
R:

---

## 9. Evaluación: accuracy y latencia antes/después — obligatorio en el enunciado

★ 9.1 ¿Qué métricas de calidad usas? (accuracy, F1 macro, precision/recall por clase, MAE/RMSE si es regresión, matriz de confusión). ¿Cuál es *la* métrica principal? [→ Evaluación]
R:

★ 9.2 ¿Cómo partes los datos? (train/val/test aleatorio, o split por sujeto / leave-one-subject-out, que es lo correcto si hay varias personas generando datos). [→ Evaluación, Retos]
R:

★ 9.3 ¿Cómo mides la latencia? Define el "antes" y el "después" exactamente: ¿solo tiempo de `invoke()` del intérprete, o end-to-end incluyendo captura del sensor y preprocesado? ¿Cuántas repeticiones y descartas las primeras (warm-up)? [→ Evaluación]
R:

★ 9.4 ¿Qué más mides además de accuracy y latencia? Sugeridas: tamaño del fichero del modelo (MB), pico de memoria, consumo de batería o energía, uso de CPU. Di qué puedes medir de verdad con tu dispositivo. [→ Evaluación]
R:

◦ 9.5 ¿Mides en uno o varios dispositivos? (comparar gama alta vs gama baja da un resultado interesante casi gratis). [→ Evaluación]
R:

◦ 9.6 Números que **esperas** obtener: accuracy baseline, accuracy optimizado, latencia baseline (ms), latencia optimizada (ms), tamaño baseline (MB), tamaño optimizado (MB). Pon estimaciones aunque sean a ojo — el paper es una propuesta, se escribe en futuro ("we expect..."). [→ Expected outcomes, Tabla 1]
R:

---

## 10. Retos potenciales (sección "Potential Challenges")

★ 10.1 ¿Qué es lo que más miedo te da que salga mal? Lista todo lo que se te ocurra, técnico y no técnico. [→ Retos]
R:

◦ 10.2 Para cada reto de 10.1: ¿tienes un plan B? (ej. "si recoger datos propios no da suficientes muestras → uso dataset público"). [→ Retos, mitigaciones]
R:

◦ 10.3 ¿Qué parte del stack no has usado nunca y por tanto es riesgo de aprendizaje? [→ Retos, Plan]
R:

◦ 10.4 ¿Riesgos de medición que ya anticipes? (throttling térmico del móvil, variabilidad entre ejecuciones, modo ahorro de batería falseando la latencia). [→ Retos, Evaluación]
R:

---

## 11. Plan de trabajo

★ 11.1 ¿Conoces las fechas de los siguientes milestones? Si las tienes, pásalas; si no, dime la fecha de fin de curso y reparto el plan. [→ Plan / timeline]
R:

◦ 11.2 Si trabajas en pareja: ¿cómo repartís el trabajo? (quién ML, quién app, quién paper). [→ Plan]
R:

◦ 11.3 ¿Quieres que el paper incluya una tabla o figura de timeline semanal? Ocupa espacio pero demuestra "concrete plan", que es literalmente lo que pide el enunciado. [→ Plan, Figura]
R:

---

## 12. Formato y preferencias de escritura

★ 12.1 ¿El paper va en inglés? (asumo que sí por el template y el enunciado). [→ transversal]
R:

★ 12.2 Título provisional del proyecto. Si no tienes, propongo 3 opciones. [→ Título]
R:

◦ 12.3 ¿Trabajas el LaTeX en Overleaf (el enlace de las slides) o prefieres los `.tex` en local en esta carpeta y tú los subes/compilas? [→ logística]
R:

◦ 12.4 ¿Keywords y CCS Concepts: te los propongo yo o tienes preferencia? (el template los pide). [→ cabecera]
R:

◦ 12.5 ¿Tono: más académico-formal o más directo e ingenieril? [→ estilo]
R:

◦ 12.6 ¿Hay rúbrica de evaluación del milestone? Si la tienes, pásala: escribo apuntando a ella. [→ transversal]
R:

---

## Si tienes poco tiempo: responde solo estas 12

Con estas doce se puede escribir un borrador completo de las 2 páginas; el resto se rellena con supuestos razonables que luego revisas.

1. 0.1 — autores y afiliación
2. 0.2 — nombre y temario de la asignatura
3. 0.3 — móvil disponible
4. 0.5 — en qué sabes desarrollar
5. 1.3 — la tarea de ML en una frase ("dado X, predecir Y")
6. 1.5 — por qué on-device y no servidor
7. 4.1 / 4.2 — de dónde salen los datos
8. 4.4 — las clases exactas
9. 5.4 — runtime de inferencia en móvil (o solo el SO objetivo)
10. 6.1 — pruning o quantization
11. 8.1 — qué se visualiza en la app
12. 10.1 — qué te da más miedo que falle

---

## Notas sueltas / cualquier cosa que no encaje arriba

R:
