# 📚 Scholar Citation Classifier

Clasifica las citas de cualquier perfil de Google Scholar en:

- **Cita tipo A** → investigadores *externos* al cuerpo académico del autor  
- **Cita tipo B** → autocitas o citas de coautores frecuentes (cuerpo académico)

---

## Instalación

```bash
pip install -r requirements.txt
```

## Ejecución

```bash
streamlit run app.py
```

---

## Funcionalidades

| Funcionalidad | Descripción |
|---|---|
| Búsqueda por nombre | Busca el perfil por nombre del autor |
| Búsqueda por URL/ID | Usa la URL de Scholar o el ID directo (`user=XXXX`) |
| Detección de cuerpo académico | Automática, basada en los **coautores frecuentes** del perfil |
| Clasificación A/B | Por cada artículo y cada cita individual |
| Gráficas | Pie chart global + barra apilada por artículo |
| Exportación | Excel (4 hojas) y CSV |
| Modo demo | Datos de ejemplo sin necesidad de conexión |
| Proxy opcional | Para evitar bloqueos de Google Scholar |

---

## Limitaciones importantes

1. **Google Scholar bloquea scraping agresivo** → activa el proxy si recibes errores.  
2. **`citedby` no siempre disponible** → algunos artículos no devuelven detalles de quién cita.  
3. **Nombre de autores citantes** → si el citante no tiene perfil público, solo se usa el nombre de texto libre del artículo.  
4. **Velocidad** → se incluye un delay de 0.3s por cita para ser respetuoso con Scholar. Perfiles con muchas citas pueden tardar varios minutos.

---

## Estructura del Excel exportado

| Hoja | Contenido |
|---|---|
| Resumen | KPIs globales del autor |
| Artículos | Conteo A/B por artículo |
| Cuerpo Académico | Lista de miembros detectados |
| Detalle Citas | Cada cita individual clasificada |
