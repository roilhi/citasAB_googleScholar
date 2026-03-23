import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from collections import defaultdict
import time
import io
import re

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Scholar Citation Classifier",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display:ital@0;1&family=DM+Mono:wght@300;400;500&display=swap');

:root {
    --bg:        #0e1117;
    --surface:   #1a1f2e;
    --surface2:  #232940;
    --accent:    #6c8ebf;
    --accent2:   #e8a838;
    --typeA:     #4caf8a;
    --typeB:     #e8a838;
    --text:      #e8eaf0;
    --muted:     #8891a8;
    --border:    #2e3650;
}

html, body, [data-testid="stAppViewContainer"] {
    background: var(--bg) !important;
    color: var(--text) !important;
    font-family: 'DM Mono', monospace;
}

[data-testid="stSidebar"] {
    background: var(--surface) !important;
    border-right: 1px solid var(--border);
}

h1, h2, h3 {
    font-family: 'DM Serif Display', serif !important;
    color: var(--text) !important;
}

.stButton > button {
    background: var(--accent) !important;
    color: #fff !important;
    border: none !important;
    border-radius: 6px !important;
    font-family: 'DM Mono', monospace !important;
    font-size: 0.85rem !important;
    font-weight: 500 !important;
    padding: 0.5rem 1.4rem !important;
    transition: opacity 0.2s;
}
.stButton > button:hover { opacity: 0.85; }

.stTextInput > div > div > input,
.stSelectbox > div > div,
.stTextArea textarea {
    background: var(--surface2) !important;
    color: var(--text) !important;
    border: 1px solid var(--border) !important;
    border-radius: 6px !important;
    font-family: 'DM Mono', monospace !important;
    font-size: 0.85rem !important;
}

.metric-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 1.4rem 1.6rem;
    text-align: center;
}
.metric-card .val {
    font-family: 'DM Serif Display', serif;
    font-size: 2.6rem;
    line-height: 1;
    margin-bottom: 0.3rem;
}
.metric-card .lbl {
    font-size: 0.72rem;
    color: var(--muted);
    letter-spacing: 0.08em;
    text-transform: uppercase;
}
.typeA { color: var(--typeA); }
.typeB { color: var(--typeB); }
.typeN { color: var(--accent); }

.badge {
    display: inline-block;
    padding: 0.18rem 0.55rem;
    border-radius: 4px;
    font-size: 0.7rem;
    font-weight: 600;
    letter-spacing: 0.05em;
}
.badge-A { background: rgba(76,175,138,0.15); color: var(--typeA); border: 1px solid var(--typeA); }
.badge-B { background: rgba(232,168,56,0.15); color: var(--typeB); border: 1px solid var(--typeB); }

.author-tag {
    display: inline-block;
    background: var(--surface2);
    border: 1px solid var(--border);
    border-radius: 20px;
    padding: 0.2rem 0.7rem;
    font-size: 0.72rem;
    color: var(--muted);
    margin: 0.15rem;
}

.stProgress > div > div > div {
    background: var(--accent) !important;
}

[data-testid="stDataFrame"] {
    border: 1px solid var(--border);
    border-radius: 8px;
    overflow: hidden;
}

.section-title {
    font-family: 'DM Serif Display', serif;
    font-size: 1.35rem;
    color: var(--text);
    margin: 1.8rem 0 0.8rem 0;
    padding-bottom: 0.4rem;
    border-bottom: 1px solid var(--border);
}

.info-box {
    background: var(--surface);
    border-left: 3px solid var(--accent);
    border-radius: 0 8px 8px 0;
    padding: 0.9rem 1.1rem;
    font-size: 0.8rem;
    color: var(--muted);
    margin: 0.8rem 0;
}

div[data-testid="stAlert"] {
    border-radius: 8px !important;
}
</style>
""", unsafe_allow_html=True)


# ── Scholarly import with error handling ─────────────────────────────────────
try:
    from scholarly import scholarly, ProxyGenerator
    SCHOLARLY_AVAILABLE = True
except ImportError:
    SCHOLARLY_AVAILABLE = False


# ── Helper functions ──────────────────────────────────────────────────────────

def normalize_name(name: str) -> str:
    """Lowercase, strip accents roughly, collapse whitespace."""
    name = name.lower().strip()
    replacements = {'á':'a','é':'e','í':'i','ó':'o','ú':'u','ü':'u','ñ':'n'}
    for k, v in replacements.items():
        name = name.replace(k, v)
    return re.sub(r'\s+', ' ', name)


def names_overlap(name_a: str, name_b: str) -> bool:
    """True if two author name strings likely refer to the same person."""
    a = normalize_name(name_a)
    b = normalize_name(name_b)
    if a == b:
        return True
    parts_a = set(a.split())
    parts_b = set(b.split())
    # Last name match + at least one initial or first name match
    if parts_a & parts_b:
        return len(parts_a & parts_b) >= min(len(parts_a), len(parts_b))
    return False


def fetch_author_by_name(query: str):
    """Search Scholar by name, return first result filled."""
    search_results = scholarly.search_author(query)
    author = next(search_results)
    return scholarly.fill(author)


def fetch_author_by_id(scholar_id: str):
    """Fetch author by Scholar user ID."""
    author = scholarly.search_author_id(scholar_id)
    return scholarly.fill(author)


def extract_id_from_url(url: str) -> str | None:
    """Extract user= param from a Scholar profile URL."""
    match = re.search(r'user=([A-Za-z0-9_-]+)', url)
    return match.group(1) if match else None


def get_coauthor_names(author_data: dict, top_n: int = 30) -> set[str]:
    """
    Build the 'academic body' from coauthors listed on the profile
    plus the author's own name variants.
    """
    body = set()
    # Add author themselves
    body.add(normalize_name(author_data.get('name', '')))
    # Coauthors listed in the profile
    for coauth in author_data.get('coauthors', [])[:top_n]:
        body.add(normalize_name(coauth.get('name', '')))
    return body


def classify_citation(citing_authors: list[str], academic_body: set[str]) -> str:
    """
    Cita B → at least one citing author is in the academic body.
    Cita A → all citing authors are external.
    """
    for name in citing_authors:
        norm = normalize_name(name)
        for member in academic_body:
            if names_overlap(norm, member):
                return 'B'
    return 'A'


def process_author(author_data: dict, max_articles: int, progress_cb=None) -> dict:
    """
    Iterate over publications, fetch citations, classify each.
    Returns structured results dict.
    """
    academic_body = get_coauthor_names(author_data)
    publications = author_data.get('publications', [])[:max_articles]

    results = []
    total_A = 0
    total_B = 0

    for idx, pub in enumerate(publications):
        if progress_cb:
            progress_cb(idx, len(publications), pub.get('bib', {}).get('title', '...'))

        # Fill publication details
        try:
            pub_filled = scholarly.fill(pub)
        except Exception:
            pub_filled = pub

        bib = pub_filled.get('bib', {})
        title = bib.get('title', 'Sin título')
        year = bib.get('pub_year', '—')
        num_citations = pub_filled.get('num_citations', 0)

        cites_A = 0
        cites_B = 0
        citation_details = []

        # Iterate citing articles
        try:
            for cite in scholarly.citedby(pub_filled):
                cite_bib = cite.get('bib', {})
                cite_title = cite_bib.get('title', 'N/A')
                cite_authors_raw = cite_bib.get('author', '')
                # Author string may be "Last, F. and Last2, F2."
                citing_authors = [a.strip() for a in re.split(r'\band\b|,\s*(?=[A-Z])', cite_authors_raw) if a.strip()]
                ctype = classify_citation(citing_authors, academic_body)
                if ctype == 'A':
                    cites_A += 1
                else:
                    cites_B += 1
                citation_details.append({
                    'Artículo citante': cite_title,
                    'Autores citantes': cite_authors_raw,
                    'Tipo': ctype,
                })
                time.sleep(0.3)  # polite delay
        except Exception:
            pass  # citedby not always available

        total_A += cites_A
        total_B += cites_B

        results.append({
            'Título': title,
            'Año': year,
            'Total citas': num_citations,
            'Citas A (externas)': cites_A,
            'Citas B (internas)': cites_B,
            '_details': citation_details,
        })

    return {
        'author_name': author_data.get('name', 'Desconocido'),
        'affiliation': author_data.get('affiliation', '—'),
        'h_index': author_data.get('hindex', '—'),
        'total_citations': author_data.get('citedby', 0),
        'academic_body': sorted(academic_body),
        'total_A': total_A,
        'total_B': total_B,
        'articles': results,
    }


def build_excel(results: dict) -> bytes:
    """Build a multi-sheet Excel file from results."""
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine='openpyxl') as writer:
        # Sheet 1 – Summary
        summary_df = pd.DataFrame([{
            'Autor': results['author_name'],
            'Afiliación': results['affiliation'],
            'H-index': results['h_index'],
            'Total citas registradas': results['total_citations'],
            'Citas tipo A (externas)': results['total_A'],
            'Citas tipo B (internas)': results['total_B'],
            '% Citas A': f"{results['total_A']/(results['total_A']+results['total_B'])*100:.1f}%" if (results['total_A']+results['total_B']) > 0 else '—',
        }])
        summary_df.to_excel(writer, sheet_name='Resumen', index=False)

        # Sheet 2 – Per-article
        articles_df = pd.DataFrame([
            {k: v for k, v in art.items() if k != '_details'}
            for art in results['articles']
        ])
        if not articles_df.empty:
            articles_df.to_excel(writer, sheet_name='Artículos', index=False)

        # Sheet 3 – Academic body
        body_df = pd.DataFrame({'Miembro del cuerpo académico': results['academic_body']})
        body_df.to_excel(writer, sheet_name='Cuerpo Académico', index=False)

        # Sheet 4 – Citation details
        all_details = []
        for art in results['articles']:
            for d in art.get('_details', []):
                all_details.append({'Artículo origen': art['Título'], **d})
        if all_details:
            pd.DataFrame(all_details).to_excel(writer, sheet_name='Detalle Citas', index=False)

    return output.getvalue()


# ── DEMO MODE (when scholarly not installed) ──────────────────────────────────

DEMO_RESULTS = {
    'author_name': 'Dr. María González Pérez',
    'affiliation': 'Universidad Nacional Autónoma de México',
    'h_index': 12,
    'total_citations': 847,
    'academic_body': ['maría gonzález pérez', 'juan carlos lópez', 'patricia herrera soto',
                      'roberto díaz méndez', 'ana luisa moreno'],
    'total_A': 61,
    'total_B': 23,
    'articles': [
        {'Título': 'Deep Learning Approaches for Climate Prediction', 'Año': 2022,
         'Total citas': 34, 'Citas A (externas)': 28, 'Citas B (internas)': 6,
         '_details': [
             {'Artículo citante': 'Neural networks in meteorology', 'Autores citantes': 'Smith, J. and Chen, L.', 'Tipo': 'A'},
             {'Artículo citante': 'Aplicaciones de IA en clima', 'Autores citantes': 'juan carlos lópez', 'Tipo': 'B'},
         ]},
        {'Título': 'Transfer Learning for Environmental Monitoring', 'Año': 2021,
         'Total citas': 21, 'Citas A (externas)': 17, 'Citas B (internas)': 4,
         '_details': []},
        {'Título': 'Comparative Analysis of Satellite Imagery Techniques', 'Año': 2020,
         'Total citas': 18, 'Citas A (externas)': 11, 'Citas B (internas)': 7,
         '_details': []},
        {'Título': 'Unsupervised Clustering of Geospatial Data', 'Año': 2019,
         'Total citas': 10, 'Citas A (externas)': 5, 'Citas B (internas)': 5,
         '_details': []},
    ],
}


# ── SIDEBAR ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## 📚 Scholar Citation Classifier")
    st.markdown('<div class="info-box">Clasifica las citas de un perfil de Google Scholar en <b>Tipo A</b> (investigadores externos) y <b>Tipo B</b> (autocitas o cuerpo académico).</div>', unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### Buscar perfil")

    search_method = st.selectbox("Método de búsqueda", ["Por nombre del autor", "Por URL / ID de Google Scholar"])

    if search_method == "Por nombre del autor":
        author_query = st.text_input("Nombre del autor", placeholder="Ej. Juan García López")
        scholar_url = ""
    else:
        scholar_url = st.text_input("URL o ID del perfil", placeholder="Ej. https://scholar.google.com/citations?user=XXXXXXX  o solo el ID")
        author_query = ""

    st.markdown("---")
    st.markdown("### Opciones de análisis")
    max_articles = st.slider("Máximo de artículos a analizar", 1, 50, 10)

    demo_mode = st.checkbox("🧪 Modo demo (sin conexión a Scholar)", value=not SCHOLARLY_AVAILABLE,
                            disabled=not SCHOLARLY_AVAILABLE)
    if not SCHOLARLY_AVAILABLE:
        st.caption("⚠️ `scholarly` no está instalado. Ejecuta:  \n`pip install scholarly`")

    use_proxy = False
    if SCHOLARLY_AVAILABLE and not demo_mode:
        use_proxy = st.checkbox("Usar proxy (recomendado para evitar bloqueos)")

    run_btn = st.button("▶ Analizar perfil", use_container_width=True)

    st.markdown("---")
    st.markdown('<div style="font-size:0.68rem;color:var(--muted);">El cuerpo académico se detecta automáticamente a partir de los coautores frecuentes del perfil en Google Scholar.</div>', unsafe_allow_html=True)


# ── MAIN AREA ─────────────────────────────────────────────────────────────────

st.markdown("# Clasificador de Citas Académicas")
st.markdown('<div class="info-box">🅐 <b>Cita tipo A</b> — Investigadores <em>externos</em> al cuerpo académico &nbsp;|&nbsp; 🅑 <b>Cita tipo B</b> — Autocitas o citas de miembros del cuerpo académico</div>', unsafe_allow_html=True)

if 'results' not in st.session_state:
    st.session_state.results = None

# ── Run analysis ──────────────────────────────────────────────────────────────
if run_btn:
    st.session_state.results = None

    if demo_mode:
        with st.spinner("Cargando datos de demostración..."):
            time.sleep(1.2)
        st.session_state.results = DEMO_RESULTS
        st.info("Mostrando datos de **demostración**. Instala `scholarly` y desactiva el modo demo para analizar perfiles reales.")

    elif not SCHOLARLY_AVAILABLE:
        st.error("La librería `scholarly` no está disponible. Instálala con `pip install scholarly`.")

    else:
        # Configure proxy if requested
        if use_proxy:
            try:
                pg = ProxyGenerator()
                pg.FreeProxies()
                scholarly.use_proxy(pg)
                st.success("Proxy configurado.")
            except Exception as e:
                st.warning(f"No se pudo configurar proxy: {e}")

        try:
            with st.status("Buscando perfil en Google Scholar...", expanded=True) as status:
                st.write("🔍 Conectando con Google Scholar...")

                if search_method == "Por nombre del autor":
                    if not author_query.strip():
                        st.error("Ingresa el nombre del autor.")
                        st.stop()
                    author_data = fetch_author_by_name(author_query)
                else:
                    raw = scholar_url.strip()
                    scholar_id = extract_id_from_url(raw) or raw
                    if not scholar_id:
                        st.error("URL o ID inválido.")
                        st.stop()
                    author_data = fetch_author_by_id(scholar_id)

                st.write(f"✅ Perfil encontrado: **{author_data.get('name')}**")
                st.write(f"📊 Procesando hasta {max_articles} artículos y sus citas...")

                progress_bar = st.progress(0)
                progress_text = st.empty()

                def update_progress(idx, total, title):
                    pct = int((idx / total) * 100)
                    progress_bar.progress(pct)
                    progress_text.caption(f"Artículo {idx+1}/{total}: {title[:70]}...")

                results = process_author(author_data, max_articles, progress_cb=update_progress)
                progress_bar.progress(100)
                status.update(label="✅ Análisis completo", state="complete")

            st.session_state.results = results

        except StopIteration:
            st.error("No se encontró ningún autor con ese nombre. Intenta con el ID de Scholar directamente.")
        except Exception as e:
            st.error(f"Error al consultar Google Scholar: {e}")
            st.caption("Google Scholar puede estar bloqueando el acceso. Prueba activar el proxy o espera unos minutos.")


# ── Display results ───────────────────────────────────────────────────────────
if st.session_state.results:
    res = st.session_state.results
    total_classified = res['total_A'] + res['total_B']
    pct_A = res['total_A'] / total_classified * 100 if total_classified else 0
    pct_B = res['total_B'] / total_classified * 100 if total_classified else 0

    # Author header
    st.markdown(f"### {res['author_name']}")
    st.caption(f"🏛 {res['affiliation']}  ·  h-index: {res['h_index']}  ·  Citas totales en Scholar: {res['total_citations']:,}")

    # ── KPI cards ────────────────────────────────────────────────────────────
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f'<div class="metric-card"><div class="val typeA">{res["total_A"]}</div><div class="lbl">Citas Tipo A · Externas</div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown(f'<div class="metric-card"><div class="val typeB">{res["total_B"]}</div><div class="lbl">Citas Tipo B · Internas</div></div>', unsafe_allow_html=True)
    with c3:
        st.markdown(f'<div class="metric-card"><div class="val typeN">{pct_A:.1f}%</div><div class="lbl">Proporción citas A</div></div>', unsafe_allow_html=True)
    with c4:
        st.markdown(f'<div class="metric-card"><div class="val" style="color:var(--muted)">{len(res["articles"])}</div><div class="lbl">Artículos analizados</div></div>', unsafe_allow_html=True)

    # ── Charts ───────────────────────────────────────────────────────────────
    st.markdown('<div class="section-title">Visualizaciones</div>', unsafe_allow_html=True)

    col_pie, col_bar = st.columns([1, 2])

    with col_pie:
        fig_pie = go.Figure(go.Pie(
            labels=['Tipo A (Externas)', 'Tipo B (Internas)'],
            values=[res['total_A'], res['total_B']],
            hole=0.55,
            marker=dict(colors=['#4caf8a', '#e8a838'],
                        line=dict(color='#0e1117', width=2)),
            textfont=dict(family='DM Mono', size=12),
        ))
        fig_pie.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font=dict(color='#e8eaf0', family='DM Mono'),
            legend=dict(bgcolor='rgba(0,0,0,0)', font=dict(size=11)),
            margin=dict(t=20, b=20, l=20, r=20),
            height=280,
        )
        st.plotly_chart(fig_pie, use_container_width=True)

    with col_bar:
        df_articles = pd.DataFrame([
            {k: v for k, v in art.items() if k != '_details'}
            for art in res['articles']
        ])
        if not df_articles.empty:
            titles_short = [t[:45] + '…' if len(t) > 45 else t for t in df_articles['Título']]
            fig_bar = go.Figure()
            fig_bar.add_trace(go.Bar(
                name='Citas A', y=titles_short, x=df_articles['Citas A (externas)'],
                orientation='h', marker_color='#4caf8a',
            ))
            fig_bar.add_trace(go.Bar(
                name='Citas B', y=titles_short, x=df_articles['Citas B (internas)'],
                orientation='h', marker_color='#e8a838',
            ))
            fig_bar.update_layout(
                barmode='stack',
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font=dict(color='#e8eaf0', family='DM Mono', size=10),
                legend=dict(bgcolor='rgba(0,0,0,0)'),
                xaxis=dict(gridcolor='#2e3650', title='Número de citas'),
                yaxis=dict(gridcolor='rgba(0,0,0,0)'),
                margin=dict(t=20, b=20, l=10, r=20),
                height=280,
            )
            st.plotly_chart(fig_bar, use_container_width=True)

    # ── Article table ────────────────────────────────────────────────────────
    st.markdown('<div class="section-title">Artículos y clasificación de citas</div>', unsafe_allow_html=True)

    if not df_articles.empty:
        st.dataframe(
            df_articles.drop(columns=['Total citas'], errors='ignore'),
            use_container_width=True,
            height=320,
            column_config={
                'Título': st.column_config.TextColumn('Título', width='large'),
                'Año': st.column_config.TextColumn('Año', width='small'),
                'Citas A (externas)': st.column_config.ProgressColumn(
                    'Citas A', min_value=0, max_value=int(df_articles['Citas A (externas)'].max() or 1), format='%d'),
                'Citas B (internas)': st.column_config.ProgressColumn(
                    'Citas B', min_value=0, max_value=int(df_articles['Citas B (internas)'].max() or 1), format='%d'),
            }
        )

    # ── Citation detail expander ─────────────────────────────────────────────
    all_details = []
    for art in res['articles']:
        for d in art.get('_details', []):
            all_details.append({'Artículo origen': art['Título'], **d})

    if all_details:
        with st.expander(f"🔍 Ver detalle de citas individuales ({len(all_details)} registros)"):
            df_det = pd.DataFrame(all_details)
            st.dataframe(df_det, use_container_width=True, height=300,
                         column_config={
                             'Tipo': st.column_config.TextColumn('Tipo', width='small'),
                         })

    # ── Academic body ────────────────────────────────────────────────────────
    with st.expander(f"👥 Cuerpo académico detectado ({len(res['academic_body'])} miembros)"):
        tags_html = ' '.join(f'<span class="author-tag">{m}</span>' for m in res['academic_body'])
        st.markdown(tags_html, unsafe_allow_html=True)
        st.caption("Detectado automáticamente a partir de los coautores del perfil de Google Scholar.")

    # ── Export ───────────────────────────────────────────────────────────────
    st.markdown('<div class="section-title">Exportar resultados</div>', unsafe_allow_html=True)
    col_dl1, col_dl2, _ = st.columns([1, 1, 2])

    with col_dl1:
        excel_bytes = build_excel(res)
        st.download_button(
            label="⬇ Descargar Excel",
            data=excel_bytes,
            file_name=f"citas_{res['author_name'].replace(' ', '_')}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True,
        )

    with col_dl2:
        csv_data = pd.DataFrame([
            {k: v for k, v in art.items() if k != '_details'}
            for art in res['articles']
        ]).to_csv(index=False).encode('utf-8')
        st.download_button(
            label="⬇ Descargar CSV",
            data=csv_data,
            file_name=f"citas_{res['author_name'].replace(' ', '_')}.csv",
            mime="text/csv",
            use_container_width=True,
        )

else:
    # Empty state
    st.markdown("""
    <div style="text-align:center;padding:4rem 2rem;color:#8891a8;">
        <div style="font-size:3rem;margin-bottom:1rem;">📖</div>
        <div style="font-family:'DM Serif Display',serif;font-size:1.4rem;color:#e8eaf0;margin-bottom:0.5rem;">
            Ingresa un perfil para comenzar
        </div>
        <div style="font-size:0.82rem;max-width:420px;margin:auto;">
            Usa el panel izquierdo para buscar por nombre o URL de Google Scholar. 
            Activa el <b>Modo demo</b> para explorar la app sin conexión.
        </div>
    </div>
    """, unsafe_allow_html=True)
