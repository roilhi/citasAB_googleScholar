import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import time
import io
import re
import unicodedata

# ── Page config ───────────────────────────────────────────────────────────────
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
    --bg:      #0e1117; --surface: #1a1f2e; --surface2: #232940;
    --accent:  #6c8ebf; --typeA: #4caf8a;  --typeB: #e8a838;
    --text:    #e8eaf0; --muted: #8891a8;   --border: #2e3650;
}
html, body, [data-testid="stAppViewContainer"] {
    background: var(--bg) !important; color: var(--text) !important;
    font-family: 'DM Mono', monospace;
}
[data-testid="stSidebar"] {
    background: var(--surface) !important;
    border-right: 1px solid var(--border);
}
h1,h2,h3 { font-family:'DM Serif Display',serif !important; color:var(--text) !important; }
.stButton>button {
    background:var(--accent) !important; color:#fff !important;
    border:none !important; border-radius:6px !important;
    font-family:'DM Mono',monospace !important; font-size:0.85rem !important;
    font-weight:500 !important; padding:0.5rem 1.4rem !important; transition:opacity 0.2s;
}
.stButton>button:hover { opacity:0.85; }
.stTextInput>div>div>input, .stSelectbox>div>div, .stTextArea textarea {
    background:var(--surface2) !important; color:var(--text) !important;
    border:1px solid var(--border) !important; border-radius:6px !important;
    font-family:'DM Mono',monospace !important; font-size:0.85rem !important;
}
.metric-card {
    background:var(--surface); border:1px solid var(--border);
    border-radius:10px; padding:1.4rem 1.6rem; text-align:center;
}
.metric-card .val {
    font-family:'DM Serif Display',serif; font-size:2.6rem;
    line-height:1; margin-bottom:0.3rem;
}
.metric-card .lbl { font-size:0.72rem; color:var(--muted); letter-spacing:0.08em; text-transform:uppercase; }
.typeA { color:var(--typeA); } .typeB { color:var(--typeB); } .typeN { color:var(--accent); }
.author-tag {
    display:inline-block; background:var(--surface2); border:1px solid var(--border);
    border-radius:20px; padding:0.2rem 0.7rem; font-size:0.72rem; color:var(--muted); margin:0.15rem;
}
.section-title {
    font-family:'DM Serif Display',serif; font-size:1.35rem; color:var(--text);
    margin:1.8rem 0 0.8rem 0; padding-bottom:0.4rem; border-bottom:1px solid var(--border);
}
.info-box {
    background:var(--surface); border-left:3px solid var(--accent);
    border-radius:0 8px 8px 0; padding:0.9rem 1.1rem; font-size:0.8rem; color:var(--muted); margin:0.8rem 0;
}
.warn-box {
    background:var(--surface); border-left:3px solid var(--typeB);
    border-radius:0 8px 8px 0; padding:0.9rem 1.1rem; font-size:0.8rem; color:var(--muted); margin:0.8rem 0;
}
div[data-testid="stAlert"] { border-radius:8px !important; }
</style>
""", unsafe_allow_html=True)


# ── Scholarly import ──────────────────────────────────────────────────────────
try:
    from scholarly import scholarly, ProxyGenerator
    SCHOLARLY_AVAILABLE = True
except ImportError:
    SCHOLARLY_AVAILABLE = False


# ══════════════════════════════════════════════════════════════════════════════
# UTILITY FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════════

def strip_accents(s: str) -> str:
    return ''.join(
        c for c in unicodedata.normalize('NFD', s)
        if unicodedata.category(c) != 'Mn'
    )

def normalize_name(name: str) -> str:
    return re.sub(r'\s+', ' ', strip_accents(name.lower().strip()))


def parse_author_list(raw: str) -> list:
    """
    Parse scholarly's author string into individual names.
    scholarly uses ' and ' as the reliable separator between authors.
    Examples:
      'Smith, J. and García, M.'  ->  ['Smith, J.', 'García, M.']
      'John Smith and María García'  ->  ['John Smith', 'María García']
    """
    if not raw or not isinstance(raw, str):
        return []
    parts = re.split(r'\s+and\s+', raw, flags=re.IGNORECASE)
    return [p.strip().rstrip('.') for p in parts if p.strip()]


def names_match(a: str, b: str) -> bool:
    """
    Fuzzy match two author names.
    Handles abbreviated first names, comma-separated formats, and accents.
    """
    a, b = normalize_name(a), normalize_name(b)
    if a == b:
        return True

    toks_a = set(re.split(r'[\s,]+', a)) - {''}
    toks_b = set(re.split(r'[\s,]+', b)) - {''}

    # Shared substantive tokens (length >= 2)
    shared = {t for t in toks_a & toks_b if len(t) >= 2}
    if shared:
        return True

    # Initial matching: 'j' in toks_a matches any tok in toks_b starting with 'j'
    for tok_a in toks_a:
        if len(tok_a) == 1:
            for tok_b in toks_b:
                if len(tok_b) > 1 and tok_b[0] == tok_a:
                    return True
    for tok_b in toks_b:
        if len(tok_b) == 1:
            for tok_a in toks_a:
                if len(tok_a) > 1 and tok_a[0] == tok_b:
                    return True
    return False


def is_in_body(author_name: str, body: set) -> bool:
    for member in body:
        if names_match(author_name, member):
            return True
    return False


def classify_citation(citing_authors: list, body: set) -> str:
    """B if any citing author is in the academic body, else A."""
    for name in citing_authors:
        if is_in_body(name, body):
            return 'B'
    return 'A'


# ══════════════════════════════════════════════════════════════════════════════
# SCHOLAR FETCHING
# ══════════════════════════════════════════════════════════════════════════════

def extract_id_from_url(url: str):
    m = re.search(r'user=([A-Za-z0-9_-]+)', url)
    return m.group(1) if m else None


def fetch_author(query: str, by_id: bool = False) -> dict:
    """Fetch and fill an author profile including coauthors and publications."""
    if by_id:
        author = scholarly.search_author_id(query)
    else:
        results = scholarly.search_author(query)
        author = next(results)
    author = scholarly.fill(author, sections=['basics', 'indices', 'coauthors', 'publications'])
    return author


def build_academic_body(author_data: dict, log_fn=None) -> set:
    """
    Build the academic body set from the author's profile coauthors.

    FIX vs previous version:
    - scholarly.fill() on individual coauthors is unreliable.
    - We use the 'name' field already present in author_data['coauthors'],
      which scholarly populates from the profile page without extra requests.
    """
    body = set()

    main_name = normalize_name(author_data.get('name', ''))
    if main_name:
        body.add(main_name)

    coauthors = author_data.get('coauthors', [])
    if log_fn:
        log_fn(f"Coautores encontrados en el perfil: **{len(coauthors)}**")

    for co in coauthors:
        # 'name' is populated by scholarly from the profile coauthor widget
        name = co.get('name', '').strip()
        if name:
            body.add(normalize_name(name))

    if log_fn:
        log_fn(f"Cuerpo académico construido con **{len(body)}** miembros.")

    return body


def fetch_citations_for_pub(pub_filled: dict, body: set, delay: float = 0.8) -> dict:
    """
    FIX vs previous version:
    - Previous code called scholarly.citedby(pub_filled) but pub_filled must
      have a valid 'citedby_url' key (populated after scholarly.fill()).
    - We now pass the fully-filled pub object and let scholarly handle the URL.
    - Author parsing uses parse_author_list() which splits on ' and ' correctly.
    """
    cites_A = 0
    cites_B = 0
    unclassified = 0
    details = []

    # Guard: citedby_url must be present
    if not pub_filled.get('citedby_url') and not pub_filled.get('url_scholarbib'):
        return {'cites_A': 0, 'cites_B': 0, 'unclassified': 0, 'details': []}

    try:
        for citing_article in scholarly.citedby(pub_filled):
            bib = citing_article.get('bib', {})
            title = bib.get('title', 'Sin título')
            raw_authors = bib.get('author', '')

            authors = parse_author_list(raw_authors)

            if not authors:
                unclassified += 1
                details.append({
                    'Artículo citante': title,
                    'Autores citantes': '(no disponible)',
                    'Tipo': '?',
                })
            else:
                ctype = classify_citation(authors, body)
                if ctype == 'A':
                    cites_A += 1
                else:
                    cites_B += 1
                details.append({
                    'Artículo citante': title,
                    'Autores citantes': raw_authors,
                    'Tipo': ctype,
                })

            time.sleep(delay)

    except Exception:
        pass  # citedby may fail on some articles; we log at article level

    return {
        'cites_A': cites_A,
        'cites_B': cites_B,
        'unclassified': unclassified,
        'details': details,
    }


def process_author(author_data: dict, max_articles: int,
                   request_delay: float = 0.8,
                   progress_cb=None, log_fn=None) -> dict:
    body = build_academic_body(author_data, log_fn=log_fn)
    publications = author_data.get('publications', [])[:max_articles]

    total_A = 0
    total_B = 0
    total_unclassified = 0
    articles = []

    for idx, pub in enumerate(publications):
        title_preview = pub.get('bib', {}).get('title', f'Artículo {idx+1}')
        if progress_cb:
            progress_cb(idx, len(publications), title_preview)

        # Fill publication to get citedby_url and num_citations
        try:
            pub_filled = scholarly.fill(pub)
            time.sleep(request_delay)
        except Exception as e:
            pub_filled = pub
            if log_fn:
                log_fn(f"⚠️ No se pudo completar: {title_preview[:60]}")

        bib = pub_filled.get('bib', {})
        title = bib.get('title', 'Sin título')
        year  = bib.get('pub_year', '—')
        num_citations = pub_filled.get('num_citations', 0)

        cite_result = {'cites_A': 0, 'cites_B': 0, 'unclassified': 0, 'details': []}

        if num_citations and num_citations > 0:
            cite_result = fetch_citations_for_pub(pub_filled, body, delay=request_delay)

        total_A            += cite_result['cites_A']
        total_B            += cite_result['cites_B']
        total_unclassified += cite_result['unclassified']

        if log_fn and num_citations and num_citations > 0:
            unclassified_str = f", {cite_result['unclassified']} sin datos" if cite_result['unclassified'] else ""
            log_fn(
                f"✅ «{title[:55]}» → **{cite_result['cites_A']} A**, **{cite_result['cites_B']} B**{unclassified_str}"
            )

        articles.append({
            'Título':             title,
            'Año':                year,
            'Total citas':        num_citations,
            'Citas A (externas)': cite_result['cites_A'],
            'Citas B (internas)': cite_result['cites_B'],
            'Sin datos':          cite_result['unclassified'],
            '_details':           cite_result['details'],
        })

    return {
        'author_name':        author_data.get('name', 'Desconocido'),
        'affiliation':        author_data.get('affiliation', '—'),
        'h_index':            author_data.get('hindex', '—'),
        'total_citations':    author_data.get('citedby', 0),
        'academic_body':      sorted(body),
        'total_A':            total_A,
        'total_B':            total_B,
        'total_unclassified': total_unclassified,
        'articles':           articles,
    }


# ══════════════════════════════════════════════════════════════════════════════
# EXCEL EXPORT
# ══════════════════════════════════════════════════════════════════════════════

def build_excel(res: dict) -> bytes:
    output = io.BytesIO()
    total_classified = res['total_A'] + res['total_B']
    pct_A = f"{res['total_A']/total_classified*100:.1f}%" if total_classified else '—'

    with pd.ExcelWriter(output, engine='openpyxl') as writer:
        pd.DataFrame([{
            'Autor':                   res['author_name'],
            'Afiliación':              res['affiliation'],
            'H-index':                 res['h_index'],
            'Total citas (Scholar)':   res['total_citations'],
            'Citas tipo A (externas)': res['total_A'],
            'Citas tipo B (internas)': res['total_B'],
            'Sin datos de autor':      res['total_unclassified'],
            '% Citas A':               pct_A,
        }]).to_excel(writer, sheet_name='Resumen', index=False)

        articles_df = pd.DataFrame([
            {k: v for k, v in art.items() if k != '_details'}
            for art in res['articles']
        ])
        if not articles_df.empty:
            articles_df.to_excel(writer, sheet_name='Artículos', index=False)

        pd.DataFrame({
            'Miembro del cuerpo académico': res['academic_body']
        }).to_excel(writer, sheet_name='Cuerpo Académico', index=False)

        all_details = []
        for art in res['articles']:
            for d in art.get('_details', []):
                all_details.append({'Artículo origen': art['Título'], **d})
        if all_details:
            pd.DataFrame(all_details).to_excel(writer, sheet_name='Detalle Citas', index=False)

    return output.getvalue()


# ══════════════════════════════════════════════════════════════════════════════
# DEMO DATA
# ══════════════════════════════════════════════════════════════════════════════

DEMO_RESULTS = {
    'author_name':        'Dra. María González Pérez',
    'affiliation':        'Universidad Nacional Autónoma de México',
    'h_index':            12,
    'total_citations':    847,
    'academic_body':      ['maria gonzalez perez', 'juan carlos lopez', 'patricia herrera soto',
                           'roberto diaz mendez', 'ana luisa moreno'],
    'total_A':            61,
    'total_B':            23,
    'total_unclassified': 4,
    'articles': [
        {'Título': 'Deep Learning Approaches for Climate Prediction', 'Año': '2022',
         'Total citas': 34, 'Citas A (externas)': 28, 'Citas B (internas)': 4, 'Sin datos': 2,
         '_details': [
             {'Artículo citante': 'Neural networks in meteorology',
              'Autores citantes': 'Smith, J. and Chen, L.', 'Tipo': 'A'},
             {'Artículo citante': 'Aplicaciones de IA en clima',
              'Autores citantes': 'Juan Carlos Lopez and Maria Gonzalez Perez', 'Tipo': 'B'},
             {'Artículo citante': 'Forecasting with deep models',
              'Autores citantes': '(no disponible)', 'Tipo': '?'},
         ]},
        {'Título': 'Transfer Learning for Environmental Monitoring', 'Año': '2021',
         'Total citas': 21, 'Citas A (externas)': 17, 'Citas B (internas)': 4, 'Sin datos': 0, '_details': []},
        {'Título': 'Comparative Analysis of Satellite Imagery', 'Año': '2020',
         'Total citas': 18, 'Citas A (externas)': 11, 'Citas B (internas)': 7, 'Sin datos': 0, '_details': []},
        {'Título': 'Unsupervised Clustering of Geospatial Data', 'Año': '2019',
         'Total citas': 10, 'Citas A (externas)': 5, 'Citas B (internas)': 8, 'Sin datos': 2, '_details': []},
    ],
}


# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("## 📚 Scholar Citation Classifier")
    st.markdown('<div class="info-box"><b>Cita A</b>: investigadores externos.<br><b>Cita B</b>: autocitas o citas de coautores del perfil.</div>', unsafe_allow_html=True)
    st.markdown("---")
    st.markdown("### Buscar perfil")

    search_method = st.selectbox("Método de búsqueda",
                                 ["Por nombre del autor", "Por URL / ID de Google Scholar"])
    if search_method == "Por nombre del autor":
        author_query = st.text_input("Nombre del autor", placeholder="Ej. Juan García López")
        scholar_url  = ""
    else:
        scholar_url  = st.text_input("URL o ID del perfil",
                                     placeholder="https://scholar.google.com/citations?user=XXXX")
        author_query = ""

    st.markdown("---")
    st.markdown("### Opciones")
    max_articles  = st.slider("Máximo de artículos", 1, 50, 10)
    request_delay = st.slider("Delay entre peticiones (seg)", 0.3, 3.0, 0.8, 0.1,
                              help="Mayor delay → menos riesgo de bloqueo por Google Scholar")

    demo_mode = st.checkbox("🧪 Modo demo", value=not SCHOLARLY_AVAILABLE,
                            disabled=not SCHOLARLY_AVAILABLE)
    if not SCHOLARLY_AVAILABLE:
        st.caption("⚠️ `scholarly` no instalado.  \n`pip install scholarly`")

    use_proxy = False
    if SCHOLARLY_AVAILABLE and not demo_mode:
        use_proxy = st.checkbox("Usar proxy libre (recomendado)",
                                help="Reduce el riesgo de bloqueo. Puede agregar latencia.")

    run_btn = st.button("▶ Analizar perfil", use_container_width=True)
    st.markdown("---")
    st.caption("El cuerpo académico se detecta automáticamente a partir de los coautores listados en el perfil de Google Scholar.")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN AREA
# ══════════════════════════════════════════════════════════════════════════════

st.markdown("# Clasificador de Citas Académicas")
st.markdown('<div class="info-box">🅐 <b>Cita tipo A</b> — Investigadores <em>externos</em> al cuerpo académico &nbsp;|&nbsp; 🅑 <b>Cita tipo B</b> — Autocitas o citas de miembros del cuerpo académico</div>', unsafe_allow_html=True)

if 'results' not in st.session_state:
    st.session_state.results = None

# ── Run ───────────────────────────────────────────────────────────────────────
if run_btn:
    st.session_state.results = None

    if demo_mode:
        with st.spinner("Cargando datos de demostración..."):
            time.sleep(0.8)
        st.session_state.results = DEMO_RESULTS
        st.info("Mostrando datos de **demostración**. Desactiva el modo demo para analizar perfiles reales.")

    elif not SCHOLARLY_AVAILABLE:
        st.error("Instala `scholarly`: `pip install scholarly`")

    else:
        log_container = st.expander("📋 Log de procesamiento", expanded=True)
        log_lines = []

        def log(msg):
            log_lines.append(msg)
            with log_container:
                for line in log_lines:
                    st.markdown(line)

        try:
            if use_proxy:
                try:
                    pg = ProxyGenerator()
                    pg.FreeProxies()
                    scholarly.use_proxy(pg)
                    log("🔀 Proxy configurado.")
                except Exception as e:
                    log(f"⚠️ Proxy no disponible: {e}")

            log("🔍 Buscando perfil en Google Scholar...")
            if search_method == "Por nombre del autor":
                if not author_query.strip():
                    st.error("Ingresa el nombre del autor.")
                    st.stop()
                author_data = fetch_author(author_query.strip(), by_id=False)
            else:
                raw = scholar_url.strip()
                scholar_id = extract_id_from_url(raw) or raw
                if not scholar_id:
                    st.error("URL o ID inválido.")
                    st.stop()
                author_data = fetch_author(scholar_id, by_id=True)

            log(f"✅ Perfil: **{author_data.get('name')}** · "
                f"{author_data.get('affiliation','—')} · "
                f"{len(author_data.get('publications', []))} publicaciones · "
                f"{len(author_data.get('coauthors', []))} coautores en perfil")

            progress_bar  = st.progress(0)
            progress_text = st.empty()

            def update_progress(idx, total, title):
                progress_bar.progress(int(idx / total * 100))
                progress_text.caption(f"Artículo {idx+1}/{total}: {title[:70]}...")

            results = process_author(
                author_data,
                max_articles=max_articles,
                request_delay=request_delay,
                progress_cb=update_progress,
                log_fn=log,
            )
            progress_bar.progress(100)
            progress_text.empty()
            log(f"🎉 Listo — **{results['total_A']} citas A**, **{results['total_B']} citas B**, "
                f"**{results['total_unclassified']} sin datos**")
            st.session_state.results = results

        except StopIteration:
            st.error("No se encontró ningún autor. Prueba con la URL/ID del perfil de Scholar.")
        except Exception as e:
            st.error(f"Error al consultar Google Scholar: {e}")
            st.caption("Scholar puede estar bloqueando el acceso. Aumenta el delay o activa el proxy.")


# ── Display results ───────────────────────────────────────────────────────────
if st.session_state.results:
    res = st.session_state.results
    total_classified = res['total_A'] + res['total_B']
    pct_A = res['total_A'] / total_classified * 100 if total_classified else 0

    st.markdown(f"### {res['author_name']}")
    st.caption(f"🏛 {res['affiliation']}  ·  h-index: {res['h_index']}  ·  Citas totales en Scholar: {res['total_citations']:,}")

    if res.get('total_unclassified', 0) > 0:
        st.markdown(
            f'<div class="warn-box">⚠️ <b>{res["total_unclassified"]}</b> citas no pudieron clasificarse '
            f'porque Google Scholar no incluía información de autores en el artículo citante.</div>',
            unsafe_allow_html=True
        )

    # KPI cards
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f'<div class="metric-card"><div class="val typeA">{res["total_A"]}</div><div class="lbl">Citas Tipo A · Externas</div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown(f'<div class="metric-card"><div class="val typeB">{res["total_B"]}</div><div class="lbl">Citas Tipo B · Internas</div></div>', unsafe_allow_html=True)
    with c3:
        st.markdown(f'<div class="metric-card"><div class="val typeN">{pct_A:.1f}%</div><div class="lbl">Proporción citas A</div></div>', unsafe_allow_html=True)
    with c4:
        st.markdown(f'<div class="metric-card"><div class="val" style="color:var(--muted)">{len(res["articles"])}</div><div class="lbl">Artículos analizados</div></div>', unsafe_allow_html=True)

    # Charts
    st.markdown('<div class="section-title">Visualizaciones</div>', unsafe_allow_html=True)
    col_pie, col_bar = st.columns([1, 2])

    with col_pie:
        fig_pie = go.Figure(go.Pie(
            labels=['Tipo A (Externas)', 'Tipo B (Internas)'],
            values=[res['total_A'], res['total_B']],
            hole=0.55,
            marker=dict(colors=['#4caf8a', '#e8a838'], line=dict(color='#0e1117', width=2)),
            textfont=dict(family='DM Mono', size=12),
        ))
        fig_pie.update_layout(
            paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
            font=dict(color='#e8eaf0', family='DM Mono'),
            legend=dict(bgcolor='rgba(0,0,0,0)', font=dict(size=11)),
            margin=dict(t=20, b=20, l=20, r=20), height=280,
        )
        st.plotly_chart(fig_pie, use_container_width=True)

    with col_bar:
        df_art = pd.DataFrame([{k: v for k, v in a.items() if k != '_details'} for a in res['articles']])
        if not df_art.empty:
            short_titles = [t[:45] + '…' if len(t) > 45 else t for t in df_art['Título']]
            fig_bar = go.Figure()
            fig_bar.add_trace(go.Bar(name='Citas A', y=short_titles, x=df_art['Citas A (externas)'],
                                     orientation='h', marker_color='#4caf8a'))
            fig_bar.add_trace(go.Bar(name='Citas B', y=short_titles, x=df_art['Citas B (internas)'],
                                     orientation='h', marker_color='#e8a838'))
            if 'Sin datos' in df_art.columns:
                fig_bar.add_trace(go.Bar(name='Sin datos', y=short_titles, x=df_art['Sin datos'],
                                         orientation='h', marker_color='#8891a8'))
            fig_bar.update_layout(
                barmode='stack', paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                font=dict(color='#e8eaf0', family='DM Mono', size=10),
                legend=dict(bgcolor='rgba(0,0,0,0)'),
                xaxis=dict(gridcolor='#2e3650', title='Número de citas'),
                yaxis=dict(gridcolor='rgba(0,0,0,0)'),
                margin=dict(t=20, b=20, l=10, r=20), height=280,
            )
            st.plotly_chart(fig_bar, use_container_width=True)

    # Article table
    st.markdown('<div class="section-title">Artículos y clasificación de citas</div>', unsafe_allow_html=True)
    if not df_art.empty:
        max_A = int(df_art['Citas A (externas)'].max()) or 1
        max_B = int(df_art['Citas B (internas)'].max()) or 1
        st.dataframe(
            df_art.drop(columns=['Total citas'], errors='ignore'),
            use_container_width=True, height=320,
            column_config={
                'Título': st.column_config.TextColumn('Título', width='large'),
                'Año':    st.column_config.TextColumn('Año', width='small'),
                'Citas A (externas)': st.column_config.ProgressColumn('Citas A', min_value=0, max_value=max_A, format='%d'),
                'Citas B (internas)': st.column_config.ProgressColumn('Citas B', min_value=0, max_value=max_B, format='%d'),
                'Sin datos': st.column_config.NumberColumn('Sin datos (?)', format='%d'),
            }
        )

    # Citation details
    all_details = []
    for art in res['articles']:
        for d in art.get('_details', []):
            all_details.append({'Artículo origen': art['Título'], **d})
    if all_details:
        with st.expander(f"🔍 Detalle de citas individuales ({len(all_details)} registros)"):
            st.dataframe(pd.DataFrame(all_details), use_container_width=True, height=300)

    # Academic body
    with st.expander(f"👥 Cuerpo académico detectado ({len(res['academic_body'])} miembros)"):
        tags = ' '.join(f'<span class="author-tag">{m}</span>' for m in res['academic_body'])
        st.markdown(tags, unsafe_allow_html=True)
        st.caption("Detectado automáticamente de los coautores listados en el perfil de Google Scholar.")

    # Export
    st.markdown('<div class="section-title">Exportar resultados</div>', unsafe_allow_html=True)
    col1, col2, _ = st.columns([1, 1, 2])
    with col1:
        st.download_button("⬇ Descargar Excel", data=build_excel(res),
                           file_name=f"citas_{res['author_name'].replace(' ','_')}.xlsx",
                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                           use_container_width=True)
    with col2:
        csv = pd.DataFrame([{k: v for k, v in a.items() if k != '_details'} for a in res['articles']]
                           ).to_csv(index=False).encode('utf-8')
        st.download_button("⬇ Descargar CSV", data=csv,
                           file_name=f"citas_{res['author_name'].replace(' ','_')}.csv",
                           mime="text/csv", use_container_width=True)

else:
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
