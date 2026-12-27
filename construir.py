#!/usr/bin/env python3
"""Genera las páginas del libro a partir de fuente/. Uso: python3 construir.py   (necesita: pip install markdown)
Formato de los .md: español, una línea =====EN===== e inglés.
  !! idea clave   !n nota   !e ejemplo   ?? pregunta || respuesta   $$ fórmula   [[id]] referencia a capítulo
  @@lab x.py  incluye labs/x.py (comentarios '# es | en')   @@out x  incluye labs/salidas/x.txt"""
import re, html, json, pathlib, markdown
R = pathlib.Path(__file__).parent
M = json.loads((R/'fuente/manifiesto.json').read_text())
num, donde, tit = {}, {}, {}
for p in M:
    n = 0
    for parte in p['partes']:
        for c in parte['caps']:
            i = c['id']; 
            if i == 'c0': num[i] = '0'
            else: n += 1; num[i] = f"{p['prefijo']}{n}"
            donde[i] = p['archivo']; tit[i] = (c['es'], c['en'])
TX = {'es': dict(corto='En pocas palabras', nota='Importante.', ej='Ejemplo.', rep='Repaso: ', out='Salida real', lei='Marcar como leído', sig='Siguiente: ', ini='Volver al principio ↑', cap='Portada', idx='Índice'),
      'en': dict(corto='In a nutshell', nota='Important.', ej='Example.', rep='Review: ', out='Actual output', lei='Mark as read', sig='Next: ', ini='Back to the top ↑', cap='Cover', idx='Contents')}
import sys
BORRADOR = '--borrador' in sys.argv
errores = []
def pre(l, i): return ('en-' if l == 'en' else '') + i
def ref(l, aqui):
    def f(m):
        i = m[1]
        if i not in num: errores.append(f'referencia desconocida {i}'); return '?'
        a = '' if donde[i] == aqui else donde[i]
        return f'<a href="{a}#{pre(l,i)}">{num[i]}</a>'
    return f
def comentario(linea, l):
    m = re.match(r'^(.*?#\s)(.*?) \| (.*)$', linea)
    return m[1] + (m[2] if l == 'es' else m[3]) if m else linea
def inline(t): return re.sub(r'^<p>|</p>$', '', markdown.markdown(t))
def md(t, l):
    out, guard = [], []
    def g(h): guard.append(h); return f'\n\nGUARD{len(guard)-1}X\n\n'
    def lab(m):
        c = (R/'labs'/m[1]).read_text().rstrip('\n').split('\n')
        return g('<pre><code>' + html.escape('\n'.join(comentario(x, l) for x in c), quote=False) + '</code></pre>')
    def sal(m): return g(f'<pre class="salida" data-t="{TX[l]["out"]}"><code>' + html.escape((R/'labs/salidas'/(m[1]+'.txt')).read_text().rstrip(), quote=False) + '</code></pre>')
    t = re.sub(r'^@@lab (\S+)$', lab, t, flags=re.M); t = re.sub(r'^@@out (\S+)$', sal, t, flags=re.M)
    t = re.sub(r'^```\w*\n(.*?)^```$', lambda m: g('<pre><code>' + html.escape(m[1].rstrip(), quote=False) + '</code></pre>'), t, flags=re.M | re.S)
    t = re.sub(r'^@@html\n(.*?)^@@$', lambda m: g(m[1]), t, flags=re.M | re.S)
    for marca, cl, k in (('!!', 'corto', 'corto'), ('!n', 'nota', 'nota'), ('!e', 'ej', 'ej')):
        t = re.sub('^' + re.escape(marca) + r' (.+)$', lambda m: g(f'<div class="{cl}"><b>{TX[l][k]}</b> {inline(m[1])}</div>'), t, flags=re.M)
    t = re.sub(r'^\?\? (.+?) \|\| (.+)$', lambda m: g(f'<details><summary>{TX[l]["rep"]}{inline(m[1])}</summary><p>{inline(m[2])}</p></details>'), t, flags=re.M)
    t = re.sub(r'^\$\$ (.+)$', lambda m: g('<div class="f">' + html.escape(m[1], quote=False) + '</div>'), t, flags=re.M)
    t = re.sub(r'^%ok (.+)$', lambda m: g(f'<p class="probado">✓ {inline(m[1])}</p>'), t, flags=re.M)
    t = re.sub(r'^%no (.+)$', lambda m: g(f'<p class="sinprobar">⚠ {inline(m[1])}</p>'), t, flags=re.M)
    t = re.sub(r'^%f (.+)$', lambda m: g(f'<p class="ficha">{inline(m[1])}</p>'), t, flags=re.M)
    h = markdown.markdown(t, extensions=['tables', 'sane_lists'])
    h = h.replace('<table>', '<div class="tw"><table>').replace('</table>', '</table></div>')
    return re.sub(r'(?:<p>)?GUARD(\d+)X(?:</p>)?', lambda m: guard[int(m[1])], h)
def seccion(p, parte, c, l, sig):
    i = c['id']; t = tit[i][l == 'en']; kick = parte[l]
    f = R/'fuente'/p['dir']/f'{i}.md'
    if f.exists():
        x = f.read_text().split('=====EN=====')
        if len(x) != 2: errores.append(f'{i}: falta el inglés'); x = x + ['']
        cuerpo = md(x[l == 'en'].strip(), l)
    elif not (R/'fuente/base'/f'{i}.{l}.html').exists() and BORRADOR:
        errores.append(f'{i}: sin escribir'); cuerpo = '<p>(pendiente)</p>'
    else:
        h = (R/'fuente/base'/f'{i}.{l}.html').read_text()
        cuerpo = re.search(r'</h2>(.*)<div class="pie">', h, re.S)[1].strip()
    cuerpo = re.sub(r'\[\[([\w-]+)\]\]', ref(l, p['archivo']), cuerpo)
    s = (f'<a href="#{pre(l,sig)}">{TX[l]["sig"]}{tit[sig][l=="en"]} →</a>' if sig else f'<a href="#{pre(l,"portada")}">{TX[l]["ini"]}</a>')
    return (f'<section class="cap" id="{pre(l,i)}" data-t="{html.escape(num[i]+". "+t)}">\n<p class="kicker">{kick}</p>\n<h2>{num[i]}. {t}</h2>\n{cuerpo}\n'
            f'<div class="pie"><button class="lei" data-c="{i}">{TX[l]["lei"]}</button>{s}</div>\n</section>\n')
def pagina(p):
    caps = [(pt, c) for pt in p['partes'] for c in pt['caps']]
    navs = cu = ''
    for l in ('es', 'en'):
        rut = ''.join(f'<a href="{q["archivo"]}{"#en-portada" if l=="en" else ""}"{" class=aqui aria-current=page" if q is p else ""}>{q["corto_"+l]}</a>' for q in M)
        navs += f'<nav id="nav-{l}" class="nav l-{l}" aria-label="{TX[l]["idx"]}">\n<div class="rutas">{rut}</div>\n<a href="#{pre(l,"portada")}">{TX[l]["cap"]}</a>\n'
        for pt in p['partes']:
            navs += f'<h4>{pt[l]}</h4>\n' + ''.join(f'<a href="#{pre(l,c["id"])}" data-c="{c["id"]}">{num[c["id"]]}. {tit[c["id"]][l=="en"]}<span class="ok">✓</span></a>\n' for c in pt['caps'])
        navs += '</nav>\n'
        port = (R/'fuente'/p['dir']/f'portada.{l}.html').read_text()
        port = re.sub(r'\[\[([\w-]+)\]\]', ref(l, p['archivo']), port).replace('{{N}}', str(len(caps)))
        cu += f'<div class="l-{l}" lang="{l}">\n{port}\n'
        for k, (pt, c) in enumerate(caps): cu += seccion(p, pt, c, l, caps[k+1][1]['id'] if k+1 < len(caps) else None)
        cu += '</div>\n'
    svg = (R/'fuente/marcadores.html').read_text()
    return f'''<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{p["es"]}</title>
<meta name="description" content="{html.escape(p["desc"])}">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Hanken+Grotesk:wght@300;400;600;700&family=JetBrains+Mono:wght@400&display=swap">
<link rel="stylesheet" href="libro.css">
</head>
<body data-t-es="{p["es"]}" data-t-en="{p["en"]}">
<header id="top">
<button id="mb" aria-label="Abrir índice">☰</button>
<div id="cur">{p["es"]}</div>
<div id="pg"></div>
<button id="lang" aria-label="Cambiar idioma / Change language">EN</button>
<div id="bar"></div>
</header>
<div id="shade"></div>
{navs}<main>
{svg}
{cu}</main>
<script>window.LIBRO_DONDE = {json.dumps(donde)};</script>
<script src="libro.js"></script>
</body>
</html>
'''
if __name__ == '__main__':
    for p in M: (R/p['archivo']).write_text(pagina(p))
    if errores: raise SystemExit('ERRORES:\n' + '\n'.join(sorted(set(errores))))
    print('ok', {p['archivo']: sum(len(x['caps']) for x in p['partes']) for p in M})
