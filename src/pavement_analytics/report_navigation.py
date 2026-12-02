"""Accessible offline report navigation using native controls and fragment links."""
from html import escape
import re


def picker(label, entries, *, gallery=None):
    """Show one named result without requiring scripts or network access."""
    entries = list(entries)
    if not entries:
        return '<p class="empty">No entries available.</p>'
    options = ''.join(f'<option>{escape(str(name))}</option>' for name, _ in entries)
    if gallery:
        options += f'<option>{escape(gallery)}</option>'
    kind = 'picker gallery-picker' if gallery else 'picker'
    blocks = ''.join(f'<div data-choice="{i}">{body}</div>' for i, (_, body) in enumerate(entries, 1))
    return (f'<div class="{kind}"><label>{escape(label)} <select>{options}</select></label>'
            + blocks + '</div>')


STYLE = """
:root{color-scheme:light;font:16px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif;color:#203443;background:#f2f5f7}
*{box-sizing:border-box}body{max-width:1440px;margin:auto;padding:1.25rem}header{margin:0 0 1rem}h1{font-size:1.8rem;margin:0}h2{font-size:1.35rem}h3{font-size:1.05rem}p{max-width:95ch}header p{margin:.2rem 0}
a{color:#086874}a:focus-visible,summary:focus-visible,select:focus-visible{outline:3px solid #176aaf;outline-offset:3px}
.toolbar{position:sticky;top:0;background:#f2f5f7;z-index:5;padding:.5rem 0;display:flex;align-items:center;gap:1rem;border-bottom:1px solid #b9cbd1}
label{font-weight:650}select{font:inherit;color:inherit;max-width:100%;border:1px solid #8a9ea6;border-radius:.35rem;background:white;padding:.33rem}
.toolbar>a{margin-left:auto;font-weight:650}.layout{display:grid;grid-template-columns:minmax(10rem,14rem) minmax(0,1fr);gap:1rem;margin-top:1rem}
.menu{align-self:start;position:sticky;top:4rem;display:grid;gap:.12rem;max-height:calc(100vh - 5rem);overflow:auto}.menu a{display:block;padding:.38rem .65rem;color:#234451;text-decoration:none;border-radius:5px}.menu a:hover{background:#e2edf0}
main>section{scroll-margin-top:4rem;background:white;padding:1.2rem;border:1px solid #d1dee2;border-radius:.6rem}main>section>h2{margin-top:0}.surface-title{font-size:.88rem;font-weight:650;color:#32646b}
nav:not(.menu){display:flex;flex-wrap:wrap;gap:.65rem}.caption,.empty,small,footer{font-size:.86rem;color:#4b626c}.notice{background:#fff5df;border-left:4px solid #ac7619;padding:.65rem}.badge{padding:.2rem .5rem;background:#edf3f4;border-radius:.25rem}
.table-wrap,.matrix{overflow:auto}table{border-collapse:collapse;width:100%;font-size:.88rem}th,td{padding:.45rem .55rem;text-align:left;vertical-align:top;border-bottom:1px solid #dce5e8;overflow-wrap:anywhere}th{background:#edf3f4}tbody tr:nth-child(even){background:#f7f9fa}
.charts,.distributions{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,260px),1fr));gap:1rem}.charts>*{min-width:0}svg{width:100%;height:auto}svg text{font:12px system-ui,sans-serif}.matrix{max-height:32rem}.matrix th{position:sticky;top:0;z-index:1}.matrix th:first-child{left:0;z-index:2}.matrix td,.matrix th{text-align:center;min-width:4rem}.matrix th:first-child{min-width:10rem;text-align:left}
figure{min-width:0;margin:0;border:1px solid #d9e4ee;border-radius:6px;padding:.7rem}figure strong,figure small{display:block;overflow-wrap:anywhere}.freq span{display:block;background:#16827d;height:6px}.location-map{max-height:32rem}.picker>label{display:block;margin:.85rem 0}details{margin:.7rem 0}summary{cursor:pointer;font-weight:650;overflow-wrap:anywhere}footer{margin:1rem 0}
@supports selector(:has(option:checked)){
main>section{display:none}main>section:first-child,main>section:target{display:block}main:has(>section:target)>section:first-child:not(:target){display:none}
.picker>[data-choice]{display:none}
.gallery-picker:not(:has(>label>select>option:last-child:checked))>[data-choice]{max-width:38rem}
.gallery-picker:has(>label>select>option:last-child:checked){display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,260px),1fr));gap:.75rem}
.gallery-picker:has(>label>select>option:last-child:checked)>label{grid-column:1/-1}
.gallery-picker:has(>label>select>option:last-child:checked)>[data-choice]{display:block}
}
@media(max-width:740px){body{padding:.65rem}.layout{display:block}.menu{position:static;display:flex;flex-wrap:wrap;max-height:none;font-size:.85rem;margin-bottom:.7rem}.toolbar{font-size:.9rem}main>section{padding:.8rem}}
@media print{@page{size:landscape;margin:12mm}body{background:white;padding:0}.menu,.toolbar,footer{display:none}.layout{display:block}main>section{break-before:page}table{font-size:8pt;table-layout:fixed}tr,figure{break-inside:avoid}.table-wrap,.matrix{overflow:visible;max-height:none}}
"""


def render_dashboard(title, subtitle, panels, materials, *, shared=None):
    """Each section carries separate HTML for each surface and optional run-wide content."""
    shared = shared or {}
    materials = list(materials)
    menu = ''.join(f'<a href="#{key}">{escape(heading)}</a>' for key, (heading, _) in panels.items())
    options = ''.join(f'<option>{escape(str(material))}</option>' for material in materials)
    rules = []
    for index, _ in enumerate(materials, 1):
        rules.append(f'body:has(#material-filter>option:nth-child({index}):checked) '
                     f'[data-material]:not([data-material="{index}"]){{display:none}}')
    sections = []
    for key, (heading, per_material) in panels.items():
        chunks = [f'<section id="{key}"><h2>{escape(heading)}</h2>']
        for index, material in enumerate(materials, 1):
            body = per_material.get(material)
            if body is not None:
                chunks.append(f'<div data-material="{index}"><div class="surface-title">{escape(str(material))}</div>{body}</div>')
        chunks.extend((shared.get(key, ''), '</section>'))
        sections.append(''.join(chunks))
        rules.append(f'body:has(main>#{key}:target) .menu a[href="#{key}"]{{background:#d4e8e8;font-weight:700}}')
    first = next(iter(panels))
    rules.append(f'body:not(:has(main>section:target)) .menu a[href="#{first}"]{{background:#d4e8e8;font-weight:700}}')
    content = ''.join(sections)
    choices = max((int(i) for i in re.findall(r'<div data-choice="(\d+)">', content)), default=0)
    for i in range(1, choices + 1):
        rules.append(f'.picker:has(>label>select>option:nth-child({i}):checked)>[data-choice="{i}"]{{display:block}}')
    toolbar = '<div class="toolbar">'
    if materials:
        toolbar += f'<label>Pavement material <select id="material-filter">{options}</select></label>'
    if 'errors-warnings' in panels:
        toolbar += '<a href="#errors-warnings">Errors and warnings</a>'
    return ('''<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; img-src data:; base-uri 'none'; form-action 'none'">'''
            f'<title>{escape(title)}</title><style>{STYLE}@supports selector(:has(option:checked)){{'
            + ''.join(rules) + '}</style></head><body>'
            + f'<header><h1>{escape(title)}</h1><p>{escape(subtitle)}</p></header>'
            + toolbar + '</div><div class="layout"><nav class="menu" aria-label="Report sections">'
            + menu + '</nav><main>' + content + '</main></div>'
            + '<footer>This offline report makes no network requests.</footer></body></html>')
