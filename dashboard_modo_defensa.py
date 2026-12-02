#!/usr/bin/env python3
"""Compacta la interfaz del dashboard. Ejecutar desde la raíz de TESIS."""
from pathlib import Path
import re
import shutil
import sys

path = Path('services/dashboard/static/index.html')
backup = path.with_name('index.html.antes_modo_defensa.bak')
MARKER = '/* MODO DEFENSA */'
STYLE = '''
    /* MODO DEFENSA */
    header { padding: 10px 20px; }
    header p { margin-top: 2px; }
    main { padding: 10px 16px; }
    .toolbar { padding: 8px 12px; gap: 9px 12px; margin-bottom: 8px; }
    select, button, .check-label { height: 32px; }
    select, button { margin-top: 3px; }
    .metrics { margin-bottom: 8px; }
    .metric { padding: 8px 11px; }
    .metric strong { margin-top: 2px; }
    .side-panel { padding: 10px 12px; }
    .side-panel h2 { margin: 0 0 5px; font-size: 14px; }
    .side-panel .detail { margin: 0 0 6px; }
    .side-panel .detail strong { margin-top: 1px; font-size: 13px; }
    .side-panel .detail:has(#detail-id) { display: none; }
    .side-panel .note { margin: 4px 0 0; line-height: 1.25; font-size: 11px; }
    .legend-gradient { height: 9px; }
    .legend-labels { margin-top: 2px; }
    .table-panel { margin-top: 8px; }
    th, td { padding: 5px 10px; }
    @media (min-width: 1001px) {
      .content-grid { grid-template-columns: minmax(0, 1fr) 280px; }
      #map { height: auto; min-height: clamp(340px, 45vh, 460px); }
      .side-panel { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr));
                    align-content: start; column-gap: 10px; row-gap: 2px; }
      .side-panel h2, .side-panel .legend-gradient, .side-panel .legend-labels,
      .side-panel .note, .side-panel .detail:has(#detail-time),
      .side-panel .detail:has(#detail-model), .side-panel .detail:has(#detail-direction) { grid-column: 1 / -1; }
    }
'''


def one_sub(text, pattern, replacement, label):
    result, count = re.subn(pattern, lambda _: replacement, text)
    if count != 1:
        raise ValueError(f'No se encontró exactamente una coincidencia para {label} ({count}).')
    return result


def compact(text):
    if MARKER in text:
        raise ValueError('Modo defensa ya aplicado.')
    if text.count('</style>') != 1:
        raise ValueError('No se encontró un único bloque CSS.')
    text = text.replace('</style>', STYLE + '  </style>', 1)
    notes = [
        ('El color compara sensores', 'Color: PM₂.₅ relativo al ciclo, no escala oficial.'),
        ('La flecha indica', 'Flecha: transporte de la pluma; ángulo: origen del viento.'),
        ('Cada color identifica', 'Marcadores: métodos; líneas punteadas: distancia al foco real si ambos son visibles.'),
    ]
    for start, short in notes:
        text = one_sub(text, r'<p class="note">' + re.escape(start) + r'[^<]*</p>',
                       f'<p class="note">{short}</p>', start)
    # Conservar el identificador interno y asegurar el nombre en mapa, selector y tabla.
    text = one_sub(text, r'function modelStyle\(name\)\s*\{',
        "function modelStyle(name) {\n      if (name === 'least_squares') return { label: 'Mínimos cuadrados', color: '#1565c0', symbol: '✚' };", 'modelStyle')
    # Admite el HTML original y el parche previo de mínimos cuadrados.
    status = "prediction.model_name === 'least_squares' ? 'Inversión matemática' : prediction.selected ? 'Seleccionado en ML inicial' : 'Comparación'"
    text = one_sub(text, r"(?:prediction\.model_name === 'least_squares' \? 'Inversión matemática' : )?prediction\.selected \? 'Seleccionado por validación(?: ML)?' : 'Comparación'", status, 'estado de los métodos')
    return text


def main():
    try:
        original = path.read_text(encoding='utf-8')
        updated = compact(original)
        if backup.exists():
            raise ValueError(f'Ya existe el respaldo {backup}; no se sobrescribe.')
        shutil.copy2(path, backup)
        temp = path.with_name('index.html.modo_defensa.tmp')
        temp.write_text(updated, encoding='utf-8')
        temp.replace(path)
    except (OSError, ValueError) as exc:
        sys.exit(f'No se aplicó el cambio: {exc}')
    print(f'Modo defensa aplicado. Respaldo: {backup}')
    print('Reconstruir: docker compose up -d --build --no-deps dashboard')


if __name__ == '__main__':
    main()
