"""Restricted presentation for Hub Markdown: no HTML, images or remote embeds.

Not a full Markdown engine. Only headings, tables, emphasis and code are
formatted; everything originating at the Hub is escaped before presentation.
"""
import html
import re
from markupsafe import Markup


def _inline(text):
    text = html.escape(text).replace('\\_', '_')
    text = re.sub(r'`([^`]+)`', r'<code>\1</code>', text)
    return re.sub(r'\*\*([^*]+)\*\*', r'<strong>\1</strong>', text)


def document(text):
    lines = str(text or '')[:60000].splitlines()
    output, index = [], 0
    while index < len(lines):
        line = lines[index]
        if line.startswith('```'):
            code = []
            index += 1
            while index < len(lines) and not lines[index].startswith('```'):
                code.append(lines[index])
                index += 1
            output.append('<pre><code>' + html.escape('\n'.join(code)) + '</code></pre>')
        elif line.startswith('|') and index + 1 < len(lines) and re.fullmatch(r'[| :\-]+', lines[index + 1]) and '-' in lines[index + 1]:
            cells = lambda row: [_inline(cell.strip()) for cell in re.split(r'(?<!\\)\|', row.strip().strip('|'))]
            output.append('<div class="hub-table-scroll"><table><thead><tr>' + ''.join('<th>' + cell + '</th>' for cell in cells(line)) + '</tr></thead><tbody>')
            index += 2
            while index < len(lines) and lines[index].startswith('|'):
                output.append('<tr>' + ''.join('<td>' + cell + '</td>' for cell in cells(lines[index])) + '</tr>')
                index += 1
            output.append('</tbody></table></div>')
            continue
        elif match := re.match(r'^(#{1,6})\s+(.+)', line):
            output.append('<h3>' + _inline(match[2]) + '</h3>')
        elif line.strip():
            output.append('<p>' + _inline(line) + '</p>')
        index += 1
    # The only tags are the fixed presentation elements above.
    return Markup(''.join(output))
