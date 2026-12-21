// A small, DOM-only Markdown subset for assistant replies. Input is always text.
function part(tag, text) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  return node;
}

function inline(node, text) {
  const pattern = /\*\*([^*\n]+)\*\*|`([^`\n]+)`|\*([^*\n]+)\*/g;
  let offset = 0;
  for (const match of text.matchAll(pattern)) {
    node.append(document.createTextNode(text.slice(offset, match.index)));
    const [tag, value] = match[1] ? ['strong', match[1]] : match[2] ? ['code', match[2]] : ['em', match[3]];
    node.append(part(tag, value));
    offset = match.index + match[0].length;
  }
  node.append(document.createTextNode(text.slice(offset)));
  return node;
}

function table(lines) {
  const wrap = part('div');
  wrap.className = 'table-scroll';
  wrap.tabIndex = 0;
  const cells = (line) => line.trim().replace(/^\||\|$/g, '').split('|').map(cell => cell.trim());
  const grid = part('table');
  const head = grid.createTHead().insertRow();
  for (const label of cells(lines[0])) head.append(inline(part('th'), label));
  const body = grid.createTBody();
  for (const line of lines.slice(2)) {
    const row = body.insertRow();
    for (const value of cells(line)) inline(row.insertCell(), value);
  }
  wrap.append(grid);
  return wrap;
}

export function formatted(root, text) {
  const lines = text.split(/\r?\n/);
  const marker = /^\s*(\d+[.)]|[-*])\s+/;
  for (let i = 0; i < lines.length;) {
    const line = lines[i].trim();
    if (!line) { i++; continue; }
    if (line.includes('|') && /^\s*\|?\s*:?-{2,}/.test(lines[i + 1] || '')) {
      let end = i + 2;
      while (lines[end]?.includes('|')) end++;
      root.append(table(lines.slice(i, end)));
      i = end;
    } else if (line.startsWith('```')) {
      let end = i + 1;
      while (end < lines.length && !lines[end].trim().startsWith('```')) end++;
      const pre = part('pre');
      pre.append(part('code', lines.slice(i + 1, end).join('\n')));
      root.append(pre);
      i = end + 1;
    } else if (/^#{1,6}\s/.test(line)) {
      root.append(inline(part(line.startsWith('###') ? 'h3' : 'h2'), line.replace(/^#{1,6}\s+/, '')));
      i++;
    } else if (marker.test(line)) {
      const numbered = /^\d/.test(line);
      const list = part(numbered ? 'ol' : 'ul');
      if (numbered) list.start = parseInt(line, 10);
      do {
        list.append(inline(part('li'), lines[i++].replace(marker, '')));
      } while (marker.test(lines[i] || '') && /^\d/.test(lines[i].trim()) === numbered);
      root.append(list);
    } else {
      root.append(inline(part('p'), line));
      i++;
    }
  }
}
