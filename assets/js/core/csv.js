// CSV 파싱 + pandas식 dtype 추론. 데이터셋은 열 지향: { columns:[{name,dtype}], data:{col: any[]}, rows }

export function parseCSV(text) {
  const rows = [];
  let row = [], field = '', inQ = false;
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (inQ) {
      if (ch === '"') {
        if (text[i + 1] === '"') { field += '"'; i++; } else inQ = false;
      } else field += ch;
    } else if (ch === '"') inQ = true;
    else if (ch === ',') { row.push(field); field = ''; }
    else if (ch === '\n' || ch === '\r') {
      if (ch === '\r' && text[i + 1] === '\n') i++;
      row.push(field); field = '';
      if (row.length > 1 || row[0] !== '') rows.push(row);
      row = [];
    } else field += ch;
  }
  if (field !== '' || row.length) { row.push(field); rows.push(row); }
  const header = rows.shift();
  return { header, rows };
}

const NUM = /^[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?$/;

export function inferDtype(raw) {
  let numeric = true, integer = true, hasNull = false;
  for (const v of raw) {
    if (v === '' || v === null || v === undefined) { hasNull = true; continue; }
    if (!NUM.test(v)) { numeric = false; break; }
    if (!/^[-+]?\d+$/.test(v)) integer = false;
  }
  if (!numeric) return 'object';
  return integer && !hasNull ? 'int64' : 'float64';
}

export function toDataset(name, text) {
  const { header, rows } = parseCSV(text);
  const data = {}, columns = [];
  header.forEach((h, j) => {
    const raw = rows.map(r => (r[j] === undefined ? '' : r[j]));
    const dtype = inferDtype(raw);
    columns.push({ name: h, dtype });
    data[h] = raw.map(v => (v === '' ? null : dtype === 'object' ? v : Number(v)));
  });
  return { name, sig: 'raw', ops: [], columns, data, rows: rows.length };
}

export function datasetToCSV(ds) {
  const names = ds.columns.map(c => c.name);
  const lines = [names.join(',')];
  for (let i = 0; i < ds.rows; i++) {
    lines.push(names.map(n => {
      const v = ds.data[n][i];
      if (v === null || v === undefined || (typeof v === 'number' && isNaN(v))) return '';
      const s = String(v);
      return /[",\n]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s;
    }).join(','));
  }
  return lines.join('\n') + '\n';
}
