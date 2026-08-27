/* Drive mobile/www/engine.js from Node so Python can compare against it.
   Reads one JSON array of cases on stdin, writes one JSON array on stdout.

     node tools/parity_node.js < cases.json > out.json

   Each case: {phonemes, spans, heard, wFrom, wTo}
   Each result: the array judgeSelection returns.

   engine.js closes over `window`, so give it one. */
const fs = require('fs');
const path = require('path');

global.window = global;
require(path.join(__dirname, '..', 'mobile', 'www', 'engine.js'));
const E = global.MuqriEngine;
if (!E) { console.error('engine.js did not export MuqriEngine'); process.exit(2); }

let buf = '';
process.stdin.setEncoding('utf8');
process.stdin.on('data', d => { buf += d; });
process.stdin.on('end', () => {
  const req = JSON.parse(buf);
  if (req.config) E.setConfig(req.config);
  const out = req.cases.map(c =>
    E.judgeSelection(c.phonemes, c.spans, c.heard, c.wFrom, c.wTo, c.edges));
  const place = (req.placements || []).map(c =>
    E.judgePlacement(c.phon, c.spans, c.heard));
  process.stdout.write(JSON.stringify({ selection: out, placement: place }));
});
