#!/usr/bin/env ts-node
import fs from 'fs';
import path from 'path';
import { spawn } from 'child_process';
import { embedTexts } from '../src/services/embedding.service';

type Row = { id: string; text: string };

function parseCSV(filePath: string): Row[] {
  if (!fs.existsSync(filePath)) {
    console.error(`CSV not found: ${filePath}`);
    process.exit(2);
  }
  const raw = fs.readFileSync(filePath, 'utf8').trim();
  if (!raw) return [];
  const lines = raw.split(/\r?\n/).filter(Boolean);
  let startIndex = 0;
  const header = lines[0].trim();
  if (/^id[,;]text$/i.test(header) || /^"id"[,;]"text"$/i.test(header)) {
    startIndex = 1;
  }
  const rows: Row[] = [];
  for (let i = startIndex; i < lines.length; i++) {
    const line = lines[i];
    const m = line.match(/^\s*"([^"]*)"\s*,\s*"(.*)"\s*$/);
    if (m) {
      rows.push({ id: m[1], text: m[2] });
    } else {
      const idx = line.indexOf(',');
      if (idx >= 0) {
        const id = line.slice(0, idx).replace(/^"|"$/g, '').trim();
        const text = line.slice(idx + 1).replace(/^"|"$/g, '').trim();
        rows.push({ id, text });
      } else {
        console.warn(`Skipping unparsable CSV line ${i + 1}: ${line}`);
      }
    }
  }
  return rows;
}

function runPythonEvaluator(args: string[]): Promise<number> {
  return new Promise((resolve, reject) => {
    const py = spawn('python3', args, { stdio: 'inherit' });
    py.on('close', (code) => {
      if (code === 0) resolve(0);
      else reject(new Error(`Python evaluator exited with code ${code}`));
    });
    py.on('error', (err) => reject(err));
  });
}

async function main() {
  const argv = process.argv.slice(2);
  const args: any = {};
  for (let i = 0; i < argv.length; i++) {
    if (argv[i] === '--out-dir') args.outDir = argv[++i];
    else if (argv[i] === '--output') args.output = argv[++i];
    else if (argv[i] === '--help') { console.log('Usage: ts-node scripts/run_threshold_with_gemini.ts --out-dir DIR --output CSV'); process.exit(0); }
  }

  const scriptsDir = path.dirname(__filename);
  const defaultDataDir = path.resolve(scriptsDir, '..', 'data', 'threshold_sample');
  const outDir = path.resolve(args.outDir || defaultDataDir);
  const corpusMeta = path.join(outDir, 'corpus_meta.csv');
  const queriesMeta = path.join(outDir, 'queries.csv');

  if (!process.env.GEMINI_API_KEY) {
    console.error('GEMINI_API_KEY not set in environment. Put it in backend/.env or export GEMINI_API_KEY. Aborting.');
    process.exit(2);
  }

  console.log(`Reading corpus meta: ${corpusMeta}`);
  const corpusRows = parseCSV(corpusMeta);
  console.log(`Found ${corpusRows.length} corpus rows.`);

  console.log(`Reading queries meta: ${queriesMeta}`);
  const queryRows = parseCSV(queriesMeta);
  console.log(`Found ${queryRows.length} query rows.`);

  fs.mkdirSync(outDir, { recursive: true });

  try {
    console.log('Computing corpus embeddings with Gemini...');
    const corpusEmb = await embedTexts(corpusRows.map((r) => r.text), undefined, (c, t) => {
      console.log(`  corpus progress ${c}/${t}`);
    });
    const corpusOut = path.join(outDir, 'corpus_embeddings.json');
    fs.writeFileSync(corpusOut, JSON.stringify(corpusEmb));
    console.log(`Saved corpus embeddings to ${corpusOut}`);

    console.log('Computing query embeddings with Gemini...');
    const queryEmb = await embedTexts(queryRows.map((r) => r.text), undefined, (c, t) => {
      console.log(`  query progress ${c}/${t}`);
    });
    const queryOut = path.join(outDir, 'query_embeddings.json');
    fs.writeFileSync(queryOut, JSON.stringify(queryEmb));
    console.log(`Saved query embeddings to ${queryOut}`);

    const outputCsv = path.resolve(args.output || path.join(outDir, 'threshold_results.csv'));
    console.log('Running Python evaluator...');
    const pyArgs = [
      path.resolve(scriptsDir, 'evaluate_similarity_threshold.py'),
      '--corpus-meta', corpusMeta,
      '--corpus-emb', path.join(outDir, 'corpus_embeddings.json'),
      '--queries', queriesMeta,
      '--query-emb', path.join(outDir, 'query_embeddings.json'),
      '--output', outputCsv,
      '--plot'
    ];
    await runPythonEvaluator(pyArgs);
    console.log(`Evaluator finished; results at ${outputCsv}`);
  } catch (e: any) {
    console.error('Run failed:', e?.message ?? e);
    process.exit(1);
  }
}

main();
