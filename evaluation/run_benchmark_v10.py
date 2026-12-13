#!/usr/bin/env python
"""
Run GLM-OCR / PP-OCR on clean + perturbed (S1-S7) images, then score CER / WER.

Resumable: every prediction is appended to results/preds_<parser>.jsonl, so if the job
is killed you can submit it again and it continues where it stopped.

Settings come from environment variables (set them in front of the launch command):
    PARSERS=glmocr            glmocr | ppocr | glmocr,ppocr      (default glmocr)
    LIMIT=2                   only the first N images of every folder (quick trial)
    GLM_MAX_SIDE=2000         downscale larger images for GLM-OCR (same rule for clean + perturbed)
    GLM_DTYPE=auto            auto | fp16 | bf16 | fp32   (use fp32 if fp16 gives garbage)
    SCORE_ONLY=1              skip the OCR step, only (re)score the saved predictions
    MAX_NEW_TOKENS=2048       cap GLM-OCR output length (runaway repetition is the usual cause of slow images)
    SCENARIOS=S3,S5           only these scenarios (comma separated, any of S1..S7)
    LEVELS=mid                only the middle strength of every perturbation (about 1/3 of the images)
    PER_DATASET=100           fixed random subset of N clean images per dataset
    PPOCR_MODEL=mobile        PP-OCRv5 mobile detection+recognition models (smaller, faster)
    PPOCR_DEVICE=gpu:0        run PP-OCR on the GPU (needs PADDLE_GPU=1 in front of the launch command)
    PPOCR_ORIENT=0            switch off the text-line orientation classifier
"""
import os, re, sys, json, time, glob, zipfile
from collections import Counter
import pandas as pd

ME = os.environ.get('ME', '/123040021')
PROJECT = os.environ.get('PROJECT_DIR', f'{ME}/project')
OUT_DIR = f'{PROJECT}/results'
PARSERS_TO_RUN = [p for p in os.environ.get('PARSERS', 'glmocr').split(',') if p]
LIMIT = int(os.environ['LIMIT']) if os.environ.get('LIMIT') else None
GLM_MAX_SIDE = int(os.environ.get('GLM_MAX_SIDE', '2000'))
GLM_DTYPE = os.environ.get('GLM_DTYPE', 'auto')
MAX_NEW_TOKENS = int(os.environ.get('MAX_NEW_TOKENS', '4096'))
SCORE_ONLY = os.environ.get('SCORE_ONLY') == '1'
SCENARIOS = [x for x in os.environ.get('SCENARIOS', 'S1,S2,S3,S4,S5,S6,S7').split(',') if x]   # e.g. SCENARIOS=S3 to run only the glyph scenario
LEVELS = os.environ.get('LEVELS', 'all')                 # all | mid  (only the middle strength of every perturbation)
PER_DATASET = int(os.environ['PER_DATASET']) if os.environ.get('PER_DATASET') else None   # fixed random subset of images per dataset
PPOCR_MODEL = os.environ.get('PPOCR_MODEL', 'default')   # default | mobile (smaller/faster PP-OCRv5 models)
PPOCR_DEVICE = os.environ.get('PPOCR_DEVICE', 'cpu')       # cpu | gpu:0  (gpu needs the paddlepaddle-gpu build, see run.sh PADDLE_GPU=1)
PPOCR_ORIENT = os.environ.get('PPOCR_ORIENT', '1') == '1'  # text-line orientation classifier (PPOCR_ORIENT=0 is faster)
GT_ORDER = os.environ.get('GT_ORDER', 'both')        # both | annotation (same as Tesseract script) | reading

EXT = ('.png', '.jpg', '.jpeg')
DATASETS = ['cord', 'funsd', 'sroie']
COMBINED_RE = re.compile(r'^s([4-7])(?![0-9])', re.I)     # zip names that start with S4 / S5 / S6 / S7
os.makedirs(OUT_DIR, exist_ok=True)


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


# ----------------------------------------------------------------------------- 1. find the data
def extract_zips():
    """Unzip every *.zip in the project folder (once). Contents are found by structure, not by name."""
    for z in sorted(glob.glob(f'{PROJECT}/*.zip')):
        dest = f"{PROJECT}/extracted/{os.path.splitext(os.path.basename(z))[0]}"
        if os.path.exists(f'{dest}/.done'):
            continue
        log('extracting', z, f'({os.path.getsize(z) / 1e6:.1f} MB)')
        if not zipfile.is_zipfile(z):
            with open(z, 'rb') as fh:
                head = fh.read(8)
            log(f'!!! BAD ZIP, skipped: {z}  (first bytes {head!r}). Re-upload it, or re-create it as a real .zip '
                f'(a .rar/.7z/.tar renamed to .zip, or an incomplete upload, gives this error).')
            continue
        os.makedirs(dest, exist_ok=True)
        try:
            with zipfile.ZipFile(z) as zf:
                zf.extractall(dest)
        except (zipfile.BadZipFile, EOFError, OSError) as e:
            log(f'!!! COULD NOT EXTRACT {z}: {e}. The file is probably incomplete - re-upload it.')
            continue
        open(f'{dest}/.done', 'w').close()


def find_all(test, what):
    """All folders under PROJECT that match; never looks inside a match (zips may be split into parts)."""
    hits = []
    for dp, dn, _ in os.walk(PROJECT):
        dn[:] = sorted(d for d in dn if d != 'results')
        if os.path.basename(dp) == 'extracted':          # S4-S7 zips are scanned separately (scan_combined)
            dn[:] = [d for d in dn if not COMBINED_RE.match(d)]
        if test(dp, dn):
            hits.append(dp)
            dn[:] = []
    if not hits:
        sys.exit(f'ERROR: could not find the {what} folder under {PROJECT}')
    log(f'found {what}: {len(hits)} folder(s)')
    for h in hits:
        log('    ', h)
    return hits


def locate():
    def is_data(dp, dn):
        return (all(d in dn for d in DATASETS) and os.path.basename(dp).strip() != 'perturbed'
                and any(os.path.isdir(f'{dp}/cord/{x}') for x in ('image', 'images', 'json')))
    data = find_all(is_data, 'clean data')[0]
    def want(sc, test, what):       # only look for the scenarios that were asked for (SCENARIOS=...)
        if sc not in SCENARIOS:
            log(f'skipping {what}: {sc} not in SCENARIOS')
            return []
        return find_all(test, what)
    s1 = want('S1', lambda dp, dn: any(f'out_{d}' in dn for d in DATASETS), 'S1 (layout)')
    s2 = want('S2', lambda dp, dn: os.path.basename(dp).strip() == 'perturbed' and any(d in dn for d in DATASETS), 'S2 (visual)')
    s3 = want('S3', lambda dp, dn: any(re.match(r'perturbed_(CORD|FUNSD|SROIE)$', d) for d in dn), 'S3 (glyph)')
    return data, s1, s2, s3



def scan_combined(clean_index, rows):
    """S4-S7 (combined perturbations). Every zip named S4..S7 is extracted to extracted/<zip name>/.
    Layout inside is not assumed: the dataset is the path component that contains cord/funsd/sroie,
    the condition (level) is the remaining folder path, the clean original is matched by file name."""
    base = f'{PROJECT}/extracted'
    if not os.path.isdir(base):
        return
    by_ds = {}
    for (ds, stem), path in clean_index.items():
        by_ds.setdefault(ds, {})[stem] = path

    def match_clean(ds, stem):
        c = by_ds.get(ds, {})
        cands = [stem, re.sub(r'^test_', '', stem), re.sub(r'_perturbed$', '', stem),
                 re.sub(r'_perturbed$', '', re.sub(r'^test_', '', stem))]
        for x in cands:
            if x in c:
                return c[x]
        # fallback: the longest clean name that appears in the file name between non-alphanumeric characters
        best = None
        for k in c:
            if re.search(r'(?<![A-Za-z0-9])' + re.escape(k) + r'(?![A-Za-z0-9])', stem) and (best is None or len(k) > len(best)):
                best = k
        return c[best] if best else None

    for z in sorted(os.listdir(base)):
        m = COMBINED_RE.match(z)
        if not m or not os.path.isdir(f'{base}/{z}'):
            continue
        scen = 'S' + m.group(1)
        n_files = n_nods = 0
        for dp, dn, fn in os.walk(f'{base}/{z}'):
            dn[:] = sorted(dn)
            imgs = sorted(f for f in fn if f.lower().endswith(EXT))
            if not imgs:
                continue
            rel_parts = os.path.relpath(dp, f'{base}/{z}').split(os.sep)
            ds = next((d for part in rel_parts[::-1] for d in DATASETS if d in part.lower()), None)
            label = [re.sub(r'[_\- .]{2,}', '_', re.sub(r'(?i)cord|funsd|sroie|perturbed|^out', '', part)).strip('_- .')
                     for part in rel_parts if part != '.']
            label = '/'.join(x for x in label if x) or 'all'
            if LIMIT:
                imgs = imgs[:LIMIT]
            for f in imgs:
                d = ds or next((d for d in DATASETS if d in f.lower()), None)
                if d is None:
                    n_nods += 1
                    continue
                rows.append(dict(scenario=scen, dataset=d, perturbation='combined', level=label,
                                 clean=match_clean(d, os.path.splitext(f)[0]), pert=f'{dp}/{f}'))
                n_files += 1
        log(f'{scen}: {n_files} images found in {z}' + (f' ({n_nods} skipped: no dataset name in the path)' if n_nods else ''))


def build_manifest(data, s1, s2, s3):
    clean_index = {}
    for ds in DATASETS:                      # the image folder = the folder with most images under data/<ds>
        best, best_n = None, 0
        for dp, dn, fn in os.walk(f'{data}/{ds}'):
            n = sum(f.lower().endswith(EXT) for f in fn)
            if n > best_n:
                best, best_n = dp, n
        if best is None:
            sys.exit(f'ERROR: no images under {data}/{ds}; it contains: {os.listdir(f"{data}/{ds}")}')
        log(f'{ds}: {best_n} clean images in {best}')
        for f in os.listdir(best):
            if f.lower().endswith(EXT):
                clean_index[(ds, os.path.splitext(f)[0])] = f'{best}/{f}'
    log({ds: sum(1 for k in clean_index if k[0] == ds) for ds in DATASETS}, 'clean images (expect 100/50/347)')

    rows = []

    def scan(folder, scenario, ds, ptype, level, stem_fn=lambda s: s):
        files = sorted(f for f in os.listdir(folder) if f.lower().endswith(EXT))
        if LIMIT:
            files = files[:LIMIT]
        for f in files:
            rows.append(dict(scenario=scenario, dataset=ds, perturbation=ptype, level=level,
                             clean=clean_index.get((ds, stem_fn(os.path.splitext(f)[0]))),
                             pert=f'{folder}/{f}'))

    s3_stem = lambda s: re.sub(r'_perturbed$', '', re.sub(r'^test_', '', s))
    for root in s1:                                         # S1: out_<ds>/<DS>/<perturbation>/<level>/
        for ds in DATASETS:
            base = f'{root}/out_{ds}/{ds.upper()}'
            if not os.path.isdir(base):
                continue
            for ptype in sorted(os.listdir(base)):
                if os.path.isdir(f'{base}/{ptype}'):
                    for lvl in sorted(os.listdir(f'{base}/{ptype}')):
                        if os.path.isdir(f'{base}/{ptype}/{lvl}'):
                            scan(f'{base}/{ptype}/{lvl}', 'S1', ds, ptype, lvl)
    for root in s2:                                         # S2: perturbed/<ds>/s2_<type>_l<n>/
        for ds in DATASETS:
            if not os.path.isdir(f'{root}/{ds}'):
                continue
            for sub in sorted(os.listdir(f'{root}/{ds}')):
                m = re.match(r's2_([a-z]+)_(l\d)$', sub)
                if m and os.path.isdir(f'{root}/{ds}/{sub}'):
                    scan(f'{root}/{ds}/{sub}', 'S2', ds, m.group(1), m.group(2))
    for root in s3:                                         # S3: perturbed_<DS>[_low|_high]/
        for name in sorted(os.listdir(root)):
            m = re.match(r'perturbed_(CORD|FUNSD|SROIE)(?:_(low|high))?$', name)
            if m and os.path.isdir(f'{root}/{name}'):
                scan(f'{root}/{name}', 'S3', m.group(1).lower(), 'glyph', m.group(2) or 'base', s3_stem)

    scan_combined(clean_index, rows)

    m = pd.DataFrame(rows)
    bad = m[m['clean'].isna()]
    log(len(bad), 'perturbed images with NO clean match (dropped)', bad['pert'].head(5).tolist())
    m = m.dropna(subset=['clean'])
    n0 = len(m)
    m = m.drop_duplicates(['scenario', 'dataset', 'perturbation', 'level', 'clean']).reset_index(drop=True)
    if len(m) != n0:
        log(n0 - len(m), 'duplicate images (same file in two zips) ignored')
    m.groupby(['scenario', 'dataset', 'perturbation', 'level']).size().to_csv(f'{OUT_DIR}/manifest_counts.csv')
    log('TOTAL perturbed images:', len(m))
    return m, clean_index


# ----------------------------------------------------------------------------- 2. parsers
def strip_markdown(t):
    t = re.sub(r'```[a-zA-Z]*', '', t)
    t = re.sub(r'<[^>]+>', ' ', t)
    return re.sub(r'[|#*`]', ' ', t)


def load_glm():
    import torch
    from PIL import Image
    from transformers import AutoProcessor, GlmOcrForConditionalGeneration

    cuda = torch.cuda.is_available()
    cap = torch.cuda.get_device_capability()[0] if cuda else 0
    if GLM_DTYPE == 'auto':      # bf16 only natively on compute capability >= 8 (Ampere+); V100/T4/2080Ti -> fp16
        dt = torch.bfloat16 if cap >= 8 else (torch.float16 if cuda else torch.float32)
    else:
        dt = dict(fp16=torch.float16, bf16=torch.bfloat16, fp32=torch.float32)[GLM_DTYPE]
    log('GLM-OCR on', torch.cuda.get_device_name(0) if cuda else 'CPU (!)', 'dtype', dt,
        f'mem {torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GB' if cuda else '')

    proc = AutoProcessor.from_pretrained('zai-org/GLM-OCR')
    try:
        model = GlmOcrForConditionalGeneration.from_pretrained('zai-org/GLM-OCR', dtype=dt, device_map='auto')
    except TypeError:
        model = GlmOcrForConditionalGeneration.from_pretrained('zai-org/GLM-OCR', torch_dtype=dt, device_map='auto')
    model.eval()

    def once(path, max_side):
        img = Image.open(path).convert('RGB')
        if max_side and max(img.size) > max_side:
            s = max_side / max(img.size)
            img = img.resize((int(img.width * s), int(img.height * s)), Image.LANCZOS)
        msgs = [{'role': 'user', 'content': [{'type': 'image', 'image': img}, {'type': 'text', 'text': 'Text Recognition:'}]}]
        inputs = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True,
                                          return_dict=True, return_tensors='pt').to(model.device)
        inputs.pop('token_type_ids', None)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
        n_new = out.shape[-1] - inputs['input_ids'].shape[-1]
        text = proc.decode(out[0][inputs['input_ids'].shape[-1]:], skip_special_tokens=True)
        del inputs, out
        return strip_markdown(text), n_new

    def run(path):
        side = GLM_MAX_SIDE
        for attempt in range(4):
            try:
                text, n_new = once(path, side)
                if n_new >= MAX_NEW_TOKENS:
                    open(f'{OUT_DIR}/glm_hit_token_limit.txt', 'a').write(path + '\n')
                if side != GLM_MAX_SIDE:
                    open(f'{OUT_DIR}/glm_oom_resized.txt', 'a').write(f'{path}\t{side}\n')
                return text
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                side = int((side or 2000) * 0.7)
                log('OOM, retrying at max side', side, os.path.basename(path))
        raise RuntimeError('out of memory after retries')

    def wrapped(path):
        r = run(path)
        # if cuda:
        #     torch.cuda.empty_cache()
        return r
    return wrapped


def load_ppocr():
    import numpy as np
    from paddleocr import PaddleOCR
    kw = {}
    if PPOCR_MODEL == 'mobile':
        kw = dict(text_detection_model_name='PP-OCRv5_mobile_det', text_recognition_model_name='PP-OCRv5_mobile_rec')
    log('PP-OCR models:', PPOCR_MODEL, '| text-line orientation:', PPOCR_ORIENT)
    log('PP-OCR device:', PPOCR_DEVICE)
    ocr = PaddleOCR(lang='en', device=PPOCR_DEVICE, enable_mkldnn=False, cpu_threads=4,
                    use_doc_orientation_classify=False, use_doc_unwarping=False,
                    use_textline_orientation=PPOCR_ORIENT, **kw)

    def run(path):
        res = ocr.predict(path)[0]
        # group boxes into text lines by vertical overlap, then left->right (same rule as the ground truth).
        # Sorting by each box's top edge alone mis-orders boxes that sit on the same printed line.
        words = []
        for t, poly in zip(res['rec_texts'], res['rec_polys']):
            if str(t).strip():
                words.append((float(np.min(poly[:, 0])), float(np.min(poly[:, 1])),
                              float(np.max(poly[:, 0])), float(np.max(poly[:, 1])), t))
        return _lines_from_words(words)
    return run


# ----------------------------------------------------------------------------- 3. predict (cached)
def rel(p):
    return os.path.relpath(p, PROJECT)


def load_cache(name):
    cache, f = {}, f'{OUT_DIR}/preds_{name}.jsonl'
    if os.path.exists(f):
        for line in open(f, encoding='utf-8'):
            try:
                d = json.loads(line)
                cache[d['path']] = d['text']
            except Exception:
                pass
    return cache


def predict_all(name, fn, paths):
    cache = load_cache(name)
    todo = [p for p in paths if rel(p) not in cache]
    log(f'{name}: {len(cache)} already done, {len(todo)} to run')
    t0, errors, consec_errors = time.time(), 0, 0
    with open(f'{OUT_DIR}/preds_{name}.jsonl', 'a', encoding='utf-8') as f:
        for i, p in enumerate(todo, 1):
            try:
                text = fn(p)
            except Exception as e:
                errors += 1
                consec_errors += 1
                log('ERROR', rel(p), repr(e)[:200])
                open(f'{OUT_DIR}/errors_{name}.txt', 'a').write(f'{rel(p)}\t{repr(e)[:200]}\n')
                if consec_errors >= 5:
                    raise RuntimeError(f'{name}: aborting after {consec_errors} consecutive errors (last: {e!r})')
                continue
            consec_errors = 0
            f.write(json.dumps({'path': rel(p), 'text': text}, ensure_ascii=False) + '\n')
            f.flush()
            if i % 25 == 0 or i == len(todo):
                el = time.time() - t0
                log(f'{name}: {i}/{len(todo)}  {el / i:.1f}s/img  ETA {(len(todo) - i) * el / i / 60:.0f} min  errors {errors}')
    log(f'{name} finished, {errors} errors')


# ----------------------------------------------------------------------------- 4. score
def _lines_from_words(words):
    """words: [(x0, y0, x1, y1, text)] -> lines of text in reading order (top->bottom, left->right)."""
    lines = []
    for w in sorted(words, key=lambda w: (w[1] + w[3]) / 2):
        yc, h = (w[1] + w[3]) / 2, max(w[3] - w[1], 1)
        for ln in lines:
            if abs(yc - ln['yc']) < 0.5 * max(h, ln['h']):
                ln['w'].append(w)
                ln['yc'] += (yc - ln['yc']) / len(ln['w'])
                break
        else:
            lines.append(dict(yc=yc, h=h, w=[w]))
    lines.sort(key=lambda l: l['yc'])
    return '\n'.join(' '.join(w[4] for w in sorted(l['w'], key=lambda w: w[0])) for l in lines)


def read_gt(dataset, clean_path):
    base = os.path.splitext(os.path.basename(clean_path))[0]
    d = str(dataset).lower()
    root = os.path.dirname(clean_path)                         # walk up to .../data/<dataset>
    while os.path.basename(root).lower() != d and os.path.dirname(root) != root:
        root = os.path.dirname(root)
    if d == 'sroie':
        lines, words = [], []
        for l in open(f'{root}/box/{base}.txt', encoding='utf-8', errors='ignore'):
            parts = l.strip().split(',', 8)
            if len(parts) == 9:
                txt = parts[8].strip()
                if not txt:
                    continue
                lines.append(txt)
                try:
                    xs = [float(parts[i]) for i in (0, 2, 4, 6)]
                    ys = [float(parts[i]) for i in (1, 3, 5, 7)]
                    words.append((min(xs), min(ys), max(xs), max(ys), txt))
                except ValueError:
                    pass
        if GT_ORDER == 'annotation' or len(words) != len(lines) or not words:
            return '\n'.join(lines)
        return _lines_from_words(words)
    if d == 'cord':
        j = json.load(open(f'{root}/json/{base}.json', encoding='utf-8'))
        if GT_ORDER == 'annotation':
            return '\n'.join(' '.join(w['text'] for w in ln['words']) for ln in j['valid_line'])
        # valid_line is grouped by field category, NOT by position. Rebuild reading order:
        # words of the same row_id are one printed line; order lines by vertical position, words by x.
        try:
            rows = {}
            for k, ln in enumerate(j['valid_line']):
                for w in ln['words']:
                    rows.setdefault(w.get('row_id', f'{k}_{id(w)}'), []).append(w)
            def yc(w): return (w['quad']['y1'] + w['quad']['y3']) / 2
            ordered = sorted(rows.values(), key=lambda ws: sum(yc(w) for w in ws) / len(ws))
            return '\n'.join(' '.join(w['text'] for w in sorted(ws, key=lambda w: w['quad']['x1'])) for ws in ordered)
        except (KeyError, TypeError):       # no word positions in this file -> annotation order
            return '\n'.join(' '.join(w['text'] for w in ln['words']) for ln in j['valid_line'])
    if d == 'funsd':
        j = json.load(open(f'{root}/json/{base}.json', encoding='utf-8'))
        if GT_ORDER == 'annotation':
            return '\n'.join(f['text'] for f in j['form'])
        words = []
        for ent in j['form']:
            ws = [w for w in ent.get('words', []) if 'box' in w and str(w.get('text', '')).strip()]
            if ws:
                words += [(*w['box'], w['text']) for w in ws]
            elif 'box' in ent and ent.get('text', '').strip():
                words.append((*ent['box'], ent['text']))
        return _lines_from_words(words) if words else '\n'.join(f['text'] for f in j['form'])
    raise ValueError(dataset)


try:
    from rapidfuzz.distance import Levenshtein as _Lev

    def edit_distance(a, b):
        return _Lev.distance(a, b)
except ImportError:                       # slow pure-python fallback (same as eval_tesseract.py)
    def edit_distance(a, b):
        if len(a) < len(b):
            a, b = b, a
        prev = list(range(len(b) + 1))
        for i, ca in enumerate(a, 1):
            cur = [i]
            for j, cb in enumerate(b, 1):
                cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
            prev = cur
        return prev[-1]


def normalize(s):
    """Identical to normalize_text() in eval_tesseract.py: collapse whitespace only (NO lowercasing)."""
    return re.sub(r"\s+", " ", s).strip()


def score(pred, gt):
    """CER / WER exactly as in eval_tesseract.py (edit distance / reference length)."""
    p, g = normalize(pred), normalize(gt)
    if not g:
        return None, None
    cer = edit_distance(g, p) / max(1, len(g))
    wer = edit_distance(g.split(), p.split()) / max(1, len(g.split()))
    return cer, wer


def bow_err(pred, gt):
    """1 - token F1: ignores word order / line breaks (separates reading-order errors from misreads)."""
    p, g = Counter(normalize(pred).split()), Counter(normalize(gt).split())
    if not g:
        return None
    ov = sum((p & g).values())
    if ov == 0:
        return 1.0
    prec, rec = ov / sum(p.values()), ov / sum(g.values())
    return 1 - 2 * prec * rec / (prec + rec)


def score_all(manifest, names, suffix=''):
    gts, rows = {}, []
    for name in names:
        cache = load_cache(name)
        for r in manifest.itertuples():
            if rel(r.clean) not in cache or rel(r.pert) not in cache:
                continue
            gt = gts.setdefault(r.clean, read_gt(r.dataset, r.clean))
            c_cer, c_wer = score(cache[rel(r.clean)], gt)
            p_cer, p_wer = score(cache[rel(r.pert)], gt)
            if c_cer is None:
                continue
            c_b, p_b = bow_err(cache[rel(r.clean)], gt), bow_err(cache[rel(r.pert)], gt)
            rows.append(dict(parser=name, scenario=r.scenario, dataset=r.dataset, perturbation=r.perturbation,
                             level=r.level, clean=rel(r.clean), pert=rel(r.pert),
                             clean_cer=c_cer, clean_wer=c_wer, pert_cer=p_cer, pert_wer=p_wer,
                             dCER=p_cer - c_cer, dWER=p_wer - c_wer,
                             clean_bow=c_b, pert_bow=p_b, dBOW=p_b - c_b))
    res = pd.DataFrame(rows)
    if res.empty:
        log('no scored pairs yet')
        return
    # CER/WER have no upper bound: one runaway generation (a long run of repeated characters) can reach
    # several thousand percent and dominate a mean. So besides the plain numbers we also give
    #   *_cap : every per-image CER/WER capped at 100 %  (mean of min(x, 1))
    #   *_med : the median over images
    #   n_bad : image pairs where the clean or the perturbed output has CER > 100 %
    for c in ('clean_cer', 'pert_cer', 'clean_wer', 'pert_wer'):
        res[c + '_c'] = res[c].clip(upper=1.0)
    res['dCER_c'] = res['pert_cer_c'] - res['clean_cer_c']
    res['dWER_c'] = res['pert_wer_c'] - res['clean_wer_c']
    res['bad'] = (res['clean_cer'] > 1) | (res['pert_cer'] > 1)
    res.to_csv(f'{OUT_DIR}/scores{suffix}.csv', index=False)
    clean = res.drop_duplicates(['parser', 'clean'])
    t6 = clean.groupby(['parser', 'dataset']).agg(
        clean_cer=('clean_cer', 'mean'), clean_cer_cap=('clean_cer_c', 'mean'), clean_cer_med=('clean_cer', 'median'),
        clean_wer=('clean_wer', 'mean'), clean_wer_cap=('clean_wer_c', 'mean'), clean_bow=('clean_bow', 'mean')
    ).mul(100).round(2)
    t7 = res.pivot_table(index='scenario', columns='parser', values='dCER', aggfunc='mean').mul(100).round(2)
    t7c = res.pivot_table(index='scenario', columns='parser', values='dCER_c', aggfunc='mean').mul(100).round(2)
    brk = res.groupby(['scenario', 'perturbation', 'level', 'parser']).agg(
        n=('dCER', 'size'), n_bad=('bad', 'sum'),
        dCER=('dCER', 'mean'), dCER_cap=('dCER_c', 'mean'), dCER_med=('dCER', 'median'),
        dWER=('dWER', 'mean'), dWER_cap=('dWER_c', 'mean'), dBOW=('dBOW', 'mean'))
    for c in brk.columns:
        if c not in ('n', 'n_bad'):
            brk[c] = (brk[c] * 100).round(2)
    t6.to_csv(f'{OUT_DIR}/table6_clean{suffix}.csv'); t7.to_csv(f'{OUT_DIR}/table7_dCER{suffix}.csv')
    t7c.to_csv(f'{OUT_DIR}/table7_dCER_cap{suffix}.csv'); brk.to_csv(f'{OUT_DIR}/breakdown{suffix}.csv')
    res.sort_values('dCER', ascending=False).head(30).to_csv(f'{OUT_DIR}/worst30{suffix}.csv', index=False)
    print(f'\n===== ground truth order: {GT_ORDER} =====')
    print('\nTable 6 - clean baseline (%)  [_cap = per-image error capped at 100%, _med = median]\n', t6.to_string())
    print('\nTable 7 - mean dCER (%), plain\n', t7.to_string())
    print('\nTable 7 - mean dCER (%), per-image CER capped at 100%\n', t7c.to_string())
    print('\nBreakdown (%)  [n_bad = pairs with CER > 100%]\n', brk.to_string(), flush=True)


# ----------------------------------------------------------------------------- main
def main():
    global GT_ORDER
    log(f'run_benchmark_v10.py (GT order: {GT_ORDER}, levels: {LEVELS}, per-dataset: {PER_DATASET}, max tokens: {MAX_NEW_TOKENS}, max side: {GLM_MAX_SIDE})')
    extract_zips()
    data, s1, s2, s3 = locate()
    manifest, clean_index = build_manifest(data, s1, s2, s3)

    manifest = manifest[manifest['scenario'].isin(SCENARIOS)].reset_index(drop=True)
    log('scenarios:', SCENARIOS, '->', len(manifest), 'perturbed images')
    if LEVELS == 'mid':          # keep only the middle strength of each perturbation ('base' for glyph)
        kept = []
        for _, g in manifest.groupby(['scenario', 'dataset', 'perturbation']):
            lv = sorted(g['level'].unique())
            kept.append(g[g['level'] == ('base' if 'base' in lv else lv[len(lv) // 2])])
        manifest = pd.concat(kept).reset_index(drop=True)
        log('LEVELS=mid ->', len(manifest), 'perturbed images;', manifest.groupby(['scenario', 'level']).size().to_dict())
    if PER_DATASET:              # fixed random subset (seed 0): the same images for every parser and every scenario
        import random
        keep = set()
        for ds in DATASETS:
            paths = sorted(p for (d, _), p in clean_index.items() if d == ds)
            random.Random(0).shuffle(paths)
            keep.update(paths[:PER_DATASET])
        manifest = manifest[manifest['clean'].isin(keep)].reset_index(drop=True)
        clean_index = {k: v for k, v in clean_index.items() if v in keep}
        log(f'PER_DATASET={PER_DATASET} ->', len(clean_index), 'clean and', len(manifest), 'perturbed images')
    clean_paths = list(dict.fromkeys(list(manifest['clean']) if LIMIT else list(clean_index.values())))
    all_paths = clean_paths + [p for p in dict.fromkeys(manifest['pert']) if p not in set(clean_paths)]
    log(len(clean_paths), 'clean +', len(all_paths) - len(clean_paths), 'perturbed =', len(all_paths), 'images per parser')

    if not SCORE_ONLY:
        for name in PARSERS_TO_RUN:
            fn = {'glmocr': load_glm, 'ppocr': load_ppocr}[name]()
            predict_all(name, fn, all_paths)
    for mode in (['annotation', 'reading'] if GT_ORDER == 'both' else [GT_ORDER]):
        GT_ORDER = mode
        score_all(manifest, PARSERS_TO_RUN, suffix=f'_{mode}')
    log('done')


if __name__ == '__main__':
    main()
