"""Read-only, loopback-only viewer for allowlisted FACADE experiment records."""
import argparse
import csv
import hashlib
import json
import math
import mimetypes
import random
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

WEB = Path(__file__).resolve().parent
ROOT = WEB.parent
SOURCES = [ROOT / 'outputs/embodied_ego_e3_allseeds', ROOT / 'outputs/embodied_ego_b_e3']
DATA = {'embodied_ego': ROOT / 'data/embodied-ego', 'embodied_ego_b': ROOT / 'data/embodied-ego-b'}
METHODS = {'facade': 'FACADE', 'baseline_a': '独立 LoRA', 'baseline_b': '单共享 LoRA', 'linear_probe': 'Linear Probe', 'dual_lora': 'DualLoRA', 'inflora': 'InfLoRA'}


def clean(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, str) and value in ('NaN', 'Infinity', '-Infinity'):
        return None
    if isinstance(value, list):
        return [clean(v) for v in value]
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    return value


def paths():
    for folder in SOURCES:
        for p in sorted(folder.glob('seed*.json')):
            if p.is_file():
                yield p
        for p in sorted(folder.glob('seed*/result.json')):
            if p.is_file():
                yield p


def record_id(path):
    return hashlib.sha256(str(path.relative_to(ROOT)).encode()).hexdigest()[:16]


def locate(rid):
    for p in paths():
        if record_id(p) == rid:
            return p
    raise FileNotFoundError('实验记录不存在，请刷新记录列表。')


def load(path):
    obj = clean(json.loads(path.read_text(encoding='utf-8-sig')))
    if not isinstance(obj, dict):
        raise ValueError('实验记录必须是 JSON 对象。')
    config = obj.get('config', {})
    results = obj.get('results', {})
    if not isinstance(config, dict) or not isinstance(results, dict) or len(results) != 1:
        raise ValueError('记录结构不支持：需要一个方法结果及 config。')
    method, result = next(iter(results.items()))
    if not isinstance(result, dict):
        raise ValueError('方法结果必须是对象。')
    for field in ('alignment_records', 'promotion_records'):
        events = result.get(field, [])
        if not isinstance(events, list) or any(not isinstance(e, dict) for e in events):
            raise ValueError(f'{field} 必须为事件对象列表。')
    for event in result.get('alignment_records', []):
        if not all(isinstance(event.get(k), str) for k in ('layer_name', 'local_component_id', 'shared_component_id')) or not isinstance(event.get('task_id'), int):
            raise ValueError('匹配事件缺少有效的任务、层或组件标识。')
    matrix = result.get('accuracy_matrix')
    if not isinstance(matrix, list) or not matrix or not all(isinstance(row, list) for row in matrix):
        raise ValueError('缺少有效准确率矩阵。')
    if any(v is not None and (not isinstance(v, (int, float)) or isinstance(v, bool) or not 0 <= v <= 1) for row in matrix for v in row):
        raise ValueError('准确率矩阵含无效数值。')
    num_tasks = obj.get('num_tasks', config.get('num_tasks'))
    if not isinstance(num_tasks, int) or num_tasks < 1 or num_tasks > 1000:
        raise ValueError('任务数量无效。')
    if len(matrix) > num_tasks or any(len(row) > num_tasks for row in matrix):
        raise ValueError('准确率矩阵与任务数量不符。')
    shared, private = result.get('shared_components'), result.get('private_components')
    total = shared + private if isinstance(shared, (int, float)) and isinstance(private, (int, float)) else None
    return {'id': record_id(path), 'source': path.relative_to(ROOT).as_posix(),
            'modified': datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat(),
            'dataset': obj.get('dataset', config.get('dataset')), 'method': method,
            'methodName': METHODS.get(method, method), 'seed': config.get('seed'),
            'numTasks': num_tasks, 'classesPerTask': obj.get('classes_per_task', config.get('classes_per_task')),
            'model': obj.get('model'), 'pretrained': obj.get('pretrained'), 'config': config,
            'result': result, 'totalComponents': total, 'status': 'available',
            'protocol': 'task-incremental / known-task-id', 'samplePredictions': False,
            'complete': len(matrix) == num_tasks and len(matrix[-1]) == num_tasks and all(v is not None for v in matrix[-1])}


def index():
    records = []
    for p in paths():
        try:
            r = load(p)
            records.append({k: v for k, v in r.items() if k not in ('result', 'config')})
        except (ValueError, TypeError, KeyError, OSError) as e:
            records.append({'id': record_id(p), 'source': p.relative_to(ROOT).as_posix(), 'status': 'invalid', 'error': str(e)})
    return {'records': records, 'sources': [p.relative_to(ROOT).as_posix() for p in SOURCES], 'mode': 'read-only'}


def task_map(record):
    config = record['config']
    root = DATA.get(record['dataset'])
    if root is None:
        raise ValueError('该数据集的类别映射尚未支持。')
    configured = (ROOT / str(config.get('data_root', '')).replace('\\', '/')).resolve()
    if configured != root.resolve():
        raise ValueError('记录的数据路径与已核验的数据目录不一致。')
    if (root / 'train').exists():
        raise ValueError('发现 ImageFolder 数据布局；此版本仅核验 manifest 布局。')
    with (root / 'manifest.csv').open(encoding='utf-8-sig', newline='') as f:
        rows = [{k.strip().lower(): v.strip() for k, v in row.items()} for row in csv.DictReader(f)]
    train = sorted({r['label'] for r in rows if r['split'].lower() == 'train'})
    test = {r['label'] for r in rows if r['split'].lower() in ('test', 'val')}
    if set(train) != test or not train:
        raise ValueError('训练与测试类别不一致，无法确认任务映射。')
    n, per = record['numTasks'], record['classesPerTask']
    if not isinstance(per, int) or per < 1 or n * per > len(train):
        raise ValueError('任务类别数与清单不符。')
    order = list(range(len(train)))
    random.Random(config['seed']).shuffle(order)
    limit = config.get('max_test_per_class')
    tasks = []
    for i in range(n):
        labels = [train[j] for j in order[i*per:(i+1)*per]]
        samples = []
        for label in labels:
            subset = [r for r in rows if r['label'] == label and r['split'].lower() in ('test', 'val')]
            if limit is not None:
                subset = subset[:int(limit)]
            for row in subset:
                samples.append({'index': len(samples), 'label': label, 'path': row['path']})
        tasks.append({'id': i, 'labels': labels, 'samples': samples, 'sampleCount': len(samples)})
    return tasks


def detail(rid):
    r = load(locate(rid))
    try:
        r['tasks'] = task_map(r)
        r['mapping'] = {'verified': True, 'source': 'experiment.py: build_embodied_ego / limited_indices; local manifest.csv',
                        'note': '按当前代码与本地清单重建；原始运行未保存清单校验值。'}
    except (ValueError, OSError, KeyError, TypeError) as e:
        r['tasks'] = [{'id': i, 'labels': [], 'samples': [], 'sampleCount': 0} for i in range(r['numTasks'])]
        r['mapping'] = {'verified': False, 'error': str(e)}
    return r


COMPARE_KEYS = ['dataset', 'data_root', 'seed', 'num_tasks', 'classes_per_task', 'epochs', 'batch_size',
                'lr', 'weight_decay', 'rank', 'alpha', 'max_train_per_class', 'max_test_per_class',
                'train_head', 'freeze_head', 'no_pretrained']


def compare(a, b):
    differences = []
    for key in COMPARE_KEYS:
        av, bv = a['config'].get(key), b['config'].get(key)
        if key == 'data_root':
            av, bv = str(av).replace('\\', '/'), str(bv).replace('\\', '/')
        if av != bv or key not in a['config'] or key not in b['config']:
            differences.append({'field': key, 'left': av, 'right': bv})
    for key in ('model', 'pretrained', 'protocol'):
        if a.get(key) != b.get(key) or a.get(key) is None:
            differences.append({'field': key, 'left': a.get(key), 'right': b.get(key)})
    if not a['mapping']['verified'] or not b['mapping']['verified']:
        differences.append({'field': 'task_mapping', 'left': a['mapping'], 'right': b['mapping']})
    compatible = not differences
    if not a.get('complete') or not b.get('complete'):
        differences.append({'field': 'final_evaluation', 'left': a.get('complete'), 'right': b.get('complete')})
        compatible = False
    at, bt = a['totalComponents'], b['totalComponents']
    aa, ba = a['result'].get('average_accuracy'), b['result'].get('average_accuracy')
    return {'compatible': compatible, 'differences': differences, 'left': a['id'], 'right': b['id'],
            'sources': [a['source'], b['source']], 'scope': 'final-evaluation',
            'componentReduction': (1-at/bt) if compatible and isinstance(at, (int,float)) and isinstance(bt,(int,float)) and bt > 0 else None,
            'accuracyDifferencePoints': (aa-ba)*100 if compatible and isinstance(aa,(int,float)) and isinstance(ba,(int,float)) else None,
            'leftComponents': at, 'rightComponents': bt,
            'note': '组件比例仅计推理适配器；不等于整机内存。当前清单未保存历史校验值。'}


class Handler(BaseHTTPRequestHandler):
    def send(self, status, body, content_type='application/json; charset=utf-8'):
        if not isinstance(body, bytes):
            body = json.dumps(clean(body), ensure_ascii=False, allow_nan=False).encode('utf-8')
        self.send_response(status)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        url = urlsplit(self.path)
        q = parse_qs(url.query)
        get = lambda name: q.get(name, [''])[0]
        try:
            if url.path == '/api/records':
                return self.send(200, index())
            if url.path == '/api/record':
                return self.send(200, detail(get('id')))
            if url.path == '/api/compare':
                return self.send(200, compare(detail(get('left')), detail(get('right'))))
            if url.path == '/api/sample':
                r = detail(get('record'))
                ti, si = int(get('task')), int(get('sample'))
                if ti < 0 or si < 0 or not r['mapping']['verified']:
                    raise ValueError('样本索引或映射无效。')
                row = r['tasks'][ti]['samples'][si]
                root = DATA[r['dataset']].resolve()
                path = (root / row['path']).resolve()
                if not path.is_relative_to(root) or path.suffix.lower() not in ('.jpg', '.jpeg', '.png'):
                    raise ValueError('不允许读取此样本路径。')
                return self.send(200, path.read_bytes(), mimetypes.guess_type(path.name)[0])
            rel = unquote(url.path).lstrip('/') or 'index.html'
            path = (WEB / rel).resolve()
            if path.is_dir():
                path /= 'index.html'
            if not path.is_relative_to(WEB) or path.suffix.lower() not in ('.html', '.css', '.js', '.svg', '.jpg', '.png') or 'screenshots' in path.parts:
                return self.send(403, {'error': '路径不在可访问范围内。'})
            return self.send(200, path.read_bytes(), mimetypes.guess_type(path.name)[0] or 'application/octet-stream')
        except (FileNotFoundError, IndexError):
            self.send(404, {'error': '记录或样本文件不存在，请刷新列表或选择其他样本。'})
        except (ValueError, KeyError, TypeError, OSError) as e:
            self.send(422, {'error': str(e)})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=8765)
    args = parser.parse_args()
    print(f'FACADE workspace: http://127.0.0.1:{args.port}', flush=True)
    ThreadingHTTPServer(('127.0.0.1', args.port), Handler).serve_forever()
