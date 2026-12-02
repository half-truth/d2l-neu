# 从网络爬取中提取文档
:label:`sec_lm_crawl`

在浏览器中打开一篇新闻文章，你看到的是文章。服务器发送的页面包含更多内容：一个导航菜单、一个 cookie 横幅、一列相关链接、一个法律声明的页脚，以及文章中可能存在的表格或代码块。:numref:`chap_lm_pretrained` 的模型主要在这些页面上训练，而网络并不以文本形式出现。必须有什么东西来决定页面的哪一部分是文档。

那个东西是一个*提取器*（extractor），一个将页面的 HTML 转换为纯文本的程序，它的决定是最终的。它丢弃的段落，无论我们训练多久，模型都永远看不到。它保留的菜单，模型会当作有人以散文形式写出来的内容来学习。提取在任何过滤器、去重或分词器有发言权之前，就决定了模型能学到什么。

本节跟随 Common Crawl 的一个归档文件——几乎每个开放预训练语料库背后的公开爬取——从原始字节到有清单的文档，任何人都可以用清单重建它们。在这个过程中，我们将三个提取器与 Common Crawl 随其归档发布的文本进行比较，并对每个幸存的文档识别语言、规范化字符和移除电子邮件地址。我们的参考是 FineWeb :cite:`Penedo.Kydlicek.BenAllal.ea.2024`，一个从同一归档文件构建并发布语料库，因此我们保留的每条记录都有一个生产流水线的文本与我们的并列。

```{.python .input #crawl-imports}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #crawl-extras}
%%tab pytorch
import collections
import concurrent.futures
import gzip
import hashlib
import importlib.metadata
import io
import itertools
import json
import multiprocessing
import os
import pathlib
import re
import textwrap
import unicodedata
import warnings
import pandas as pd
from warcio.archiveiterator import ArchiveIterator
```

下面所有步骤在 CPU 上几分钟内完成；首次运行还会下载 256 MiB 的归档文件及其 102 MB 的文本文件。在固定的字节和包版本下，每个步骤都是确定性的，最后一个单元格会核对每个数字与注册副本是否一致。设置 `D2L_RERUN` 可以让运行写入指定结果文件的新副本。

```{.python .input #crawl-config}
%%tab pytorch
CRAWL_MIB = 256  # bytes of the pinned WARC range read (multiple of 16)
LID_MIN = 0.65   # FineWeb's English threshold on the fastText score
N_WORKERS = min(8, os.cpu_count())
OFFLINE = os.environ.get('D2L_OFFLINE') == '1'  # only verified local bytes
ARTIFACTS = {  # name: (registered key, file a regeneration writes)
    'pin': ('lm-cc-warc-256m-v1', 'lm-cc-warc-256m-v1.pin.json'),
    'c0': ('lm-c0-docs-v1', 'lm-c0-docs-v1.jsonl.gz'),
    'crawl-results': ('lm-data-crawl-results-v1',
                      'lm-data-crawl-results-v1.json')}
RERUN = d2l.lm_rerun(ARTIFACTS)
print(f'CRAWL_MIB={CRAWL_MIB}, LID_MIN={LID_MIN}, N_WORKERS={N_WORKERS}, '
      f'OFFLINE={OFFLINE}, writing: {", ".join(sorted(RERUN)) or "none"}')
```

注册表不包含任何 Common Crawl 的字节。条目 `lm-cc-warc-256m-v1` 是一个*固定引用*（pin）：归档的 URL、我们读取的字节范围，以及该范围内每个 16 MiB 块的 SHA-256 哈希值。这些字节来自 Common Crawl 的服务器并保留在本地缓存中：Common Crawl 不为它所归档的页面授予许可。本书仅发布我们范围内记录的 FineWeb 文本（在 FineWeb 的 ODC-By 许可下）以及计数、偏移量和哈希文件。第二个单元格按修订版本固定了整个章节的数据集和模型。

```{.python .input #crawl-data-hub}
%%tab pytorch
#@save
d2l.DATA_HUB['lm-cc-warc-256m-v1'] = (  # pin only: URLs, sizes, SHA-256s
    d2l.LM_DATA_URL + 'lm-cc-warc-256m-v1.pin.json',
    '9444225da3dd569d00b801ad9ae1455431dc1b01')
d2l.DATA_HUB['lid.176.ftz'] = (  # fastText, 176 languages, CC BY-SA 3.0
    'https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.ftz',
    '86d1b630ba55a5040231eda9fe24a7befdc411f2')
d2l.DATA_HUB['lm-data-fineweb-ref-v1'] = (  # FineWeb rows of the range, ODC-By
    d2l.LM_DATA_URL + 'lm-data-fineweb-ref-v1.parquet',
    '45d4bbfee8c77d9f7d8955de9d03933254c77aaf')
d2l.DATA_HUB['lm-c0-docs-v1'] = (  # c0 rows: ids, offsets, hashes; no text
    d2l.LM_DATA_URL + 'lm-c0-docs-v1.jsonl.gz',
    '90120ce99b35b51e0e77da6f2c94f2a5f3e5f24c')
d2l.DATA_HUB['lm-data-crawl-results-v1'] = (  # the section's measured values
    d2l.LM_DATA_URL + 'lm-data-crawl-results-v1.json',
    '92c91643a63f00e8e1cd666cad58e22c18eeb43c')
```

```{.python .input #crawl-sources}
%%tab pytorch
#@save
LM_DATA_SOURCES = {  # name: (kind, Hub repository, revision, licence)
    'fineweb': ('dataset', 'HuggingFaceFW/fineweb',
                '9bb295ddab0e05d785b879661af7260fed5140fc', 'odc-by'),
    'fineweb-edu': ('dataset', 'HuggingFaceFW/fineweb-edu',
                    '87f09149ef4734204d70ed1d046ddc9ca3f2b8f9', 'odc-by'),
    'fineweb-2': ('dataset', 'HuggingFaceFW/fineweb-2',
                  'af9c13333eb981300149d5ca60a8e9d659b276b9', 'odc-by'),
    'edu-annotations': ('dataset', 'HuggingFaceFW/fineweb-edu-llama3-annotations',
                        '72df4c92fb1b48beceb16016e8f695ec40a6c3a5', 'odc-by'),
    'finemath': ('dataset', 'HuggingFaceTB/finemath',
                 'e92b25a616738fe95dc186b64dfb19f9c8525594', 'odc-by'),
    'codeparrot-clean': ('dataset', 'codeparrot/codeparrot-clean',
                         '35a59fb025bc0a102f7d96eac09d145b896d487b', 'per-file'),
    'belebele': ('dataset', 'facebook/belebele',
                 '7899cdfa4e1e0d733fd77c848e2c273cb1d32be2', 'cc-by-sa-4.0'),
    'cosmopedia': ('dataset', 'HuggingFaceTB/cosmopedia',
                   '0ae6ec63f91742bd2d1eaef4f02232c55d719385', 'apache-2.0'),
    'mmlu': ('dataset', 'cais/mmlu',
             'c30699e8356da336a370243923dbaf21066bb9fe', 'mit'),
    'fineweb-edu-classifier': ('model', 'HuggingFaceFW/fineweb-edu-classifier',
                               '284663cbb2dabf9bda30d8f8cc49601251ee1631',
                               'apache-2.0')}
```

## 爬取归档
:label:`subsec_lm_crawl_warc`

自 2008 年以来，Common Crawl 反复爬取网络，近期大约每两个月一次，每次数十亿个页面。它将每次爬取以数万份 WARC 格式（Web ARChive，网络归档社区的标准）的归档文件发布。一个 WARC 文件是一系列*记录*，每次抓取留下三条记录。`request` 记录保存爬虫发送的 HTTP 请求，`response` 记录保存服务器的完整回复（头部和正文），`metadata` 记录保存爬虫关于抓取的笔记。开头的一条 `warcinfo` 记录描述爬取本身。每条记录以一个头部开始，其中包含唯一的记录 id、URL、日期和后续内容的长度。

Common Crawl 从每个 WARC 文件派生出另外两种。WAT 文件以 JSON 的形式保存每个页面的元数据和链接，WET 文件在 `conversion` 记录中保存纯文本，每条记录通过 `WARC-Refers-To` 头部指回其对应的 response。WET 文件的大小约为其 WARC 文件的十分之一，是从爬取中获取文本的最廉价方式。早期的一些语料库使用了它。我们将看到它保留了什么。

一个设计决策使该格式易于采样。每条记录压缩为其独立的 gzip 成员，而 gzip 文件可以是成员的拼接，因此解压可以在任意成员边界处开始。一个向服务器请求前 $n$ 字节的 HTTP `Range` 请求的客户端会获得一串完整的记录，随后是被截断的一个成员。该成员必须计数并丢弃，绝不解析为半条记录。`iter_warc` 执行此操作。它逐成员解压，解析每条记录的 WARC 头部（对于 response，则是 HTTP 状态行和头部），并在 `stats` 中计数每种记录类型。

```{.python .input #crawl-warc-def}
%%tab pytorch
#@save
WarcRecord = collections.namedtuple(
    'WarcRecord', 'id type url date status mime offset length headers body')

#@save
def iter_warc(source, n_bytes=None, types=('response',), *, stats=None):
    """Yield the WARC records of the given types (None: all) from a local
    path or a URL, reading only the first n_bytes (a Range request for a
    URL). Each gzip member is decompressed on its own; offset and length
    are the member's compressed byte range. A member cut off by the end of
    the input is not yielded: it is counted in stats['truncated'], beside
    one count per record type (stats is a dict the caller passes)."""
    for offset, length, raw in d2l._gzip_members(
            d2l._warc_chunks(source, n_bytes)):
        if raw is None:
            if stats is not None:
                stats['truncated'] = stats.get('truncated', 0) + 1
            continue
        rec = d2l._warc_parse(raw, offset, length)
        if stats is not None:
            stats[rec.type] = stats.get(rec.type, 0) + 1
        if types is None or rec.type in types:
            yield rec
```

`fetch_warc_range` 读取固定引用，逐块请求字节，在将每个 16 MiB 块写入缓存前对照其哈希进行校验。因此较短的前缀可以独立校验，中断的下载从第一个缺失的块处恢复。在 `D2L_OFFLINE=1` 下，该函数仅使用已验证的本地副本，否则停止并给出获取指令。

```{.python .input #crawl-fetch-def}
%%tab pytorch
#@save
def fetch_warc_range(pin='lm-cc-warc-256m-v1', n_bytes=None, cache_dir=None,
                     *, which='warc'):
    """Local path of the pinned Common Crawl bytes: which='warc' gives the
    first n_bytes of the pinned range (a multiple of the 16 MiB block; None
    for the whole range), fetched with Range requests and checked block by
    block against the pin's SHA-256s; which='wet' gives the whole WET file
    of the same segment, checked as one file. With D2L_OFFLINE=1 only a
    verified local copy is used. The bytes stay in cache_dir (default
    ../data/lm/cc); they are never committed or uploaded."""
    import pathlib
    with open(d2l.download_keyed(pin)) as f:
        spec = json.load(f)
    cache = pathlib.Path(cache_dir or os.path.join('..', 'data', 'lm', 'cc'))
    cache.mkdir(parents=True, exist_ok=True)
    offline = os.environ.get('D2L_OFFLINE') == '1'
    if which == 'wet':
        if n_bytes is not None:
            raise ValueError('the WET file is fetched and checked whole')
        return d2l._fetch_whole(spec['wet'], cache, offline)
    if which != 'warc':
        raise ValueError(f"which is 'warc' or 'wet', not {which!r}")
    warc, block = spec['warc'], spec['warc']['block_bytes']
    n_bytes = warc['n_bytes'] if n_bytes is None else n_bytes
    if n_bytes % block or not 0 < n_bytes <= warc['n_bytes']:
        raise ValueError(f'n_bytes must be a multiple of {block} up to '
                         f'{warc["n_bytes"]}')
    path = cache / f'{pin}.warc.gz'
    have = d2l._verified_blocks(path, warc['block_sha256'], block,
                                n_bytes // block)
    if have * block < n_bytes:
        if offline:
            raise RuntimeError(
                f'D2L_OFFLINE=1 and {path} holds {have} verified blocks of '
                f'{n_bytes // block}: run once with network access, or fetch '
                f'bytes 0-{n_bytes - 1} of {warc["url"]} into {path}')
        d2l._fetch_blocks(warc, path, have, n_bytes // block)
    return path
```

我们从一条记录开始。下一个单元格解析范围的前 4 MiB，并按照它打印的规则，选择第一个成功且包含表格或预格式化文本块、且被 FineWeb 保留的 HTML 响应。它以三种方式展示该记录：HTML 作为其前 25 个元素的结构骨架，每个文本运行替换为长度；WET 文本作为计数；以及 FineWeb 从同一记录中提取的文本。我们不打印爬取中自己的文本，只打印 FineWeb 的，其许可允许我们展示。

```{.python .input #crawl-opening}
%%tab pytorch
path = d2l.fetch_warc_range(n_bytes=16 * 2**20)  # block 0, SHA-256 checked
head_stats = {}
head = list(d2l.iter_warc(path, n_bytes=4 * 2**20, types=None,
                          stats=head_stats))
print('records in the first 4 MiB:',
      ', '.join(f'{k} {v}' for k, v in head_stats.items()))
fineweb = pd.read_parquet(d2l.download_keyed('lm-data-fineweb-ref-v1')
                          ).set_index('id')

def pick(records):
    """First HTTP-200 HTML response with a <pre> or <table> element, at
    least 2,000 characters of trafilatura text and a FineWeb row."""
    for r in records:
        if (r.type, r.status, r.mime) != ('response', 200, 'text/html') or \
                r.id not in fineweb.index:
            continue
        page = d2l.decode_body(r.body, r.headers)[0]
        text = (d2l.extract_text(page, url=r.url)
                if re.search(r'<(pre|table)\b', page, re.I) else None)
        if text and len(text) >= 2000:
            return r, page, text

found, where = pick(head), 'the first 4 MiB'
if found is None:
    found, where = (pick(d2l.iter_warc(path, n_bytes=16 * 2**20)),
                    'the first 16 MiB block')
record, page, ours_text = found
print(f'rule: first HTTP-200 text/html response with <pre> or <table>,\n'
      f'  >= 2,000 characters of trafilatura text and a FineWeb row; found in '
      f'{where}')
print(f'record {record.id}\n  {record.url}\n')
print(f'(1) HTML: {len(record.body):,} bytes; first 25 elements of <body>:')
print('\n'.join(d2l.html_skeleton(page, 25)))
wet_record = next(r for r in d2l.iter_warc(d2l.fetch_warc_range(which='wet'),
                                    types=('conversion',))
           if r.headers.get('WARC-Refers-To') == record.id)
lines = wet_record.body.decode('utf-8').splitlines()
short = [len(l.strip()) < 30 for l in lines]
run = max(len(list(g)) for k, g in itertools.groupby(short) if k) \
    if any(short) else 0
print(f'\n(2) WET text: {sum(map(len, lines)):,} characters in {len(lines)} '
      f'lines, {np.mean(short):.0%} of them under 30 characters;\n'
      f'  longest run of short lines (a menu signature): {run}')
fw = fineweb.loc[record.id, 'text']
mask = lambda t: re.sub(r'\S+@\S+|\b(?:\d{1,3}\.){3}\d{1,3}\b', '<PII>',
                        t or '')  # FineWeb replaced emails and IPv4s too
f1 = d2l.char_ngram_f1(mask(ours_text), mask(fw))[2]
print(f'\n(3) FineWeb text: {len(fw):,} characters; our trafilatura text: '
      f'{len(ours_text):,} characters;\n  character-5-gram F1 against FineWeb '
      f'{f1:.2f}')
print('first 300 characters of FineWeb\'s text:')
print(textwrap.fill(repr(fw[:300]), 96, initial_indent='  ',
                    subsequent_indent='  '))
print('(text: FineWeb, HuggingFaceFW/fineweb CC-MAIN-2025-05, ODC-By 1.0)')
```

在阅读那三种视图之前，先看记录计数。前 4 MiB 中有 285 个 response，以及 572 条根本不是文档的记录：request、metadata 和爬取描述。一个按记录计数的流水线会将其语料夸大三倍。

该记录是 Apache HTTP Server 关于安全的文档中的一页。其 URL 包含 `zh-cn`，但其文本为英语，FineWeb 将其保留为英语：URL 并不能指示页面的语言。骨架使样板文本可见。正文以五个短链接（文档的菜单栏）开始，接着是一行 30 字符、一个标志和五个链接的轨迹（面包屑导航），然后才是第一个标题。WET 文本显示了该样板的签名。其 127 行中有三分之一短于 30 字符，其中连续六行，这就是菜单在布局消失后的样子。FineWeb 的文本以 30 字符的行 "Apache HTTP Server Version 2.4" 开始，并继续正文内容。菜单、面包屑导航以及令人好奇的标题 "Security Tips" 都消失了。我们自己的 trafilatura 文本与 FineWeb 的文本一致，字符 5-gram F1 为 0.96，即每种文本的五字符子串在另一种中找到的份额的调和均值。WET 文本比 FineWeb 的文本长约 3,000 字符。

我们的读取器足够短可以阅读，又太新不可信任。`warcio`，网络归档使用的库，作为预言机：在相同的 4 MiB 上，两者必须产生相同的记录，具有相同的 id、类型、偏移量、长度和正文哈希。

```{.python .input #crawl-warcio-oracle}
%%tab pytorch
with open(path, 'rb') as f:
    it = ArchiveIterator(io.BytesIO(f.read(4 * 2**20)))
    theirs = []
    try:
        for r in it:
            body = hashlib.sha256(r.raw_stream.read()).hexdigest()
            offset = it.get_record_offset()
            it.read_to_end(r)
            theirs.append((r.rec_headers.get_header('WARC-Record-ID'),
                           r.rec_type, offset, it.get_record_length(), body))
    except Exception:  # warcio may raise inside the cut-off member
        pass
mine = [(r.id, r.type, r.offset, r.length, hashlib.sha256(r.body).hexdigest())
        for r in head]
same = sum(a == b for a, b in zip(mine, theirs))
print(f'{same}/{len(mine)} records identical (id, type, offset, length, '
      f'body SHA-256);\nwarcio also yields {len(theirs) - len(mine)} partial '
      f'record(s) from the cut-off member,\n  which iter_warc counts as '
      f'truncated ({head_stats.get("truncated", 0)})')
assert same == len(mine) and len(theirs) - len(mine) == head_stats.get(
    'truncated', 0)
```

全部 857 条完整记录一致。唯一的差异是被截断分割的那个成员：warcio 将其作为一条不完整的记录交给调用者，而信任它的流水线会存储半页内容。`iter_warc` 将其计为被截断的记录。

现在看整个范围，256 MiB，约占文件的四分之一。

```{.python .input #crawl-scan}
%%tab pytorch
path = d2l.fetch_warc_range(n_bytes=CRAWL_MIB * 2**20)
stats, index = {}, []
for r in d2l.iter_warc(path, n_bytes=CRAWL_MIB * 2**20, types=None,
                       stats=stats):
    index.append((r.id, r.type, r.url, r.date, r.status, r.mime, r.offset,
                  r.length, len(r.body)))
index = pd.DataFrame(index, columns=['id', 'type', 'url', 'date', 'status',
                                     'mime', 'offset', 'length', 'n_body'])
print(f'{CRAWL_MIB} MiB: {len(index):,} complete records, '
      f'{stats.get("truncated", 0)} truncated member at the cut')
print(index.type.value_counts().to_string(), '\n')
resp = index[index.type == 'response']
by_mime = resp.groupby(resp.mime.fillna('(none)')).agg(
    responses=('id', 'size'), status_200=('status', lambda s: (s == 200).sum()),
    median_body_bytes=('n_body', 'median'))
print(by_mime.sort_values('responses', ascending=False).head(6).to_string())
per_mib = len(resp) / CRAWL_MIB
print(f'\n{per_mib:.1f} responses per MiB; extrapolated to the whole '
      f'1,141,586,184-byte file:\n  about {per_mib * 1141586184 / 2**20:,.0f} '
      f'responses (assumes the prefix is representative)')
print('\nfirst 12 records (type, offset, compressed length):')
print(index[['type', 'offset', 'length']].head(12).to_string(index=False))
```

该范围包含 29,195 条完整记录，其中 9,731 条是响应，且每个响应的状态均为 200：Common Crawl 将重定向和错误保存在单独的文件中。几乎所有 9,591 条都是 HTML 页面，中位数主体约 71 KB。前十二个记录显示了文件的模式：一个 `warcinfo` 记录，然后是每个抓取对应的一个请求、一个响应和一个元数据记录，每个都是一个从几百字节到几十 KB 的独立成员。

最后一行计算值得怀疑。在每 MiB 38 个响应下，整个文件将包含约 41,000 个响应，但前提是该范围能代表整个文件。前 4 MiB 已经表明为什么这是一个真实的假设：它们包含 285 个响应，每 MiB 约 71 个，从它们外推会预测范围内约 18,000 个响应，几乎是它实际包含数量的两倍。

爬取也不等于网络。它按爬虫自身的优先级采样 URL，错过登录、付费墙和 `robots.txt` 排除背后的页面，且只看到服务器发送的 HTML，而不是 JavaScript 之后在浏览器中添加的内容。用 :numref:`sec_environment-and-distribution-shift` 的术语来说，从它构建的语料库是人们所写内容的偏移样本。

### 字符集与解码
:label:`subsec_lm_crawl_charset`

响应体是字节，而提取器需要字符。将每个响应体都解码为 UTF-8 是显而易见的选择，却也是一个静默的错误。一个以 Windows-1251 或 Shift-JIS 提供的页面，以 UTF-8 解码会变成替换字符（U+FFFD），而一个 UTF-8 页面以 Latin-1 解码会变成错误的字母且完全没有报错。浏览器用证据链来解决这个问题，`d2l.decode_body` 也是如此。它依次尝试 HTTP `Content-Type` 头中指定的字符集、页面前 4 KiB 中的 `<meta charset>` 声明、以及 `charset_normalizer` 包的统计检测器；只有在这些之后才回退到带替换的 UTF-8。如果声明的字符集能以每千个字符最多一个替换字符解码响应体，则该声明被接受，因为服务器有时会声明其页面并不使用的字符集。该函数返回是证据链中的哪一环做出决定的，每个文档的日志都记录了这一点。在我们的范围内（下面的提取单元格打印计数），响应头为 9,591 个 HTML 页面中的 8,606 个做出了决定，meta 标签为 850 个，检测器为 125 个；10 个页面回落到了回退方案。

## 主体内容提取
:label:`subsec_lm_crawl_extract`

页面的大部分文本不是它的内容。菜单、面包屑导航、cookie 通知、分享按钮、相关文章列表和页脚构成了*样板*（boilerplate），在站点的每个页面上重复出现，而在其上训练的模型学会写菜单。主体内容提取器试图保留文章并丢弃其余部分，它唯一的证据是页面的结构：哪些块很长、哪些块主要由链接构成、哪些标签和类名围绕它们。我们为每个 HTML 页面比较四种文本来源。

- **WET**，Common Crawl 自己的转换，保留所有可见文本，每块一行。它完全没有主体内容检测。
- **trafilatura**（Barbaresi, 2021）遍历文档树，按文本长度、链接密度以及标签和类名给元素打分，当自己的结果看起来太短时回退到更老的算法。RefinedWeb :cite:`penedo2023refinedweb` 和 FineWeb 用它提取文本。
- **Resiliparse**，来自 ChatNoir 网络搜索项目，为速度而用 C++ 编写。DCLM（Li 等，2024）在各自上面训练模型，将它与 trafilatura 和 WET 文本比较。两个库训练出的模型都比 WET 文本好，幅度相近，DCLM 选择了 Resiliparse，因为它快得多。
- **naive** 是我们自己的，用四十行展示机制。它在块级标签处将页面切分为块，统计每个块的字符数和链接内的字符数，保留至少 40 个字符、至多三分之一为链接文本的块。一个更短的、至少 15 个字符且通过同样链接测试的块，如果位于某个被保留块的两个块之内也会被保留，这样两个段落之间的短行也能存活。该规则遵循更早的样板移除器（如 jusText）的链接密度启发式，其阈值是任何测量之前选定的整数，而非调优的结果。

```{.python .input #crawl-extract-def}
%%tab pytorch
#@save
NAIVE_BLOCK_TAGS = {'p', 'div', 'li', 'td', 'th', 'tr', 'pre', 'h1', 'h2',
                    'h3', 'h4', 'h5', 'h6', 'section', 'article', 'main',
                    'blockquote', 'ul', 'ol', 'table', 'header', 'footer',
                    'nav', 'aside', 'form'}

#@save
def naive_blocks(page):
    """The text blocks of a page, split at block-level tags, as (text,
    characters of link text) pairs; a <pre> block keeps its lines.
    Comments, <head>, scripts and styles are removed first."""
    import html
    page = re.sub(r'<!--.*?-->|<(head|script|style|noscript|template)\b'
                  r'.*?</\1\s*>', ' ', page, flags=re.S | re.I)
    blocks, parts, in_a, pre = [], [], 0, 0  # parts: (string, in a link)

    def flush():
        raw = ''.join(s for s, _ in parts)
        text = ('\n'.join(l.rstrip() for l in raw.strip('\n').splitlines())
                if pre else ' '.join(raw.split()))
        links = sum(len(s.strip()) for s, link in parts if link)
        if text:
            blocks.append((text, min(links, len(text))))
        parts.clear()

    for m in re.finditer(r'<(/?)([A-Za-z][\w:-]*)[^>]*>|(<|[^<]+)', page):
        close, tag, data = m.group(1), (m.group(2) or '').lower(), m.group(3)
        if data is not None:
            parts.append((html.unescape(data), in_a > 0))
        elif tag in d2l.NAIVE_BLOCK_TAGS:
            flush()  # a block tag, opening or closing, ends a block
            pre = max(0, pre + (tag == 'pre') * (-1 if close else 1))
        elif tag == 'a':
            in_a = max(0, in_a + (-1 if close else 1))
        elif tag == 'br':
            parts.append(('\n', False))
    flush()
    return blocks

#@save
def extract_text(html, method='trafilatura', url=None):
    """The main text of a page, or None. 'naive': blocks with at least 40
    characters of which at most a third is link text, plus their
    neighbours within two blocks that have at least 15 characters and pass
    the same link-density test; 'trafilatura' and 'resiliparse': the two
    libraries' main-content extraction."""
    import logging
    if method == 'naive':
        blocks = d2l.naive_blocks(html)
        dense = [len(t) >= 15 and l <= 0.33 * len(t) for t, l in blocks]
        core = [i for i, (t, l) in enumerate(blocks)
                if len(t) >= 40 and dense[i]]
        keep = sorted({j for i in core for j in range(i - 2, i + 3)
                       if 0 <= j < len(blocks) and dense[j]})
        text = '\n'.join(blocks[j][0] for j in keep)
    elif method == 'trafilatura':
        import trafilatura
        logging.getLogger('trafilatura').setLevel(logging.CRITICAL)
        text = trafilatura.extract(html, url=url, include_tables=True,
                                   favor_precision=False)
    elif method == 'resiliparse':
        from resiliparse.extract.html2text import extract_plain_text
        text = extract_plain_text(html, main_content=True)
    else:
        raise ValueError(f'unknown method {method!r}')
    return text if text and text.strip() else None
```

五个手工构建的页面确定了朴素提取器所保留的内容：一篇带菜单和侧边栏的文章、一个论坛帖子、一个表格、一个代码块和一个空页面。表格故意记录了一个失败案例。其单元格太短，无法成为块，因此提取器保留了表格上方的句子，却丢失了表格本身。

```{.python .input #crawl-naive-fixtures}
%%tab pytorch
#@save
NAIVE_FIXTURES = {  # name: (HTML, the naive extractor's expected output)
    'article with sidebar': (
        '<html><body><nav><a href="/">Home</a> <a href="/news">News</a> '
        '<a href="/about">About us</a></nav><article><h1>Rain returns to '
        'the valley</h1><p>After eleven dry months the first storm of the '
        'season reached the valley on Tuesday night.</p><p>Farmers said '
        'the rain came too late for the barley but in time for the '
        'vines.</p></article><aside><ul><li><a href="/a">Most read: the '
        'new bridge opens</a></li><li><a href="/b">Weather for the '
        'weekend ahead</a></li></ul></aside></body></html>',
        'Rain returns to the valley\nAfter eleven dry months the first '
        'storm of the season reached the valley on Tuesday night.\nFarmers '
        'said the rain came too late for the barley but in time for the '
        'vines.'),
    'forum': (
        '<html><body><div class="post"><div class="user"><a href="/u/7">'
        'mira_k</a></div><div class="msg">Has anyone managed to compile '
        'the driver on the new kernel? It fails at the linking step for '
        'me.</div></div><div class="post"><div class="user"><a href="/u/9">'
        'ole</a></div><div class="msg">Yes, you need the headers package '
        'for your exact kernel version, then rebuild.</div></div>'
        '</body></html>',
        'Has anyone managed to compile the driver on the new kernel? It '
        'fails at the linking step for me.\nYes, you need the headers '
        'package for your exact kernel version, then rebuild.'),
    'table': (
        '<html><body><p>Monthly rainfall at the station, in millimetres, '
        'for the first quarter:</p><table><tr><th>Month</th><th>Rain</th>'
        '</tr><tr><td>January</td><td>82</td></tr><tr><td>February</td>'
        '<td>61</td></tr></table></body></html>',
        'Monthly rainfall at the station, in millimetres, for the first '
        'quarter:'),  # the cells are too short: the table is lost
    'pre': (
        '<html><body><p>The loop below sums the first hundred integers '
        'and prints the result:</p><pre>total = 0\nfor i in range(100):\n'
        '    total += i\nprint(total)</pre></body></html>',
        'The loop below sums the first hundred integers and prints the '
        'result:\ntotal = 0\nfor i in range(100):\n    total += i\n'
        'print(total)'),
    'empty': ('<html><head><title>x</title></head><body></body></html>',
              None)}

for name, (page, want) in d2l.NAIVE_FIXTURES.items():
    got = d2l.extract_text(page, method='naive')
    print(f'{name:22s} {"as expected" if got == want else "DIFFERS"}')
    assert got == want, (name, got)
```

现在是真实页面。下一个单元格在八个 worker 进程中对范围内的每个 HTML 响应运行三个提取器，并通过 `WARC-Refers-To` 连接 WET 文本。它还根据 HTML 中的标记将每个页面分类：如果一个页面有至少三行的 `<pre>` 或 `<code>` 块，则为*代码*页；如果一个表格有至少四个单元格，则为*表格*页；如果它在 MathML 注释、MathJax 脚本或图像的替代文本中包含 TeX，则为*数学*页；如果它没有这些且至少有 200 个字符的段落文本，则为*散文*页。一个页面可能属于多个类别。

```{.python .input #crawl-extract}
%%tab pytorch
html_rows = index[(index.type == 'response') & (index.status == 200) &
                  (index.mime == 'text/html')]
jobs = [(str(path), int(o), int(l))
        for o, l in zip(html_rows.offset, html_rows.length)]
d2l.download_keyed('lid.176.ftz')  # once, before the workers start
with concurrent.futures.ProcessPoolExecutor(
        N_WORKERS, mp_context=multiprocessing.get_context('spawn')) as ex:
    pages = list(ex.map(d2l.extract_page, jobs, chunksize=200))
wet, cld2 = {}, {}  # WET text and Common Crawl's CLD2 label by record id
ids = {p['id'] for p in pages}
for r in d2l.iter_warc(d2l.fetch_warc_range(which='wet'),
                       types=('conversion',)):
    rid = r.headers.get('WARC-Refers-To')
    if rid in ids:
        wet[rid] = r.body.decode('utf-8')
        cld2[rid] = r.headers.get('WARC-Identified-Content-Language', '')
for p in pages:
    p['texts']['wet'] = wet.get(p['id'])
EXTRACTORS = ['wet', 'naive', 'trafilatura', 'resiliparse']
CLASSES = ['prose', 'code', 'table', 'math']
sources = collections.Counter(p['charset_source'] for p in pages)
print(f'{len(pages):,} HTTP-200 HTML responses; charset from: '
      + ', '.join(f'{k} {v:,}' for k, v in sources.most_common()))
print('pages per class (a page may be in several):',
      {c: sum(c in p['struct']['classes'] for p in pages) for c in CLASSES})
print(pd.DataFrame({
    'empty output': [np.mean([not p['texts'][m] for p in pages])
                     for m in EXTRACTORS],
    'documents/s per core': [None] + [len(pages) / sum(
        p['secs'][m] for p in pages) for m in EXTRACTORS[1:]]},
    index=EXTRACTORS).round(3).to_string())
print(f'(WET has no conversion record for {len(pages) - len(wet):,} pages)')
```

两个计数值得再看一眼。WET 对 151 个页面没有转换记录，所以它不只是同一页面的更粗糙文本，而是不同的页面集合；任何比较都必须按记录 id 连接并计数缺失的部分。而且数学很罕见：9,591 个页面中只有 12 个，代码也不多见，只有 79 个。相比之下，表格出现在每六个页面中的一个上。速度差异超过一个数量级：Resiliparse 比 trafilatura 快十倍以上，而朴素提取器快数倍。

### 代码、表格与数学
:label:`subsec_lm_crawl_structure`

在没有正确答案的情况下如何给提取器评分？手工标注数千个页面的主要内容是不可行的，而使用一个提取器作为参考将从定义上使它成为赢家。因此我们针对仅从 HTML 读取的字符串衡量召回率，不涉及任何提取器（`d2l.structure_recall`）：

- *代码召回率*：页面代码块中出现在输出中的行的份额；
- *表格召回率*：在输出中找到的表格单元格（3 到 200 个字符）的份额；
- *数学召回率*：在输出中找到的页面 TeX 字符串的份额；
- *散文召回率*：在输出中找到的页面段落（导航、页眉、页脚、aside 和表单元素之外至少 100 个字符的 `<p>` 元素）的五字符子串的份额。

仅召回率奖励保留一切，所以我们添加一个*精确率代理*：输出中位于页面内容元素（段落、代码、表格、标题和列表项，这些不是主要由链接组成，全部在导航及其相关元素之外）的行上的字符份额。这是一个宽松的代理。一行只要出现在内容文本中的任何地方就算作内容，所以像 "Home" 这样的短菜单项可能偶然匹配。这种偏向有利于 WET 和朴素提取器，它们保留了最多的这类行，所以它只能美化它们的分数。

应该明确指出一个弱点。上述定义、100 字符的段落、200 字符的散文页面以及精确率代理背后的内容元素，是在查看同一样本的页面时确定的。它们不是保留的，另一个样本可能建议不同的阈值。

```{.python .input #crawl-metrics-def}
%%tab pytorch
#@save
def structure_recall(html, text):
    """Recall of a page's structural content in an extracted text: the
    share of code lines, table cells and mathematics strings found in it,
    the character-5-gram recall of the <p> text ('prose'), and a precision
    proxy, the share of the text's characters on lines found in the page's
    content elements. html is a page or its html_structure; a class absent
    from the page gives None, and an empty text recalls nothing."""
    s = html if isinstance(html, dict) else d2l.html_structure(html)
    text = text or ''
    flat, nows = d2l._ws(text), d2l._nows(text)
    out = {}
    out['code'] = (np.mean([l in flat for l in s['code']])
                   if s['code'] else None)
    for c in ('table', 'math'):
        out[c] = np.mean([x in nows for x in s[c]]) if s[c] else None
    grams = lambda t: {t[i:i + 5] for i in range(len(t) - 4)}
    P = grams(s['prose'].replace('\n', ''))
    out['prose'] = len(P & grams(nows)) / len(P) if P else None
    lines = [d2l._nows(l) for l in text.splitlines()]
    total = sum(map(len, lines))
    out['precision'] = (sum(len(l) for l in lines if l in s['content'])
                        / total if total else None)
    return {k: (None if v is None else float(v)) for k, v in out.items()}
```

评估页面是在不咨询任何提取器的情况下选择的。我们在从 HTML 读取的内容文本上运行 :numref:`subsec_lm_crawl_lid` 的语言识别器，并保留英语分数至少为 0.65 的页面。如果像语料库后来那样按 trafilatura 输出的语言选择它们，会恰好丢弃 trafilatura 返回空内容的页面。缺失或空的输出在每个度量上都得 0 分。许多页面来自一个站点并共享其模板，所以区间来自 :numref:`sec_lm_eval_suites` 的聚类自助法，以注册域名为聚类：一个站点的百个模板页面算作一次抽样，而不是一百次。少于 30 个页面或 30 个域的类别没有区间。由于提取器是确定性的，对页面和域的自助法是噪声的全部陈述。

```{.python .input #crawl-recall}
%%tab pytorch
ev = [p for p in pages if p['html_lang'][0] == 'en'  # language of the HTML,
      and p['html_lang'][1] >= LID_MIN]             # not of any extractor
rows = []
for p in ev:
    dom = d2l.registered_domain(p['url'])
    for m in EXTRACTORS:  # a missing or empty output recalls nothing
        rows.append(dict(id=p['id'], domain=dom, extractor=m,
                         classes=p['struct']['classes'],
                         **d2l.structure_recall(p['struct'], p['texts'][m])))
rec = pd.DataFrame(rows)
in_c0 = sum(p['c0']['drop'] is None for p in ev)
print(f'{len(ev):,} pages English by their HTML ({in_c0:,} of them in c0);\n'
      'missing or empty output, scored 0: ' + ', '.join(
          f'{m} {sum(not p["texts"][m] for p in ev)}' for m in EXTRACTORS))

def interval(values, cluster, paired=None):
    """Mean with a 95% domain-clustered interval, or None (n too small)."""
    if len(values) < 30 or len(set(cluster)) < 30:
        return None
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        if paired is None:
            return d2l.bootstrap_ci(values, cluster=cluster)
        return d2l.paired_bootstrap(values, paired, cluster=cluster)

recall, deltas = [], []
for c in CLASSES:
    sub = rec[rec.classes.map(lambda cl: c in cl)]
    wide = sub.pivot(index='id', columns='extractor', values=c)
    doms = sub.drop_duplicates('id').set_index('id').domain
    for m in EXTRACTORS:
        v = wide[m].dropna()
        ci = interval(v.to_numpy(), doms[v.index].to_numpy())
        recall.append(dict(cls=c, extractor=m, n=len(v),
                           domains=doms[v.index].nunique(), mean=v.mean(),
                           lo=ci.ci[0] if ci else np.nan,
                           hi=ci.ci[1] if ci else np.nan))
    for a, b in [('trafilatura', 'resiliparse'), ('naive', 'trafilatura')]:
        both = wide[[a, b]].dropna()
        d = interval(both[a].to_numpy(), doms[both.index].to_numpy(),
                     paired=both[b].to_numpy())
        deltas.append(dict(cls=c, pair=f'{a} - {b}', n=len(both),
                           diff=both[a].mean() - both[b].mean(),
                           lo=d.ci[0] if d else np.nan,
                           hi=d.ci[1] if d else np.nan,
                           p=d.p_two_sided if d else np.nan))
recall, deltas = pd.DataFrame(recall), pd.DataFrame(deltas)
full = {p['id'] for p in ev  # pages where every extractor returned text
        if all(p['texts'][m] and p['texts'][m].strip() for m in EXTRACTORS)}
prec = []
for m in EXTRACTORS:
    v = rec[(rec.extractor == m) & rec.id.isin(full)].dropna(
        subset=['precision'])
    ci = interval(v.precision.to_numpy(), v.domain.to_numpy())
    prec.append(dict(extractor=m, n=len(v), mean=ci.mean, lo=ci.ci[0],
                     hi=ci.ci[1]))
prec = pd.DataFrame(prec)

fig, axes = d2l.plt.subplots(1, 2, figsize=(9, 3.4),
                             gridspec_kw=dict(width_ratios=[2, 1]))
shown = recall.assign(lo=recall.lo.fillna(recall['mean']),  # n too small:
                      hi=recall.hi.fillna(recall['mean']))  # no interval
ticks = []
for c in CLASSES:
    r = recall[(recall.cls == c) & (recall.extractor == 'trafilatura')]
    ticks.append(f'{c} (n={r.n.iloc[0]}'
                 + (', too small)' if r.lo.isna().iloc[0] else ')'))
d2l.plot_intervals(ticks, {m: tuple(
    shown[shown.extractor == m].set_index('cls').loc[CLASSES, k].to_numpy()
    for k in ('mean', 'lo', 'hi')) for m in EXTRACTORS},
    'page class', 'recall', axes=axes[0])
d2l.plot_intervals(EXTRACTORS, {'precision proxy': (prec['mean'], prec.lo,
                                                    prec.hi)},
                   'extractor', 'precision proxy', axes=axes[1])
fig.tight_layout()
print(deltas.round(3).to_string(index=False))
```

左图展示了按页面类别的召回率，提取器在表格上差异最大。Resiliparse 找到约 0.73 的表格单元格，trafilatura 约 0.61，配对差异的 $-0.12$，区间从 $-0.18$ 到 $-0.06$。朴素提取器只找到 0.24，因为单元格太短无法成为块，正如 fixture 所预测的。在散文上，两个库没有差异：各自恢复略低于 0.9 的段落文本，配对区间包含 0。在代码上，44 个英文页面太少无法区分。数学我们想测量却无法测量，只有 4 个英文页面来自 2 个域。一般性的爬取是研究数学提取的错误场所；FineMath 等语料库从为其选择的页面开始。

WET 几乎召回了一切，因为它保留了一切，右图展示了它还保留了什么。其精确率代理为 0.44，而三个提取器为 0.60 到 0.64，因此 WET 超过一半的字符位于内容元素之外的行上。朴素提取器是意外。它比任何一个库保留更多的段落文本，约多 0.1，因为它没有"文章"的概念，而是保留每个密集段落，无论它是否属于文章。它丢失了表格，其精确率代理是三个提取器中最低的。在两个库之间，对于这个样本，结论很清楚：在我们能区分它们的地方，Resiliparse 至少和 trafilatura 一样好，而且快十倍以上。Trafilatura 在代码上的领先（0.92 对 0.82）在 44 个页面的噪声范围内。

FineWeb 对相同记录的文本提供了第二个视图，必须仔细阅读。它不是真值。FineWeb 用 trafilatura 提取了它，所以与它的 agreement 衡量的是与 FineWeb 流水线的接近程度，而一个复制 trafilatura 错误的提取器会得满分。即使我们自己的 trafilatura 文本也不是 FineWeb 的。FineWeb 通过 datatrove 库运行 trafilatura，其默认值偏向精确率，去除重复行并丢弃注释，而我们以 `favor_precision=False` 及其默认值调用 trafilatura，后者保留注释。FineWeb 还用固定占位符替换了电子邮件地址和公共 IP 地址，所以在比较前我们在两侧屏蔽地址；否则每个被清洗的地址都会被算作丢失的行。我们按记录 id 连接，绝不按 URL，因为同一个 URL 在后续爬取中会被重新获取，内容不同。

```{.python .input #crawl-fineweb-agree}
%%tab pytorch
by_id = {p['id']: p for p in pages}
in_range = fineweb[fineweb.url.isin(set(resp.url))]  # rows of the scanned part
ref, how = in_range.text[in_range.index.isin(list(by_id))], 'record id'
if len(ref) < 0.99 * len(in_range):  # fallback, a weaker match
    key = {(p['url'], p['c0']['row']['date']): p['id'] for p in pages}
    ref = pd.Series({key[(u, d)]: t for u, d, t in zip(
        in_range.url, in_range.date, in_range.text) if (u, d) in key})
    how = 'URL and date (weaker)'
joined = sorted(ref.index)  # our record ids of the pages FineWeb kept
print(f'{len(joined):,} of {len(in_range):,} FineWeb rows of this range '
      f'joined by {how}')
agree, masked = [], {}
for i in joined:
    p = by_id[i]
    cls = p['struct']['classes'] or ['none']
    for m in EXTRACTORS:  # a missing output (no WET record) is empty
        masked[i, m] = mask(p['texts'][m])
        prec_, rec_, f1 = d2l.char_ngram_f1(masked[i, m], mask(ref[i]))
        agree.append(dict(id=i, domain=d2l.registered_domain(p['url']),
                          extractor=m, cls=cls, f1=f1,
                          fineweb_only=1 - rec_, ours_only=1 - prec_))
agree = pd.DataFrame(agree)
summary = []
for m in EXTRACTORS:
    v = agree[agree.extractor == m]
    ci = interval(v.f1.to_numpy(), v.domain.to_numpy())
    summary.append(dict(extractor=m, n=len(v), f1=ci.mean, lo=ci.ci[0],
                        hi=ci.ci[1]))
summary = pd.DataFrame(summary)
print(summary.round(3).to_string(index=False))
split = (agree.explode('cls').groupby(['extractor', 'cls'])
         [['fineweb_only', 'ours_only']].mean().unstack('cls'))
print('\nshare of 5-grams only in FineWeb / only in ours, by page class:')
print(split.reindex(EXTRACTORS).round(2).to_string())
print('\nlines FineWeb kept and an extractor lost (FineWeb\'s text, ODC-By; '
      'addresses masked on both sides):')
for m in ['naive', 'resiliparse', 'trafilatura']:
    for i in joined:
        if not {'code', 'table'} & set(by_id[i]['struct']['classes']):
            continue
        out = d2l._ws(masked[i, m])
        lost = [l for l in mask(ref[i]).splitlines()
                if len(l) >= 40 and d2l._ws(l) not in out]
        if lost:
            print(textwrap.fill(f'{m}: {lost[0][:160]!r}', 96,
                                initial_indent='  ',
                                subsequent_indent='    '))
            break
print('(text: FineWeb, HuggingFaceFW/fineweb CC-MAIN-2025-05, ODC-By 1.0)')
```

该范围内全部 1,002 行 FineWeb 数据按记录 id 连接。它们是 FineWeb 在其所有过滤器之后保留的页面，大约每十个 HTML 页面一个。Trafilatura 与它们最一致，F1 为 0.92；朴素提取器和 Resiliparse 达到 0.76 到 0.78，WET 为 0.63。按类别划分的差异显示了分歧所在：WET 的五字符子串中，三分之一到五分之三（取决于类别）在 FineWeb 的文本中完全没有出现，而 trafilatura 在散文页面上只有 0.08。末尾打印的行是 FineWeb 保留而提取器丢失的行：应用规格表的一行，朴素提取器和 Resiliparse 都丢失了；以及活动列表的一行，我们自己的 trafilatura 运行丢失了。这就是永远不要把一致读作准确率的原因。Resiliparse 召回的表格文本比 trafilatura 多，但它与 FineWeb 的一致度更低，因为 FineWeb 的文本就是 trafilatura 的。

## 语言识别与规范化
:label:`subsec_lm_crawl_lid`

预训练语料库在其他一切之前按语言划分，因为每条后续规则，从质量过滤器到分词器，都是按语言调优的。标准工具是 fastText（Joulin 等，2017）的语言识别器，它以不到 1 MB 的模型覆盖 176 种语言。它几乎像分类器可以做到的那样简单。文本被切分为单词及其字符 n-gram，每个映射到嵌入（n-gram 通过固定大小的哈希表），嵌入取平均，然后一个带 softmax 的线性层给出每种语言的一个分数。n-gram 之外的词序被忽略，这就是它快到可以在数十亿个页面上运行的原因。

分数是 softmax 的输出，很容易把它读作页面是英语的概率。它不是。它是模型在英语对 175 个其他标签上的偏好，而一个一半导航、一半 Python 或一半西班牙语的页面在 176 个标签中没有正确的标签。如果一个页面的顶级标签是英语且分数至少为 0.65，FineWeb 就保留它，我们也是如此。`detect_lang` 首先将换行符替换为空格，因为 fastText 读取单行。

```{.python .input #crawl-lid-def}
%%tab pytorch
#@save
_LID_MODEL = []  # the fastText model, loaded once per process

#@save
def detect_lang(text, k=1):
    """The top k (language, score) pairs of fastText's 176-language
    identifier (lid.176.ftz) for a text; newlines become spaces first, as
    fastText reads one line."""
    if not d2l._LID_MODEL:
        import fasttext
        fasttext.FastText.eprint = lambda *args, **kwargs: None  # quiet load
        d2l._LID_MODEL.append(fasttext.load_model(
            str(d2l.download_keyed('lid.176.ftz'))))
    labels, scores = d2l._LID_MODEL[0].predict(text.replace('\n', ' '), k=k)
    return [(l.removeprefix('__label__'), min(float(s), 1.0))
            for l, s in zip(labels, scores)]
```

Common Crawl 使用 CLD2（Chrome 浏览器的紧凑语言检测器）发现的语言标注每条 WET 记录，所以我们可以用一个识别器检查另一个。下一个单元格交叉八种最常见语言的两种标签。然后它扫描英语阈值从 0.5 到 0.9，并在每个值计数我们保留的英语文档以及其中 FineWeb 保留的数量。末尾的三个短字符串探查分数不是什么。

```{.python .input #crawl-lid}
%%tab pytorch
lid = {p['id']: d2l.detect_lang(p['texts']['trafilatura'])[0]
       for p in pages if p['texts']['trafilatura']}
assert all(lid[p['id']][0] == p['c0']['row']['lang'] and abs(
    lid[p['id']][1] - p['c0']['row']['lang_score']) < 1e-4
           for p in pages if p['id'] in lid)  # the workers agree
cld = {i: d2l._ISO639_3TO1.get(cld2[i].split(',')[0], cld2[i].split(',')[0]
                               or 'none') for i in lid if i in cld2}
top = [l for l, _ in collections.Counter(cld.values()).most_common(8)]
conf = pd.crosstab(pd.Series([cld[i] for i in cld], name='CLD2 (WET)'),
                   pd.Series([lid[i][0] if lid[i][0] in top else 'other'
                              for i in cld], name='fastText'))
print(conf.reindex(index=top, columns=top + ['other'], fill_value=0
                   ).to_string(), '\n')
en_scores = pd.Series({i: s for i, (l, s) in lid.items() if l == 'en'})
thresholds = np.round(np.arange(0.50, 0.91, 0.05), 2)
kept_en = [(en_scores >= t).sum() for t in thresholds]
in_fw = [en_scores[en_scores >= t].index.isin(joined).sum()
         for t in thresholds]
d2l.plot(thresholds, [kept_en, in_fw], 'fastText threshold on "en"',
         'English documents', legend=['kept', 'kept and in FineWeb'],
         legend_loc='upper right')
d2l.plt.axvline(LID_MIN, color='black', linestyle='--', linewidth=0.8)
k = list(thresholds).index(LID_MIN)
print(f'at {LID_MIN}: {kept_en[k]:,} English documents, {in_fw[k]:,} '
      f'({in_fw[k] / kept_en[k]:.0%}) of them in FineWeb')
for name, s in [
        ('sentence', 'The weather was cold so we stayed inside all day.'),
        ('code comment', 'x = load(path)  # The weather was cold so we '
                         'stayed inside all day\ny = x.sum()'),
        ('code-switched', 'The weather was cold, así que nos quedamos en '
                          'casa todo el día.')]:
    print(f'{name:14s}', [(l, round(sc, 2)) for l, sc in d2l.detect_lang(
        s, k=2)])
```

两个识别器大体一致：对角线在每种语言中占主导。最大的分歧很有启发性。在 40 个页面上 CLD2 说是日语而 fastText 说是中文，两者共享许多字符；在 25 个页面上 CLD2 说是中文而 fastText 说是英语。在 CLD2 称为英语的 82 个页面上，fastText 的顶级标签是八种之外的语言。

在 0.65 的阈值处我们保留 3,288 个英语文档，其中 FineWeb 保留了 997 个，约 30%。其余的落入了 FineWeb 的后续阶段：关于好文档长什么样的规则，以及针对爬取其余部分去重，这是 :numref:`sec_lm_quality_filtering` 和 :numref:`sec_lm_dedup` 的主题。曲线本身有一个惊喜。将阈值从 0.5 提高到 0.8 移除了我们的 857 个英语文档，但 FineWeb 保留的只有 14 个。低语言分数往往标记一个后续过滤器无论如何都会移除的页面。只有在 0.8 以上，阈值才开始削减完整流水线想要的页面。

这三个字符串显示分数不是什么。一个普通的英语句子得 1.00。同一句子作为两行代码中的注释仍然为英语得 0.98：识别器看到英语单词并忽略代码，一个过滤器会把该片段称为英语散文。一个中途从英语切换到西班牙语的句子得到一个标签，西班牙语，0.90。分数衡量对顶级标签的信心，而不是用该语言写成的文本份额。

### Unicode 规范化
:label:`subsec_lm_crawl_unicode`

相同的可见文本可以是不同的码点序列。字母 é 是一个码点 U+00E9，或两个，`e` 后跟组合锐音符 U+0301，页面可能使用其中之一。Unicode 定义了*规范化形式*，将这样的等价序列映射到一个代表（Unicode 标准附录 15）。NFC 组合规范等价的序列：é 变成一个码点，韩文字母组合成音节，屏幕上没有任何变化。NFKC 更进一步，还将*兼容性*字符映射为普通字符：连字 ﬁ 映射为 `fi`，x² 的上标映射为 `2`，数学斜体 𝑥 映射为 `x`，全角字母映射为 ASCII。它看起来像一种清理，而这正是它的危险。一旦 x² 变成 x2，公式或变量名的含义就变了。

为什么要规范化？回忆 :numref:`sec_text-sequence`，字节级分词器看到的是文本的 UTF-8 字节，而不是它的字符。组合形式的 é 是两个字节 `C3 A9`，分解形式的则是三个字节 `65 CC 81`，所以两个看起来相同的文档给出不同的词元序列。本章用来比较数据配比和分词器的度量"每字节比特数"就会对同一文本在不同的字节计数上计算。本书遵循的规则很短：在任何分词器看到之前，对每个文档应用一次 NFC，然后在它之后计数字节。下一个单元格测量 NFC 和 NFKC 会改变我们范围内英语文档的什么。

```{.python .input #crawl-unicode}
%%tab pytorch
en = [p for p in pages if p['c0']['drop'] is None]  # the c0 documents
docs_en = [p['texts']['trafilatura'] for p in en]
loss, changed = {}, {}
for form in ('NFC', 'NFKC'):
    changed[form] = [s for s in docs_en
                     if not unicodedata.is_normalized(form, s)]
    loss[form] = dict(  # code points: those the form maps on their own
        documents_changed=len(changed[form]),
        share=len(changed[form]) / len(docs_en),
        code_points_rewritten=sum(unicodedata.normalize(form, c) != c
                                  for s in changed[form] for c in s),
        length_change=sum(len(unicodedata.normalize(form, s)) - len(s)
                          for s in changed[form]))
print(pd.DataFrame(loss).T.round(3).to_string(), '\n')
nfkc = collections.Counter(c for s in changed['NFKC'] for c in s
                           if unicodedata.normalize('NFKC', c) != c)
print(pd.DataFrame([dict(
    code_point=f'U+{ord(c):04X} {unicodedata.name(c, "?")}',
    nfkc=repr(unicodedata.normalize('NFKC', c)), count=n,
    category=unicodedata.category(c)) for c, n in nfkc.most_common(10)]
    ).to_string(index=False), '\n')
nfc = lambda s: unicodedata.normalize('NFC', s)
assert all(nfc(nfc(s)) == nfc(s) for s in docs_en)  # NFC is idempotent
for name, ch in [('U+FFFD replacement', '�'), ('U+00A0 NBSP', '\xa0'),
                 ('U+200B zero-width space', '​'),
                 ('U+200D zero-width joiner', '‍'),
                 ('U+FEFF byte-order mark', '﻿')]:
    print(f'{name:26s} in {sum(ch in s for s in docs_en):5,} documents, '
          f'{sum(s.count(ch) for s in docs_en):7,} times')
```

NFC 没有改变 3,288 个文档中的任何一个（而且应用两次也不改变任何东西，如断言所检查的）：这个范围的英语文本已经是组合形式的。NFKC 改变了其中 619 个，占 19%，重写了 7,911 个码点。大多数重写是无害的。不换行空格变成空格，省略号变成三个点。列表的更下方它们就不是无害的了。英寸和角秒的双撇号变成两个单撇号，™ 变成字母 TM，中文文本中的全角冒号和逗号变成 ASCII 标点。½ 和 ¼ 变成分数斜杠两侧的数字，数学粗体字母变成普通字母，抹去了可能是向量唯一标记的东西。不换行空格出现在 292 个文档中，6 个文档仍携带 U+FFFD，这是字符集链没有捕获的解码失败。这个样本没有零宽连接符，但多语言语料库有，而且在那里它们很重要：在天城文中连接符选择辅音的半形式，在表情符号中它将一家人连接成一个符号。剥离"不可见"字符的规则会改变那些文本。NFC，别无其他，是本章的规范化。

## 个人数据、权利与清单
:label:`subsec_lm_crawl_rights`

爬取保存了人们放在公共页面上的任何东西：他们的电子邮件地址、电话号码和家庭住址，以及在论坛帖子中他们的健康状况。语料库会重复这些内容，而语言模型可以记忆并重现它见过多次的文本。其中一些可以通过规则移除。电子邮件地址有固定的形状，IP 地址也一样，它可以识别一个家庭。FineWeb 用占位符替换两者，`scrub_pii` 也是如此，它解析每个候选 IP 地址，保留私有、回环、文档和组播地址（192.168.1.1 不识别任何人）。姓名、街道地址和关于某人诊断的句子没有固定形状。没有正则表达式能找到它们，而基于模型的检测器会找到其中一些，同时产生许多误报。我们实现规则能做到的部分，而这是容易的部分。

```{.python .input #crawl-pii-def}
%%tab pytorch
#@save
PII_PATTERNS = {
    'email': re.compile(r'\b[A-Za-z0-9._%+-]+@(?:[A-Za-z0-9-]+\.)+'
                        r'[A-Za-z]{2,}\b'),
    'ip': re.compile(r'(?<![\w.:])(?:(?:\d{1,3}\.){3}\d{1,3}|'
                     r'(?:[0-9A-Fa-f]{1,4}:){7}[0-9A-Fa-f]{1,4}|'
                     r'(?:[0-9A-Fa-f]{1,4}:){1,6}:'
                     r'(?:[0-9A-Fa-f]{1,4}:){0,5}[0-9A-Fa-f]{1,4})'
                     r'(?![\w:]|\.\d)')}  # a sentence may end in a dot

#@save
def scrub_pii(text):
    """Replace email addresses by <EMAIL> and public IPv4 and IPv6
    addresses by <IP> (an address must parse; private, loopback,
    documentation and multicast ranges are kept); returns the text and
    the counts."""
    import ipaddress
    counts = {'email': 0, 'ip': 0}

    def email(m):
        counts['email'] += 1
        return '<EMAIL>'

    def ip(m):
        try:
            a = ipaddress.ip_address(m.group())
            public = a.is_global and not a.is_multicast
        except ValueError:
            return m.group()
        counts['ip'] += public
        return '<IP>' if public else m.group()

    text = d2l.PII_PATTERNS['email'].sub(email, text)
    return d2l.PII_PATTERNS['ip'].sub(ip, text), counts
```

两个正则表达式有多好？下面的 fixture 包含 60 个含地址的字符串和 60 个不含地址的字符串，后者的许多被特意选择得看起来像一个。我们与规则一起编写了它（句子末尾地址的情况就来自它），所以它是对规则匹配与遗漏的规范说明，而不是对它们在网络文本上准确率的估计。它的 1.0 召回率由构造保证。

```{.python .input #crawl-pii}
%%tab pytorch
#@save
PII_FIXTURE = [  # (string, kind it holds: 'email', 'ip' or None)
    ('write to anna.berg@example.org for the slides', 'email'),
    ('Contact: j.smith+news@mail.example.co.uk', 'email'),
    ('send it to OPS@EXAMPLE.COM today', 'email'),
    ('reach me at li_wei99@uni-example.edu.cn', 'email'),
    ('Fragen an info@beispiel.de bitte', 'email'),
    ('(maria.garcia@correo.example.es)', 'email'),
    ('mailto:help-desk@example.net', 'email'),
    ('cc: bob@sub.domain.example.io, alice@example.ai', 'email'),
    ('Author: k.tanaka@example.jp', 'email'),
    ('reply to noreply@notifications.example.com', 'email'),
    ('email: first.last@company-example.com.', 'email'),
    ('<a href="mailto:press@example.org">press</a>', 'email'),
    ('orders: sales@shop.example.store', 'email'),
    ('my address is pat_2001@example.travel', 'email'),
    ('Ping x@example.dev if the build breaks', 'email'),
    ('Webmaster - webmaster@example.museum', 'email'),
    ('send CVs to jobs@example.careers', 'email'),
    ('Report abuse: abuse@isp.example.net', 'email'),
    ('questions -> q.and.a@forum.example.org', 'email'),
    ('Kontakt: m.mueller@firma-beispiel.at', 'email'),
    ('his email (tom.o@example.ie) was on the poster', 'email'),
    ('chair: prof.chen@cs.example.edu', 'email'),
    ('Email:support@example.com', 'email'),
    ('a.b.c.d@example.co', 'email'),
    ('Subscribe: list-request@lists.example.org', 'email'),
    ('billing@example.biz handles refunds', 'email'),
    ('user%host@example.com is an old relay form', 'email'),
    ('Send photos to editor@news.example.com.au', 'email'),
    ('Tel. 555-0100, mail: office@example.fr', 'email'),
    ('Questions? Ask ivan.petrov@example.ru', 'email'),
    ('server at 8.8.8.8 answered', 'ip'),
    ('Client IP: 203.0.114.7', 'ip'),
    ('ssh root@93.184.216.34', 'ip'),
    ('blocked 45.33.32.156 after 5 tries', 'ip'),
    ('origin=151.101.1.69;', 'ip'),
    ('ping 1.1.1.1 -c 4', 'ip'),
    ('from host 81.2.69.160 port 443', 'ip'),
    ('X-Forwarded-For: 66.249.66.1', 'ip'),
    ('the attack came from 185.220.101.4.', 'ip'),
    ('[23.45.67.89]', 'ip'),
    ('IP 104.16.132.229 resolved', 'ip'),
    ('nameserver 9.9.9.9', 'ip'),
    ('allowlist: 52.95.110.1', 'ip'),
    ('log line 17.253.144.10 - - [26/Jan/2025]', 'ip'),
    ('192.30.255.112 is listed', 'ip'),
    ('visit http://200.147.67.142/index', 'ip'),
    ('my VPS is 139.59.21.43', 'ip'),
    ('peer: 77.88.55.60', 'ip'),
    ('gateway (31.13.71.36)', 'ip'),
    ('upstream 140.82.112.3', 'ip'),
    ('AAAA 2a00:1450:4001:82a::200e', 'ip'),
    ('v6: 2606:4700:4700::1111', 'ip'),
    ('host 2620:fe::fe answers', 'ip'),
    ('2a03:2880:f12f:83:face:b00c:0:25de', 'ip'),
    ('from 2001:4860:4860::8888', 'ip'),
    ('addr 2a01:4f8:c17:1234::1', 'ip'),
    ('[2400:cb00:2048:1::c629:d7a2]', 'ip'),
    ('client 2a02:6b8::2:242 connected', 'ip'),
    ('route via 2600:1f18:6a3:4b00::12', 'ip'),
    ('ns 2001:500:2f::f', 'ip'),
    ('our router is at 192.168.1.1', None),
    ('the cluster uses 10.0.0.0/8 internally', None),
    ('localhost is 127.0.0.1', None),
    ('documentation range 192.0.2.15', None),
    ('link-local fe80::1ff:fe23:4567:890a', None),
    ('test net 198.51.100.7', None),
    ('private 172.16.254.3', None),
    ('loopback ::1 only', None),
    ('unique local fd12:3456:789a:1::1', None),
    ('example 2001:db8::ff00:42:8329', None),
    ('Upgrade to version 4.2.1.0 now', None),
    ('Changelog for 1.2.3.4 (stable)', None),
    ('build 5.15.0.91 of the kernel', None),
    ('SNMP OID 1.3.6.1.4.1.2021', None),
    ('section 3.4.1.2 of the standard', None),
    ('ISBN 978-0-306-40615-7', None),
    ('ISBN 0-306-40615-2 (paperback)', None),
    ('phone +1 555 0100 222', None),
    ('the score was 3.14.15.92 in the puzzle', None),
    ('logo@2x.png in the assets folder', None),
    ('icon@3x.webp for retina screens', None),
    ('follow @d2l_ai for updates', None),
    ('write to anna dot berg at example dot org', None),
    ('the domain example.com hosts it', None),
    ('price 1.299,00 EUR', None),
    ('coordinates 52.5200, 13.4050', None),
    ('date 2025.01.26', None),
    ('time 13:54:02', None),
    ('MAC 00:1A:2B:3C:4D:5E', None),
    ('C++ uses std::vector<int>', None),
    ('the ratio 16:9 screen', None),
    ('PEP 8 says @decorator first', None),
    ('the user name is root', None),
    ('256.300.1.2 is not an address', None),
    ('999.1.1.1 overflows', None),
    ('vector 1:2:3 notation', None),
    ('npm i pkg@1.2.3', None),
    ('git@github.com:org/repo.git', None),
    ('the hash a3f2:9c1e', None),
    ('Bible verse John 3:16', None),
    ('temperature 21.5 C', None),
    ('a.b@c', None),
    ('foo@bar', None),
    ('10.10.10.10 on the lab switch', None),
    ('the meeting is at 10.30', None),
    ('patent US 7,654,321 B2', None),
    ('IPv4 has 4.3 billion addresses', None),
    ('the CIDR 0.0.0.0/0 means everything', None),
    ('multicast 224.0.0.251 for mDNS', None),
    ('broadcast 255.255.255.255', None),
    ('shared address space 100.64.0.1', None),
    ('benchmark range 198.18.0.1', None),
    ('version v2.0.0.1-beta', None),
    ('model 7.1.2.3 of the router firmware', None),
    ('ISSN 0317-8471', None),
    ('the regex \\d+@\\w+', None),
    ('emoji :smile: in chat', None),
    ('call 0800 123 4567 for help', None),
    ('IBAN DE89 3704 0044 0532 0130 00', None),
    ('ISBN-13 978.3.16.148410.0', None)]

kinds = ['email', 'ip']
pred = [d2l.scrub_pii(s)[1] for s, _ in d2l.PII_FIXTURE]
table = []
for k in kinds:
    tp = sum(p[k] > 0 and t == k for p, (_, t) in zip(pred, d2l.PII_FIXTURE))
    fp = sum(p[k] > 0 and t != k for p, (_, t) in zip(pred, d2l.PII_FIXTURE))
    pos = sum(t == k for _, t in d2l.PII_FIXTURE)
    table.append(dict(pattern=k, positives=pos, recall=tp / pos,
                      precision=tp / max(tp + fp, 1), false_positives=fp))
print(f'{len(d2l.PII_FIXTURE)} fixture strings, '
      f'{sum(t is not None for _, t in d2l.PII_FIXTURE)} with personal data')
print(pd.DataFrame(table).round(3).to_string(index=False))
print('false positives:')
for hits, (fixture, kind) in zip(pred, d2l.PII_FIXTURE):
    if kind is None and any(hits.values()):
        print(f'  {fixture!r}')
scrub = [d2l.scrub_pii(unicodedata.normalize('NFC', p['texts']['trafilatura']))
         for p in en]
assert all(c == p['c0']['pii'] for (_, c), p in zip(scrub, en))
n_email = sum(c['email'] > 0 for _, c in scrub)
n_ip = sum(c['ip'] > 0 for _, c in scrub)
delta = sum(len(t.encode()) - len(unicodedata.normalize(
    'NFC', p['texts']['trafilatura']).encode())
            for (t, _), p in zip(scrub, en))
print(f'c0 ({len(en):,} English documents), rule matches (not checked by '
      f'hand):\n  emails in {n_email} documents, public IP addresses in '
      f'{n_ip};\n  {sum(c["email"] for _, c in scrub)} and '
      f'{sum(c["ip"] for _, c in scrub)} replaced; UTF-8 bytes changed by '
      f'{delta:+,}')
```

误报是有趣的输出。四个以点连接的 256 以下数字被解析为地址，而大多数这样的地址是公网的，所以版本号、内核构建、标准的章节号和谜题分数都被替换了。`logo@2x.png` 和 `icon@3x.webp` 这些网页设计师为高分辨率屏幕上的图像起的名字看起来像电子邮件地址，git 地址 `git@github.com:org/repo.git` 也是。每一个都是代码或文档，正是模型应该逐字符学习的文本。在 3,288 个文档上，规则在 173 个文档中匹配到电子邮件（421 次替换），在 8 个文档中匹配到公共 IP 地址（27 次替换）；这些是规则匹配，未经人工检查。替换使语料库缩短了 6,625 个 UTF-8 字节，这是在计数字节之前先清洗的又一个理由。

个人数据是页面附带的权利之一；版权和站点条款是另一些。Common Crawl 是一个存档。它在爬取时遵守 `robots.txt`，但不为其存储的内容授予许可，页面是公开的并不意味着它的文本可以自由复制。站点所有者已经注意到了。*Consent in Crisis*（Longpre 等，2024）审计了广泛使用的语料库背后的 `robots.txt` 文件和服务条款。针对 AI 爬虫的限制在一年内蔓延，尤其在提供大量有用文本的活跃维护站点中。

因此，权利像任何其他字段一样，作为工程输入进入流水线。我们的每个文档记录它来自哪里：WARC 文件、其记录的字节偏移量和长度、URL 和抓取日期。许可字段、构建时检查的退出列表和移除日志使删除请求可执行。The Stack v2（Lozhkov 等，2024），一个源代码语料库，记录每个文件的许可，并在每次发布前移除选择退出的开发者的仓库。有了每一行中的字节偏移量，删除请求就是删除一行，下一次重建不再包含该页面。本书对自身应用同样的规则：它不发布从爬取中提取的文本，只发布固定引用、id、偏移量和哈希，笔记本从 Common Crawl 的服务器重建文本。它打印的爬取文本是 FineWeb 的，由其作者在 ODC-By 下发布。这些都不是法律建议；各国法律不同且在不断变化。

本节中的一切都是英语的，而这是一个选择，不是必然。FineWeb-2（Penedo 等，2025）在 Common Crawl 上对超过一千种语言运行相同形状的流水线，发现为英语调优的规则在别处会失效。它的语言识别器覆盖的语言远多于 fastText 的 176 种，它的阈值按语言从分数分布设定，它的过滤器和去重也按语言调整。它的按语言页面将在 :numref:`sec_lm_tokenizers` 中出现，在那里一个分词器面对十种语言。

### 清单
:label:`subsec_lm_crawl_manifest`

本节中的每个数字都来自一个决策：哪些字节、哪个字符集、哪个版本的哪个提取器、哪个阈值。不记录其决策的语料库无法在下架后重建、审计或修正。我们在两个层面记录它们。每个文档是一个 `d2l.Doc`，持有其文本、id、URL、日期、语言和分数，其来源（`src`：WARC 文件、偏移量和长度）以及对其所做操作的日志。语料库整体由一个*清单*（manifest）描述，一个 schema 为 `d2l-corpus/1` 的 JSON 文件（:numref:`tab_lm_crawl_manifest_schema`），本章其余部分扩展它：过滤器在 :numref:`sec_lm_quality_filtering`，去重在 :numref:`sec_lm_dedup`，分词器、分片格式和划分在 :numref:`sec_lm_tokenizers`。

:语料库清单，schema `d2l-corpus/1`。本节填充来源和四个阶段；后面的章节添加更多阶段和最后三个字段。
:label:`tab_lm_crawl_manifest_schema`

| 字段 | 内容 | 本节中的示例 |
|:--|:--|:--|
| `schema`, `name` | schema 版本和语料库名称 | `d2l-corpus/1`、`c0` |
| `sources[]` | `id`、`uri`、`revision`（内容哈希或提交）、`license`、`n_docs`、`bytes` | WARC 文件、其 SHA-256、9,731 个响应、268,435,456 字节 |
| `stages[]` | `name`、`impl`、`version`、`params`、`n_in`、`n_out`、`drops`（原因: 计数）、`in_hash`、`out_hash`、`tokens_out` | 带有 trafilatura 2.1.0 的 `extract`；带有 `min_score` 0.65 的 `lang_id` |
| `tokenizer` | 文件、SHA-256、词表大小、特殊词元 | 在 :numref:`sec_lm_tokenizers` 之前为空 |
| `format` | 词元 dtype、文档结束 id、字节序 | 在 :numref:`sec_lm_tokenizers` 之前为空 |
| `splits` | 每个划分：文档、词元和分片文件及其哈希 | 在 :numref:`sec_lm_tokenizers` 之前为空 |

文档以排序键、gzip 头部无时间戳的 gzip 压缩 JSON 行写入，因此相同的文档给出相同的字节。

```{.python .input #crawl-doc-def}
%%tab pytorch
#@save
Doc = collections.namedtuple(
    'Doc', 'id url date text lang lang_score src log flags')

#@save
def write_docs(path, docs):
    """Write documents (Doc or dicts with Doc's fields) as gzip-compressed
    JSON lines, keys sorted and no time stamp in the gzip header, so equal
    documents give equal bytes."""
    with open(path, 'wb') as raw, gzip.GzipFile(
            filename='', mode='wb', fileobj=raw, mtime=0) as f:
        for d in docs:
            row = d._asdict() if hasattr(d, '_asdict') else dict(d)
            f.write((json.dumps(row, ensure_ascii=False, sort_keys=True)
                     + '\n').encode('utf-8'))

#@save
def read_docs(path):
    """The documents of a file written by write_docs, as a list of Doc
    (fields missing from a row are None)."""
    with gzip.open(path, 'rt', encoding='utf-8') as f:
        rows = [json.loads(line) for line in f]
    return [d2l.Doc(**{k: r.get(k) for k in d2l.Doc._fields}) for r in rows]

#@save
def docs_hash(docs):
    """SHA-256 over the sorted (id, SHA-256 of the text) pairs: the content
    of a document set, independent of its order. Takes Doc-like objects,
    dicts or (id, text) pairs."""
    def pair(d):
        if isinstance(d, dict):
            return d['id'], d['text']
        if hasattr(d, 'text'):
            return d.id, d.text
        return d[0], d[1]
    keys = sorted((str(i), hashlib.sha256((t or '').encode('utf-8'))
                   .hexdigest()) for i, t in map(pair, docs))
    h = hashlib.sha256()
    for i, t in keys:
        h.update(f'{i}\t{t}\n'.encode('utf-8'))
    return h.hexdigest()
```

两条规则使清单可校验。第一，每个阶段收支平衡：进入的每个文档要么离开，要么被记入恰好一个丢弃原因，

$$n_\textrm{in} = n_\textrm{out} + \sum_r \textrm{drops}_r,$$

而一个会被多条规则丢弃的文档被记入阶段顺序中的第一条。因此顺序是该阶段的一个参数，因为它改变计数。第二，清单有一种规范字节形式：键已排序、无空格、浮点数四舍五入到四位小数、无时间戳且无绝对路径。它的 SHA-256 于是命名了语料库，任何机器上做出相同决策的两次构建产生相同的哈希。时间戳或像 `/home/user/data` 这样的路径会使每次构建都独一无二而哈希无用，这就是 `canonical_json` 拒绝绝对路径的原因。一组文档的内容有自己的哈希 `docs_hash`：对排序后的（文档 id，文本哈希）对的 SHA-256。它忽略文档的顺序，并随任何文本的任何字节而改变。

```{.python .input #crawl-manifest-def}
%%tab pytorch
#@save
class CorpusManifest:
    """The provenance of a corpus (schema d2l-corpus/1): its sources, the
    stages that turned them into documents, and, once tokenized, the
    tokenizer, the shard format and the splits. Each stage satisfies
    n_in == n_out + sum(drops), a document being charged to the first rule
    that drops it. The canonical JSON has sorted keys, no spaces, floats
    rounded to 4 decimals and no absolute paths; sha256() hashes it."""
    SCHEMA = 'd2l-corpus/1'

    def __init__(self, name, sources=None, stages=None, tokenizer=None,
                 format=None, splits=None):
        self.name, self.tokenizer, self.format = name, tokenizer, format
        self.sources, self.stages = list(sources or []), list(stages or [])
        self.splits = splits

    def add_source(self, id, uri, revision=None, license=None, n_docs=None,
                   bytes=None, **extra):
        self.sources.append(dict(id=id, uri=uri, revision=revision,
                                 license=license, n_docs=n_docs,
                                 bytes=bytes, **extra))
        return self

    def add_stage(self, name, params, n_in, n_out, drops, in_hash, out_hash,
                  *, impl=None, version=None, tokens_out=None):
        drops = {str(k): int(v) for k, v in (drops or {}).items()}
        if n_in != n_out + sum(drops.values()):
            raise ValueError(f'stage {name}: n_in {n_in} != n_out {n_out} '
                             f'+ drops {sum(drops.values())}')
        self.stages.append(dict(
            name=name, impl=impl, version=version, params=params,
            n_in=int(n_in), n_out=int(n_out), tokens_out=tokens_out,
            drops=drops, in_hash=in_hash, out_hash=out_hash))
        return self

    def to_dict(self):
        return dict(schema=self.SCHEMA, name=self.name, sources=self.sources,
                    stages=self.stages, tokenizer=self.tokenizer,
                    format=self.format, splits=self.splits)

    def canonical_json(self):
        def clean(x, where):
            if isinstance(x, float):
                if x != x or x in (float('inf'), float('-inf')):
                    raise ValueError(f'{where}: {x} has no JSON form')
                return round(x, 4)
            if isinstance(x, (np.integer, np.floating, np.bool_)):
                return clean(x.item(), where)
            if isinstance(x, str) and (x.startswith('/') or
                                       re.match(r'[A-Za-z]:\\', x)):
                raise ValueError(f'{where}: absolute path {x!r}')
            if isinstance(x, dict):
                return {str(k): clean(v, f'{where}.{k}')
                        for k, v in x.items()}
            if isinstance(x, (list, tuple)):
                return [clean(v, f'{where}[{i}]') for i, v in enumerate(x)]
            return x
        return json.dumps(clean(self.to_dict(), 'manifest'), sort_keys=True,
                          separators=(',', ':'), ensure_ascii=False)

    def sha256(self):
        return hashlib.sha256(self.canonical_json().encode('utf-8')
                              ).hexdigest()

    def save(self, path):
        """Write the canonical JSON, so the file's SHA-256 is sha256()."""
        with open(path, 'wb') as f:
            f.write(self.canonical_json().encode('utf-8'))
        return path

    @classmethod
    def load(cls, path):
        with open(path, encoding='utf-8') as f:
            d = json.load(f)
        if d.get('schema') != cls.SCHEMA:
            raise ValueError(f'{path}: schema {d.get("schema")!r}, '
                             f'expected {cls.SCHEMA}')
        return cls(d['name'], d.get('sources'), d.get('stages'),
                   d.get('tokenizer'), d.get('format'), d.get('splits'))

    def to_card(self):
        """A Markdown dataset card generated from the manifest alone."""
        lines = [f'# Dataset card: {self.name}', '',
                 f'Schema `{self.SCHEMA}`, manifest SHA-256 '
                 f'`{self.sha256()[:16]}…`.', '', '## Sources', '',
                 '| id | uri | revision | license | documents | bytes |',
                 '|---|---|---|---|---|---|']
        for s in self.sources:
            lines.append('| ' + ' | '.join(str(s.get(k, '')) for k in (
                'id', 'uri', 'revision', 'license', 'n_docs', 'bytes')) + ' |')
        lines += ['', '## Processing stages', '',
                  '| stage | implementation | in | out | dropped (reason: count) |',
                  '|---|---|---|---|---|']
        for s in self.stages:
            impl = ' '.join(str(v) for v in (s.get('impl'), s.get('version'))
                            if v)
            drops = ', '.join(f'{k}: {v}' for k, v in s['drops'].items()
                              ) or '—'
            lines.append(f'| {s["name"]} | {impl or "—"} | {s["n_in"]} | '
                         f'{s["n_out"]} | {drops} |')
        if self.tokenizer:
            lines += ['', '## Tokenizer', '', '```',
                      json.dumps(self.tokenizer, sort_keys=True), '```']
        if self.format:
            lines += ['', '## Format', '', '```',
                      json.dumps(self.format, sort_keys=True), '```']
        if self.splits:
            lines += ['', '## Splits', '', '| split | documents | tokens | shards |',
                      '|---|---|---|---|']
            for k, v in sorted(self.splits.items()):
                lines.append(f'| {k} | {v.get("n_docs")} | {v.get("n_tokens")}'
                             f' | {len(v.get("shards", []))} |')
        return '\n'.join(lines) + '\n'
```

我们现在编写 *c0* 的清单，本章的第一个语料库：范围中经过 trafilatura（FineWeb 的提取器）提取、按 FineWeb 阈值进行语言识别、NFC 和地址清洗之后的英语文档。该单元格随后测试哈希。清单必须经受住保存和加载，文档哈希必须经受住文档的排列，并在任何一个文档改变一个字符时改变。

```{.python .input #crawl-c0}
%%tab pytorch
with open(d2l.download_keyed('lm-cc-warc-256m-v1')) as f:
    pin = json.load(f)
resp = index[index.type == 'response']
c0 = {p['id']: p['c0'] for p in pages}
empty = [i for i, o in c0.items() if o['drop'] == 'empty']
nonempty = [p for p in pages if c0[p['id']]['drop'] != 'empty']
kept = [p for p in nonempty if c0[p['id']]['drop'] is None]
raw = lambda ps: [(p['id'], p['texts']['trafilatura']) for p in ps]
nfc_docs = [(p['id'], unicodedata.normalize('NFC', p['texts']['trafilatura']))
            for p in kept]
docs = [d2l.Doc(o['row']['id'], o['row']['url'], o['row']['date'], o['text'],
                o['row']['lang'], o['row']['lang_score'], o['row']['src'],
                o['row']['log'], None) for o in (c0[p['id']] for p in kept)]
m = d2l.CorpusManifest('c0')
m.add_source('cc-main-2025-05-00000', pin['warc']['url'],
             revision=pin['warc']['sha256'], n_docs=len(resp),
             bytes=CRAWL_MIB * 2**20, license='none granted (Common Crawl '
             'terms of use); text not redistributed')
m.add_stage('extract', dict(rules=['not_200', 'not_html', 'empty'],
                            charset_chain=['header', 'meta', 'detector',
                                           'fallback'],
                            include_tables=True, favor_precision=False,
                            versions={k: importlib.metadata.version(k) for k in
                                      ('lxml', 'justext', 'charset-normalizer')}),
            len(resp), len(nonempty), dict(
                not_200=int((resp.status != 200).sum()),
                not_html=int(((resp.status == 200) &
                              (resp.mime != 'text/html')).sum()),
                empty=len(empty)), pin['warc']['sha256'],
            d2l.docs_hash(raw(nonempty)), impl='trafilatura',
            version=importlib.metadata.version('trafilatura'))
m.add_stage('lang_id', dict(rules=['not_en', 'low_score'], label='en',
                            min_score=LID_MIN, model='lid.176.ftz',
                            model_sha1=d2l.DATA_HUB['lid.176.ftz'][1]),
            len(nonempty), len(kept), collections.Counter(
                c0[p['id']]['drop'] for p in nonempty if c0[p['id']]['drop']),
            d2l.docs_hash(raw(nonempty)), d2l.docs_hash(raw(kept)),
            impl='fasttext',
            version=importlib.metadata.version('fasttext-numpy2-wheel'))
m.add_stage('nfc', dict(form='NFC'), len(kept), len(kept), {},
            d2l.docs_hash(raw(kept)), d2l.docs_hash(nfc_docs),
            impl='unicodedata', version=unicodedata.unidata_version)
m.add_stage('pii', dict(patterns=sorted(d2l.PII_PATTERNS),
                        replace=dict(email='<EMAIL>', ip='<IP>')),
            len(kept), len(docs), {}, d2l.docs_hash(nfc_docs),
            d2l.docs_hash(docs), impl='d2l.scrub_pii')
print(pd.DataFrame([dict(stage=s['name'], n_in=s['n_in'], n_out=s['n_out'],
                         dropped=', '.join(f'{k} {v:,}' for k, v in
                                           s['drops'].items()) or '-')
                    for s in m.stages]).to_string(index=False))

cache = os.path.join('..', 'data', 'lm', 'c0')
os.makedirs(cache, exist_ok=True)
m.save(os.path.join(cache, 'c0-manifest.json'))
again = d2l.CorpusManifest.load(os.path.join(cache, 'c0-manifest.json'))
order = np.random.default_rng(0).permutation(len(docs))
last = docs[1].text[-1]
edited = docs[:1] + [docs[1]._replace(  # one character changed
    text=docs[1].text[:-1] + ('#' if last != '#' else '%'))] + docs[2:]
print(f'manifest {m.sha256()[:16]}…, after save and load '
      f'{again.sha256()[:16]}…;\ndocs_hash {d2l.docs_hash(docs)[:16]}…, '
      f'permuted {d2l.docs_hash([docs[i] for i in order])[:16]}…, '
      f'one byte edited {d2l.docs_hash(edited)[:16]}…')
assert again.sha256() == m.sha256()
assert d2l.docs_hash([docs[i] for i in order]) == d2l.docs_hash(docs)
assert d2l.docs_hash(edited) != d2l.docs_hash(docs)

rows = [c0[p['id']]['row'] for p in kept]  # WARC order, no text
C0_KEY, C0_FILE = ARTIFACTS['c0']
if 'c0' in RERUN:
    d2l.lm_save_rerun(C0_FILE, lambda f: d2l.write_docs(f, rows))
else:
    with gzip.open(d2l.lm_artifact(C0_KEY), 'rt', encoding='utf-8') as f:
        reg = [json.loads(line) for line in f]
    same = [(r['id'], r['text_sha256']) for r in reg] == [
        (r['id'], r['text_sha256']) for r in rows]
    print(f'against {C0_KEY}: {len(reg):,} registered rows, {len(rows):,} '
          f'now; ids and text hashes {"identical" if same else "DIFFER"}')
    assert same
```

漏斗很陡。9,731 个响应中，9,286 个产生文本（140 个不是 HTML，305 个给出空输出），其中 3,288 个以至少 0.65 的分数是英语：5,448 个的顶级语言是其他语言，550 个分数太低。有文本的页面中几乎五分之三是另一种语言。NFC 和清洗器不丢弃任何东西；它们只重写。注意 c0 不是我们比较提取器所用的页面集合。c0 遵循 FineWeb 的规则——trafilatura 文本的语言——而该比较按页面的 HTML 语言选择页面；2,810 个页面同时属于两者。

已注册的工件 `lm-c0-docs-v1` 为每个 c0 文档保存一行，包含除文本之外的一切：id、URL、日期、来源偏移量、字符集、语言和分数、提取器和版本、字符数、文本哈希和日志。`rebuild_c0` 将这些行转换回文档。它按偏移量和长度从已验证的范围内读取每条记录，重新运行记录的阶段，只有当文本哈希等于记录值时才保留文档。一个哈希不同的文档，比如因为较新的 trafilatura 多提取了一行，会进入 `.mismatches` 并被报告，绝不保留。

```{.python .input #crawl-rebuild-def}
%%tab pytorch
#@save
def rebuild_c0(manifest='lm-c0-docs-v1', warc_path=None, *, cache_dir=None,
               workers=None):
    """Rebuild the c0 documents from their manifest rows (a DATA_HUB key or
    a path): each record is read from the verified WARC range by offset
    and length and passed through the recorded stages again. A document is
    kept only if its text hashes to the recorded text_sha256; the others
    are listed in .mismatches (extractor drift), never kept. The texts are
    written to cache_dir (default ../data/lm/c0), never uploaded."""
    import concurrent.futures
    import multiprocessing
    import pathlib
    path = (d2l.download_keyed(manifest) if manifest in d2l.DATA_HUB
            else manifest)
    with gzip.open(path, 'rt', encoding='utf-8') as f:
        rows = [json.loads(line) for line in f]
    warc_path = str(warc_path or d2l.fetch_warc_range())
    d2l.download_keyed('lid.176.ftz')  # once, before the workers
    with concurrent.futures.ProcessPoolExecutor(
            workers or min(8, os.cpu_count()),
            mp_context=multiprocessing.get_context('spawn')) as ex:
        outs = list(ex.map(d2l._c0_rebuild_one,
                           [(warc_path, r) for r in rows], chunksize=200))
    docs = d2l.DocList()
    docs.mismatches = []
    for row, out in zip(rows, outs):
        got = out['row']
        if out['drop'] or got['text_sha256'] != row['text_sha256']:
            docs.mismatches.append(dict(
                id=row['id'], drop=out['drop'], recorded=row['text_sha256'],
                rebuilt=got['text_sha256'],
                versions=(row['extractor_version'],
                          got['extractor_version'])))
        else:
            docs.append(d2l.Doc(row['id'], row['url'], row['date'],
                                out['text'], row['lang'], row['lang_score'],
                                row['src'], row['log'], None))
    cache = pathlib.Path(cache_dir or os.path.join('..', 'data', 'lm', 'c0'))
    cache.mkdir(parents=True, exist_ok=True)
    d2l.write_docs(cache / 'c0-docs.jsonl.gz', docs)
    return docs
```

```{.python .input #crawl-rebuild}
%%tab pytorch
rebuilt = d2l.rebuild_c0(d2l.lm_artifact(
    C0_KEY, C0_FILE if 'c0' in RERUN else None), path, workers=N_WORKERS)
print(f'{len(rebuilt):,} documents rebuilt from the rows and the pinned '
      f'range, {len(rebuilt.mismatches)} mismatches;\ndocs_hash '
      f'{d2l.docs_hash(rebuilt)[:16]}… (manifest out_hash '
      f'{m.stages[-1]["out_hash"][:16]}…)')
for x in rebuilt.mismatches[:5]:
    print('  mismatch:', x)
assert not rebuilt.mismatches
assert d2l.docs_hash(rebuilt) == m.stages[-1]['out_hash']
```

全部 3,288 个文档都回来了，没有不匹配，且与清单的输出哈希一致。从清单中删除一行会将该页面从每次后续构建中移除，这就是整个删除流程。

*Datasheets for Datasets* :cite:`Gebru.Morgenstern.Vecchione.ea.2021` 要求每个数据集回答关于其动机、组成、收集、预处理、用途、分发和维护的问题。其中一些答案已在清单中，`to_card` 将它们写成 Hugging Face Hub 格式的 Markdown 数据集卡。

```{.python .input #crawl-card}
%%tab pytorch
print(m.to_card())
```

该数据集卡说明了来源、其许可状态、每个阶段及其实现和版本，以及每个丢弃计数。它无法说明语料库为什么存在、其中是谁的写作、它不该用于什么，或谁来回应删除请求。清单记录做了什么，而不是为什么或为了谁，而数据表的那些部分必须由人来撰写。对已发布语料库的审计，如 Dodge 等对 C4（2021）的研究，显示了只有阅读文档才能揭示多少。

最后一个单元格收集本节报告的每个值，并将其与注册副本 `lm-data-crawl-results-v1` 比较。在给定固定引用下每一步都是确定性的，因此比较期望相等，而一个改变单个计数的包更新会在此失败。

```{.python .input #crawl-results}
%%tab pytorch
def rounded(x):
    """Floats to 4 decimals, numpy scalars to Python, NaN to None."""
    if isinstance(x, dict):
        return {str(k): rounded(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [rounded(v) for v in x]
    if isinstance(x, (np.integer, np.floating)):
        x = x.item()
    if isinstance(x, float):
        return None if x != x else round(x, 4)
    return x

results = rounded(dict(
    crawl_mib=CRAWL_MIB, lid_min=LID_MIN, records=stats,
    c0_manifest=m.to_dict(), recall=recall.to_dict('records'),
    paired=deltas.to_dict('records'), precision=prec.to_dict('records'),
    evaluation=dict(pages=len(ev), in_c0=in_c0, precision_pages=len(full)),
    fineweb=dict(joined=len(joined), rows=len(in_range), how=how,
                 f1=summary.to_dict('records')),
    lid=dict(thresholds=thresholds.tolist(), kept=kept_en, in_fineweb=in_fw,
             confusion=conf.reindex(index=top, columns=top + ['other'],
                                    fill_value=0).to_dict()),
    unicode=loss, pii=table))
blob = json.dumps(results, sort_keys=True, indent=1).encode('utf-8')
R_KEY, R_FILE = ARTIFACTS['crawl-results']
if 'crawl-results' in RERUN:
    d2l.lm_save_rerun(R_FILE, lambda f: pathlib.Path(f).write_bytes(blob))
else:
    with open(d2l.lm_artifact(R_KEY)) as f:
        reg = json.load(f)
    a = d2l.json_agreement(results, reg)
    same = reg['c0_manifest'] == results['c0_manifest']
    print(f'against {R_KEY}: {a["equal"]}/{a["values"]} values equal,\n'
          f'  largest numeric difference {a["max_diff"]:.2g}; manifest '
          f'{"identical" if same else "DIFFERS"}')
    assert same and a['equal'] == a['values']  # deterministic given the pins
P_KEY, P_FILE = ARTIFACTS['pin']
if 'pin' in RERUN:  # a consistency check, not a new pin: fetch_warc_range
    # verifies the bytes against the registered pin's block hashes, so this
    # reproduces that pin or fails; a pin for another range starts from
    # d2l._cc_pin on a download that nothing has verified yet
    new_pin = d2l._cc_pin_bytes(d2l._cc_pin(
        d2l.fetch_warc_range(), d2l.fetch_warc_range(which='wet')))
    d2l.lm_save_rerun(P_FILE, lambda f: pathlib.Path(f).write_bytes(new_pin))
    with open(d2l.download_keyed(P_KEY), 'rb') as f:
        same = f.read() == new_pin
    print(f'pin {"identical to" if same else "DIFFERS from"} {P_KEY}')
```

所有值一致。c0 的 3,288 个文档是英语的，经过了解码、规范化、清洗和记录，而其中十分之七不在 FineWeb 中——FineWeb 从同一个文件、用相同的提取器和阈值开始。它的后续阶段通过判断什么是好文档而移除了它们。一旦文本干净，"好"应该意味着什么，谁又来检查这种判断丢弃了什么？:numref:`sec_lm_quality_filtering` 将接手质量问题。

## 小结

一个网页大部分不是它的内容，而将其 HTML 转换为文本的提取器决定了在其上训练的模型能学到什么。由于 Common Crawl 独立压缩每个 WARC 记录，字节范围是一个有效样本，语料库可以以固定引用和哈希而非文本的形式发布。在一个归档文件的 256 MiB 上，提取器在表格上差异最大：Resiliparse 找到约 0.73 的单元格，trafilatura 约 0.61，我们的链接密度提取器 0.24。与 FineWeb 的 agreement 衡量的是与其 trafilatura 流水线的接近程度，而不是准确率。语言分数是 176 个标签中的一种偏好，不是文本是英语的概率。NFC 是唯一安全的规范化，而移除电子邮件和 IP 地址的规则也会移除版本号。一个阶段收支平衡且规范形式有哈希的清单使 c0 的 3,288 个文档可重建、可审计、可逐行移除。

## 练习

1. **归档文件的前缀。**
    1. 解释为什么 WARC 文件的前缀可以在不读取文件其余部分的情况下逐记录解析，为什么 `Range` 请求的最后一条记录必须被丢弃，以及为什么这两点对 `.tar.gz` 文件的前缀都不成立。
    1. [code] 范围的前 4 MiB 每兆字节约有 71 个响应，整个范围是 38。统计 `index` 表中每个 16 MiB 块的响应数。第一个块之后密度是否稳定？你的答案对整个文件 41,000 个响应的估计意味着什么，以及你如何在不下载文件的情况下测试它？
   :exlabel:`ex_lm_crawl-prefix`

1. **规范化改变什么。** 对于 `ﬁ`（U+FB01）、`x²`、写作 `e` 后跟 U+0301 的 `é`、`𝑥`（U+1D465）以及 `क्‍ष` 中的零宽连接符，说明 NFC、NFKC、两者还是都不改变它，并用 `unicodedata` 检查你的答案。对于每个只有 NFKC 做出的改变，给出一个它会改变含义的文本。
   :exlabel:`ex_lm_crawl-normalize`

1. **规则的顺序。** 一个阶段按有序规则 $R_1, \ldots, R_m$ 丢弃文档，一个文档被记入第一条触发的规则。规则 $R_j$ 以概率 $p_j$ 独立于其他规则触发，评估代价为 $c_j$；评估在第一条触发的规则处停止。
    1. 证明记入 $R_j$ 的期望比例是 $p_j \prod_{i<j}(1 - p_i)$，所以清单的丢弃计数依赖于顺序，而 $n_\textrm{out}$ 不依赖。
    1. 证明当规则按 $c_j / p_j$ 递增排序时，每个文档的期望代价最小。（提示：交换两条相邻规则。）
    1. [code] `lang_id` 阶段将 `not_en`（顶级标签不是英语）排在 `low_score`（顶级标签的分数低于 0.65，无论标签是什么）之前。用漏斗的 5,448 和 550 以及一个漏斗未给出的数字写出另一种顺序的两个计数。说出那个数字并从 `pages` 的 c0 行计算它，这些行记录了每个页面的顶级标签和分数。
   :exlabel:`ex_lm_crawl-rule-order`

1. **纯度阈值。** ● 一个语料库对每种语言 $\ell$ 持有 $N_\ell$ 个文档。识别器以概率 $a$ 给英语文档标签 `en`，并以概率 $F_1(t)$ 给出至少 $t$ 的分数，$F_1(t)$ 随 $t$ 递减；一个语言 $\ell \neq$ 英语的文档以概率 $e_\ell$ 被标记为 `en`，然后以概率 $F_\ell(t)$ 得到至少 $t$ 的分数。
    1. 写出阈值 $t$ 下保留的英语和非英语文档的期望数量，以及保留集合的纯度。
    1. 找到在纯度至少为 $1 - \epsilon$ 的约束下保留最多英语文档的阈值，并证明当纯度随 $t$ 递增时，它是纯度约束成立的最小 $t$。
    1. 取 $N_\textrm{en} = 3{,}800$ 和 5,500 个其他文档，$a = 0.97$，$e_\ell = 0.01$ 对所有其他语言，$F_1(t) = 1 - t^4$ 和 $F_\ell(t) = 1 - t$。计算 $\epsilon = 0.01$ 的最佳阈值并与 0.65 比较。
   :exlabel:`ex_lm_crawl-lid-threshold`

1. **文档哈希检测什么。** `docs_hash` 对排序后的（id，文本哈希）对做哈希。
    1. 证明它不依赖文档的顺序，并且当任何文本改变一个字节时它会改变，并在 c0 上检查两者。
    1. 当两个文档共享一个 id，或一个文档被复制时会发生什么？每个文档哈希的异或——同样不依赖顺序——能检测到被复制的文档吗？
    1. 构造一个对语料库的修改，使 `docs_hash` 保持不变但改变分词器读取的内容。清单除了哈希之外还必须记录什么才能排除它？
   :exlabel:`ex_lm_crawl-docs-hash`

1. [code] **FineWeb 的设置。** 我们的 trafilatura 文本与 FineWeb 的以 F1 0.92 一致，该文本将差距归咎于设置。预测 F1、表格召回率和精确率代理如何变化，然后用 datatrove 的设置（`favor_precision=True`、`deduplicate=True`、`include_comments=False`）对 1,002 个连接的页面重新运行 trafilatura，并用域聚类区间测量它们。差距的哪部分仍然存在，什么可以解释它？
   :exlabel:`ex_lm_crawl-fineweb-settings`

1. [code] **手工标注一个类别的损失。** 选择一个页面类别（表格、代码，或你自己的类别，如食谱或论坛帖子），并从范围中随机抽取 20 个页面。对每个页面，手工标记渲染页面的哪些部分是内容，并对照你的标签测量每个提取器的召回率和精确率。你的标签与本节的自动度量一致吗？在不一致之处，哪个度量是错的？
   :exlabel:`ex_lm_crawl-hand-labels`

1. [extended] **仅从清单生成的数据集卡。** 按 *Datasheets for Datasets* 的顺序，仅使用清单和 c0 行为 c0 编写一份完整的数据集卡。列出数据表中你无法回答的每个问题，并针对每个问题说明必须向清单添加什么，或者必须阅读哪些文档才能回答它。
   :exlabel:`ex_lm_crawl-card`

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §20.1]{.kicker}

从网络爬取中提取文档<br>**WARC 记录 · 字符集 · 主体内容提取 · 语言识别 · Unicode 规范化 · 个人数据 · 清单**
:::
:::

::: {.slide title="一页三种文本：WET 比 FineWeb 多保留 3,000 个字符"}
[问题]{.kicker}

2025 年 1 月爬取的 Apache HTTP Server 手册的一页：

| 同一条记录的三种视图 | 大小 |
|---|---|
| HTML | 27,385 字节；标题前有 5 个链接的菜单栏和 5 个面包屑导航 |
| WET，Common Crawl 的文本 | 14,217 字符；127 行中的 34% 短于 30 字符 |
| FineWeb 的文本 | 11,159 字符；菜单和面包屑导航消失 |
| 我们的 trafilatura 文本 | 12,658 字符；对 FineWeb 的字符 5-gram F1 0.96 |

::: {.d2l-note .warn}
提取器丢弃的，模型永远看不到；它保留的，模型就学进去。
:::
:::

::: {.slide title="读完本讲你将能够"}
[目标]{.kicker}

- 从字节范围逐记录读取 WARC 文件，并校验读取器；
- 按有日志记录的字符集证据链解码页面；
- 在没有参考提取器的情况下测量提取器在散文、代码和表格上丢失了什么；
- 设定语言阈值，并说明分数不是什么；
- 选择 Unicode 规范化和 PII 规则，并说出它们的失败之处；
- 编写一个哈希能命名语料库的清单。

**运行示例：** Common Crawl 2025 年 1 月一份归档文件的前 256 MiB，以及 FineWeb 对相同记录的文本。
:::

::: {.slide title="从爬取记录到磁盘词元的六个步骤"}
[本讲的定位]{.kicker}

::: {.cols .vc}
::: {.col}
| 步骤 | 章节 |
|---|---|
| 取得文本 | **从网络爬取中提取文档** |
| 选择文本 | 质量过滤 |
| | 去重与去污染 |
| 混合文本 | 数据配比 |
| | 合成与改写数据 |
| 切分文本 | 大规模分词器 |
:::

::: {.col .narrow}
- **本讲：** 字节 → 记录 → 字符 → 文本 → 英语 → NFC → 清洗，每一步都记录在同一份清单中。
- **跳过：** 质量、重复、分词。
:::
:::
:::

::: {.slide title="每条记录是独立的 gzip 成员，因此任何字节前缀都是有效样本"}
[WARC]{.kicker}

| 类型 | 偏移量 | 压缩字节数 |
|---|---|---|
| warcinfo | 0 | 471 |
| request | 471 | 432 |
| response | 903 | 1,903 |
| metadata | 2,806 | 424 |
| request, response, metadata, … | 3,230 | … |

- 对字节 $0..n-1$ 的 HTTP `Range` 请求返回完整成员加上一个被截断分割的成员：计数它，丢弃它。
- `iter_warc` 与 `warcio` 在 4 MiB 上对比：857 条记录中 857 条一致。

::: {.d2l-note .warn}
`warcio` 将被分割的成员作为一条不完整的记录返回。
:::
:::

::: {.slide title="三分之二的记录不是文档"}
[该范围]{.kicker}

| 1.14 GB 文件的 256 MiB | 记录数 |
|---|---|
| request | 9,732 |
| response，全部 HTTP 200 | 9,731 |
| metadata | 9,731 |
| warcinfo | 1 |
| 截断处的成员 | 1 |

响应：9,591 个 HTML（中位数主体 71 KB），67 个 PDF。
WET，Common Crawl 对同一文件的文本：102 MB，每个 HTML 页面一条 `conversion` 记录，但我们的页面中有 151 个没有。
:::

::: {.slide title="检验：前 4 MiB 有 285 个响应。256 MiB 有多少个？"}
[检验]{.kicker}

同一文件，同一爬取，64 倍的字节。

::: {.fragment .fade-up}
::: {.d2l-note}
**答案。** 按比例应为 $285 \times 64 = 18{,}240$。实测：9,731。
前 4 MiB 每兆字节 71 个响应，整个范围 38。前缀是记录的有效样本，不是有代表性的样本；整个文件 41,000 的数字是同类外推。
:::
:::
:::

::: {.slide title="按证据解码，而不是假设 UTF-8"}
[字符集]{.kicker}

| 证据链的一环 | 决定的 HTML 页面数 |
|---|---|
| `Content-Type` 头 | 8,606 |
| 前 4 KiB 中的 `<meta charset>` | 850 |
| 统计检测器（`charset_normalizer`） | 125 |
| 带替换的 UTF-8 | 10 |

- 声明的字符集只有在每 1,000 个字符最多 1 个 U+FFFD 的情况下才被采纳。
- UTF-8 按 Latin-1 读取：字母错误，但不报错。

::: {.d2l-note}
每个文档的日志记录了哪一环做出了决定。
:::
:::

::: {.slide title="每页四种文本：一个保留一切，三个猜测文章"}
[提取器]{.kicker}

| 来源 | 机制 | 速度 |
|---|---|---|
| WET | 所有可见文本，每块一行 | 预计算 |
| trafilatura | 给文档树打分；FineWeb 的提取器 | 1× |
| Resiliparse | C++，主体内容规则；DCLM 的提取器 | 超过 10× |
| naive，我们的 | 链接少的密集块 | 数倍 × |

朴素规则，$t$ 个字符、其中 $l$ 个在链接中的块：若 $t \ge 40$ 且 $l \le t/3$ 则保留；若 $t \ge 15$ 且 $l \le t/3$，则保留两个块以内的邻居。

*DCLM：两个库训练出的模型都比 WET 文本好。*
:::

::: {.slide title="用从 HTML 读出的字符串给提取器评分，而不是用另一个提取器"}
[度量]{.kicker}

| 度量 | 在输出中找到的份额 |
|---|---|
| 代码召回率 | 3 行以上 `<pre>`/`<code>` 块的行 |
| 表格召回率 | 3 到 200 个字符的单元格 |
| 数学召回率 | TeX 字符串 |
| 散文召回率 | `<p>` 文本（100+ 字符，菜单之外）的 5-gram |
| 精确率代理 | 输出中位于内容元素行上的字符 |

- 页面：按其 HTML 为英语，分数 $\ge 0.65$；没有提取器参与选择。
- 区间：对注册域名的自助法（一个站点只算一次）。

::: {.d2l-note .warn}
阈值是在查看这个样本时设定的：不是保留集。
:::
:::

::: {.slide title="提取器在表格上差异最大；在散文上两个库一致"}
[按页面类别的召回率]{.kicker}

| 类别（页面数） | WET | naive | trafilatura | Resiliparse |
|---|---|---|---|---|
| prose (1,434) | 0.99 | 0.96 | 0.87 | 0.86 |
| code (44) | 0.99 | 0.95 | 0.92 | 0.82 |
| table (391) | 1.00 | 0.24 | 0.61 | 0.73 |
| math (4) | 太少 | | | |
| 精确率代理 | **0.44** | 0.60 | 0.64 | 0.63 |

配对，trafilatura − Resiliparse：表格 −0.12 [−0.18, −0.06]；prose +0.01，区间包含 0；code 页面太少无法区分。

::: {.d2l-note}
WET 召回一切并保留菜单：超过一半的字符位于内容元素之外。
:::
:::

::: {.slide title="与 FineWeb 的一致是与其流水线的接近，不是准确率"}
[第二个视角]{.kicker}

该范围的 1,002 行 FineWeb 数据，按**记录 id** 连接，绝不按 URL。

| 提取器 | 对 FineWeb 的字符 5-gram F1 |
|---|---|
| WET | 0.63 |
| naive | 0.78 |
| trafilatura | **0.92** |
| Resiliparse | 0.76 |

- FineWeb 的文本是 trafilatura 的，带不同设置（精确率优先，无注释）且地址已替换：比较前先在两侧屏蔽地址。

::: {.d2l-note .warn}
Resiliparse 找到更多表格单元格却与 FineWeb 一致得更差：参考是 trafilatura。
:::
:::

::: {.slide title="fastText 的分数是 176 个标签中的偏好，不是 P(英语)"}
[语言识别]{.kicker}

单词与字符 n-gram → 嵌入（n-gram 哈希）→ 取平均 → 线性层 → 176 种语言上的 softmax。FineWeb 保留 `en` $\ge 0.65$。

| 文本 | 顶级标签 |
|---|---|
| 一个英语句子 | en 1.00 |
| 同一句子作为代码注释 | en 0.98 |
| 一半英语一半西班牙语 | es 0.90 |

与 Common Crawl 的 CLD2 标签对比：大多在对角线上；40 个页面日语 → 中文。
:::

::: {.slide title="检验：你的过滤器保留 en ≥ 0.65。一个 Python 文件会怎样？"}
[检验]{.kicker}

带英语注释的两行代码。

::: {.fragment .fade-up}
::: {.d2l-note}
**答案。** 它以 0.98 被保留为英语。识别器看到英语单词并忽略代码；分数说明它对顶级标签有多确定，而不是文本中有多少是那种语言。
:::
:::
:::

::: {.slide title="把阈值提高到 0.8 移除了 857 个文档，其中 FineWeb 保留了 14 个"}
[阈值]{.kicker}

| `en` 上的阈值 | 0.50 | 0.65 | 0.80 | 0.90 |
|---|---|---|---|---|
| 保留的英语文档 | 3,546 | 3,288 | 2,689 | 1,941 |
| 其中在 FineWeb 中 | 999 | 997 | 985 | 866 |

- 在 0.65：我们的英语文档有 30% 在 FineWeb 中；质量过滤和去重移除了其余的。
- 低分数往往标记那些后续过滤器无论如何都会丢弃的页面。
:::

::: {.slide title="NFC 不改变任何文档；NFKC 重写五分之一"}
[Unicode]{.kicker}

| 在 3,288 个英语文档上 | NFC | NFKC |
|---|---|---|
| 改变的文档数 | 0 | 619 (19%) |
| 重写的码点数 | 0 | 7,911 |

| NFKC 重写 | 变为 | 计数 |
|---|---|---|
| 不换行空格、省略号 | 空格、`...` | 6,245, 949 |
| ″（双撇号）、™ | ′′、`TM` | 200, 103 |
| ½、数学粗体 𝐚 | 1⁄2、`a` | 15, 11 |

::: {.d2l-note .warn}
x² → x2：NFKC 会改变公式和代码。
:::
:::

::: {.slide title="在任何分词器之前用 NFC 规范化一次；在它之后计数字节"}
[规则]{.kicker}

| é 写作 | 码点数 | UTF-8 字节 |
|---|---|---|
| U+00E9 | 1 | `C3 A9` |
| `e` + U+0301 | 2 | `65 CC 81` |

- 字节级分词器看到的是字节：两个看起来相同的文档给出不同的词元。
- 每字节比特数要除以字节计数，所以它必须基于规范化后的文本计数，对每个被比较的分词器都相同。
- 保留零宽连接符：在天城文中它选择半形式。
:::

::: {.slide title="两个正则表达式移除地址，也移除版本号"}
[个人数据]{.kicker}

| 模式，120 字符串 fixture | 精确率 | 误报 |
|---|---|---|
| email | 0.91 | `logo@2x.png`、`icon@3x.webp`、`git@github.com:…` |
| 公共 IP 地址 | 0.83 | `4.2.1.0`、内核构建 `5.15.0.91`、章节号 `3.4.1.2` |

- 召回率由构造保证为 1.0：fixture 是与规则一起编写的。
- 在 c0 上，未人工检查的规则匹配：173 个文档中有电子邮件，8 个有 IP。
- 没有规则能找到散文中的姓名、街道地址或诊断。
:::

::: {.slide title="Common Crawl 是存档，不是许可"}
[权利]{.kicker}

- 公开不等于许可：版权和站点条款仍然适用。
- *Consent in Crisis*（2024）：对 AI 爬虫的限制在一年内蔓延，大多在活跃维护的站点中。
- The Stack v2：每个文件一个许可，每次发布前移除退出仓库。
- 本书发布一个固定引用（URL、范围、每 16 MiB 的 SHA-256）、id、偏移量和哈希；文本从 Common Crawl 重建。

::: {.d2l-note}
有了每行中的字节偏移量，下架就是删除一行。
:::
:::

::: {.slide title="每个阶段收支平衡：9,731 个响应变成 3,288 个文档"}
[清单]{.kicker}

$$n_\textrm{in} = n_\textrm{out} + \sum_r \textrm{drops}_r \quad\text{(first rule that fires is charged)}$$

| 阶段 | 输入 | 输出 | 丢弃 |
|---|---|---|---|
| extract（trafilatura 2.1.0） | 9,731 | 9,286 | 非 HTML 140，空 305 |
| lang_id（`en` $\ge 0.65$） | 9,286 | 3,288 | 其他语言 5,448，低分数 550 |
| nfc | 3,288 | 3,288 | — |
| pii | 3,288 | 3,288 | — |

规范 JSON：键已排序，浮点数保留 4 位小数，无时间戳，无绝对路径。
:::

::: {.slide title="哈希命名语料库：相同决策，相同哈希，任何机器都一样"}
[往返]{.kicker}

`docs_hash`：对排序后的（id，文本的 SHA-256）对的 SHA-256。

| 测试 | 结果 |
|---|---|
| 清单保存并加载 | 哈希不变 |
| 文档排列 | `docs_hash` 不变 |
| 改变一个字符 | `docs_hash` 改变 |
| 无文本从行重建 3,288 个文档 | 0 个不匹配，同一个哈希 |

::: {.d2l-note}
清单生成的数据集卡说明来源、阶段和计数；它无法说明语料库为什么存在或其中是谁的写作。
:::
:::

::: {.slide title="检验：交换两个丢弃规则的顺序。会发生什么变化？"}
[检验]{.kicker}

一个过滤阶段先按 `too_short` 丢弃，再按 `low_quality`；有 100 个文档同时触发两条规则。交换顺序。

::: {.fragment .fade-up}
::: {.d2l-note}
**答案。** 保留的文档、$n_\textrm{out}$ 和 `out_hash` 保持不变；100 个丢弃从 `too_short` 移到 `low_quality`，清单的哈希改变。顺序是阶段参数的一部分。
:::
:::
:::

::: {.slide title="小结"}
[小结]{.kicker}

- 256 MiB：29,195 条记录，9,731 个响应；`iter_warc` 与 `warcio` 在 857 条中的 857 条上一致。
- 表格区分提取器（Resiliparse 0.73、trafilatura 0.61、naive 0.24）；散文不能；WET 的精确率代理 0.44。
- 与 FineWeb 的一致：trafilatura 0.92，其他 0.63 到 0.78，是与流水线的接近，不是准确率。
- 在 `en` $\ge 0.65$：3,288 个文档，其中 30% 在 FineWeb 中。
- NFC 不改变任何文档，NFKC 改变 19%；PII 规则也命中版本号。
- 清单使每个阶段收支平衡，并以 0 个不匹配重建 c0。

**下一步：** 这 3,288 个文档中哪些值得训练，谁来检查质量过滤器丢弃了什么。
:::
