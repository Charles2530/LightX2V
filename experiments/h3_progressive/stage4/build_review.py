"""Anonymous offline two-player GSB pages; identity keys stay outside review tree."""

import csv
import json
import secrets
import shutil
from pathlib import Path

WORK = Path(__file__).resolve().parents[1]
S = WORK / "stage4"
TEMPLATE = r"""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>视频盲评 __TITLE__</title>
<style>
:root{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;color:#172430;background:#f5f7fa}*{box-sizing:border-box}body{margin:0}main{max-width:1440px;margin:auto;padding:20px}header{display:flex;gap:16px;align-items:center;justify-content:space-between;flex-wrap:wrap}h1{font-size:23px;margin:0}p{line-height:1.6;margin:10px 0}button,input,textarea{font:inherit}button{padding:9px 14px;border:1px solid #bfcbd7;border-radius:7px;background:white;color:#172430;cursor:pointer}button:focus-visible,input:focus-visible,textarea:focus-visible{outline:3px solid #2d6bcb;outline-offset:3px}button.primary{background:#205b9d;color:white;border-color:#205b9d}button:disabled{opacity:.45;cursor:default}.toolbar{display:flex;gap:8px;align-items:center;flex-wrap:wrap}.status{font-size:14px;color:#526577}.notice{background:#eaf2fc;padding:12px;border-radius:7px}.players{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin:16px 0}.player{background:#fff;border:1px solid #d8e0e8;border-radius:8px;overflow:hidden}.label{padding:9px 12px;font-weight:650}video{width:100%;aspect-ratio:16/9;background:#080c12;display:block}.form{background:white;border:1px solid #d8e0e8;border-radius:8px;padding:16px}fieldset{border:0;border-bottom:1px solid #e2e8ed;margin:0;padding:12px 0;display:flex;gap:16px;flex-wrap:wrap}legend{font-weight:600;padding:0}label.choice{display:inline-flex;align-items:center;gap:7px;min-height:40px;cursor:pointer}textarea{width:100%;min-height:80px;padding:10px;border:1px solid #bfcbd7;border-radius:6px;resize:vertical}.nav{display:flex;gap:10px;align-items:center;justify-content:space-between;margin-top:14px}.small{font-size:13px;color:#526577}.jump{width:72px;padding:8px;border:1px solid #bfcbd7;border-radius:5px}a{color:#205b9d}@media(max-width:700px){main{padding:12px}.players{grid-template-columns:1fr}h1{font-size:20px}fieldset{gap:10px}button{min-height:42px}}
</style>
<main><header><h1>视频盲评 __TITLE__</h1><div class="toolbar"><button id="export" class="primary">导出 CSV</button><button id="restore">导入此前 CSV</button><input id="restoreFile" type="file" accept=".csv,text/csv" hidden></div></header>
<p class="notice">每项都评价 <b>B 相对 A</b>：G = B 更好，S = 接近，B = B 更差。画质、音频、同步分别判断；没有把握可以留空。播放一侧时另一侧自动暂停，避免音轨混在一起。</p>
<p class="small">48 对视频；同一冻结评测集 16 个输入 × 3 个随机种子，单卡 RTX 5090 生成，原请求前后边界资源检查通过。配置与方向匿名。自动指标和文件可播放均不代表质量通过。</p>
<div class="toolbar"><span id="position"></span><span id="completion" class="status" aria-live="polite"></span></div>
<div class="players"><section class="player"><div class="label">视频 A</div><video id="a" controls playsinline preload="metadata" aria-label="视频 A"></video></section><section class="player"><div class="label">视频 B</div><video id="b" controls playsinline preload="metadata" aria-label="视频 B"></video></section></div>
<form id="form" class="form"><fieldset><legend>画质</legend>__QUALITY__</fieldset><fieldset><legend>音频</legend>__AUDIO__</fieldset><fieldset><legend>音画同步</legend>__SYNC__</fieldset><p><label for="notes">备注</label></p><textarea id="notes" placeholder="可记录具体时间点和观察，不必猜测配置"></textarea></form>
<div class="nav"><button id="prev">上一对</button><div class="toolbar"><label for="jump">跳到</label><input id="jump" class="jump" type="number" min="1" max="48"><button id="go">前往</button></div><button id="next" class="primary">下一对</button></div>
<p id="saveStatus" class="status" aria-live="polite"></p><p class="small">建议分批审查，每次结束导出 CSV。浏览器可能清理本地保存；可导入此前导出的 CSV 恢复进度。离线打开无法播放时，在本目录启动 <code>python -m http.server 8765</code>，用浏览器访问本机端口。本页不会向外发送评分，也不包含配置密钥。</p></main>
<script>
'use strict';const DATA=__DATA__;const FIELDS=['quality','audio','sync'];const storageKey='gsb-'+DATA.review_id;let state={index:0,answers:{}};let localOK=true;
try{const stored=JSON.parse(localStorage.getItem(storageKey)||'null');if(stored&&stored.review_id===DATA.review_id)state=stored;}catch(e){localOK=false;}
const $=id=>document.getElementById(id);const a=$('a'),b=$('b');a.addEventListener('play',()=>b.pause());b.addEventListener('play',()=>a.pause());
function save(){state.review_id=DATA.review_id;try{localStorage.setItem(storageKey,JSON.stringify(state));localOK=true;}catch(e){localOK=false;}$('saveStatus').textContent=localOK?'已保存在此浏览器；请定期导出 CSV。':'本地自动保存不可用，请导出 CSV 保留评分。';updateCount();}
function current(){return DATA.pairs[state.index];}function updateCount(){let n=DATA.pairs.filter(p=>FIELDS.every(k=>(state.answers[p.pair_id]||{})[k])).length;$('completion').textContent='已完整填写 '+n+' / '+DATA.pairs.length+' 对';}
function render(){state.index=Math.max(0,Math.min(DATA.pairs.length-1,state.index));const p=current(),r=state.answers[p.pair_id]||{};a.pause();b.pause();a.src=p.a;b.src=p.b;$('position').textContent='第 '+(state.index+1)+' / '+DATA.pairs.length+' 对 · '+p.pair_id;$('jump').value=state.index+1;for(const k of FIELDS){document.querySelectorAll('input[name="'+k+'"]').forEach(x=>x.checked=x.value===r[k]);}$('notes').value=r.notes||'';$('prev').disabled=state.index===0;$('next').disabled=state.index===DATA.pairs.length-1;save();}
$('form').addEventListener('submit',e=>e.preventDefault());$('form').addEventListener('input',()=>{let r={notes:$('notes').value};for(const k of FIELDS){const x=document.querySelector('input[name="'+k+'"]:checked');r[k]=x?x.value:'';}state.answers[current().pair_id]=r;save();});
$('prev').onclick=()=>{state.index--;render();};$('next').onclick=()=>{state.index++;render();};$('go').onclick=()=>{const n=Number($('jump').value);if(Number.isInteger(n)&&n>=1&&n<=DATA.pairs.length){state.index=n-1;render();}};
function csvCell(x){x=String(x==null?'':x);if(/^[=+@\-]/.test(x))x="'"+x;return '"'+x.replace(/"/g,'""')+'"';}
function exportRows(){const rows=[['review_id','pair_id','quality_GSB','audio_GSB','sync_GSB','notes']];for(const p of DATA.pairs){const r=state.answers[p.pair_id]||{};rows.push([DATA.review_id,p.pair_id,r.quality||'',r.audio||'',r.sync||'',r.notes||'']);}return rows;}
$('export').onclick=()=>{const csv='\ufeff'+exportRows().map(r=>r.map(csvCell).join(',')).join('\r\n');const url=URL.createObjectURL(new Blob([csv],{type:'text/csv;charset=utf-8'}));const link=document.createElement('a');link.href=url;link.download='gsb_'+DATA.review_id+'.csv';link.click();setTimeout(()=>URL.revokeObjectURL(url),1000);};
function parseCSV(text){let rows=[],row=[],cell='',quoted=false;for(let i=0;i<text.length;i++){let c=text[i];if(c==='"'){if(quoted&&text[i+1]==='"'){cell+='"';i++;}else quoted=!quoted;}else if(c===','&&!quoted){row.push(cell);cell='';}else if((c==='\n'||c==='\r')&&!quoted){if(c==='\r'&&text[i+1]==='\n')i++;row.push(cell);if(row.some(Boolean))rows.push(row);row=[];cell='';}else cell+=c;}if(cell||row.length){row.push(cell);rows.push(row);}if(quoted)throw Error('CSV 引号未闭合');return rows;}
$('restore').onclick=()=>$('restoreFile').click();$('restoreFile').onchange=async e=>{try{const f=e.target.files[0];if(!f)return;let rows=parseCSV((await f.text()).replace(/^\ufeff/,''));const header=rows.shift();if(!header||header.join('|')!=='review_id|pair_id|quality_GSB|audio_GSB|sync_GSB|notes')throw Error('CSV 列名不匹配');const ids=new Set(DATA.pairs.map(p=>p.pair_id));let restored=0;for(const r of rows){if(r[0]!==DATA.review_id||!ids.has(r[1]))throw Error('CSV 不属于此审查包');for(const v of r.slice(2,5))if(!['','G','S','B'].includes(v))throw Error('评分只能是 G/S/B');}for(const r of rows){state.answers[r[1]]={quality:r[2]||'',audio:r[3]||'',sync:r[4]||'',notes:r[5]||''};restored++;}render();$('saveStatus').textContent='已恢复 '+restored+' 行；请继续评分。';}catch(error){$('saveStatus').textContent='导入失败：'+error.message;}finally{e.target.value='';}};
render();
</script></html>"""


def main():
    # Two requested priority sets, distinct from old six-set review material.
    for number, (candidate, reference) in enumerate([("HH", "HHHH"), ("LLHH050_BUMP010", "HH")], 1):
        folder = S / "review" / f"priority_{number:02d}"
        manifest = folder / "review_identity.json"
        if manifest.exists():
            print("Review exists; preserving randomized order", folder)
            continue
        folder.mkdir(parents=True, exist_ok=True)
        review_id = secrets.token_hex(8)
        pairs = []
        key = []
        base = WORK / "stage1/baseline" if reference == "HHHH" else WORK / "stage3/full" / reference
        for source in sorted(base.glob("*/seed_*/video.mp4")):
            relative = source.relative_to(base)
            other = WORK / "stage3/full" / candidate / relative
            if not other.exists():
                raise FileNotFoundError(other)
            pid = secrets.token_hex(6)
            pair = folder / "videos" / pid
            pair.mkdir(parents=True)
            order = [("reference", source), ("candidate", other)]
            secrets.SystemRandom().shuffle(order)
            for label, (role, path) in zip(["A", "B"], order):
                shutil.copyfile(path, pair / f"{label}.mp4")
                key.append(
                    {
                        "review_id": review_id,
                        "pair_id": pid,
                        "label": label,
                        "role": role,
                        "candidate": candidate,
                        "reference": reference,
                        "id": source.parents[1].name,
                        "seed": int(source.parent.name[5:]),
                        "source": str(path),
                    }
                )
            pairs.append({"pair_id": pid, "a": f"videos/{pid}/A.mp4", "b": f"videos/{pid}/B.mp4"})
        assert len(pairs) == 48
        markup = TEMPLATE.replace("__TITLE__", f"{number:02d}").replace("__DATA__", json.dumps({"review_id": review_id, "pairs": pairs}, ensure_ascii=False))
        for marker, name in [("__QUALITY__", "quality"), ("__AUDIO__", "audio"), ("__SYNC__", "sync")]:
            markup = markup.replace(
                marker, "".join(f'<label class="choice"><input type="radio" name="{name}" value="{v}">{v} · {label}</label>' for v, label in [("G", "B 更好"), ("S", "接近"), ("B", "B 更差")])
            )
        (folder / "index.html").write_text(markup)
        manifest.write_text(json.dumps({"review_id": review_id, "n_pairs": 48, "anonymous": True, "gsb_filled": False}, indent=2) + "\n")
        keys = S / "review_keys"
        keys.mkdir(exist_ok=True)
        with (keys / f"priority_{number:02d}_blind_key.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(key[0]))
            writer.writeheader()
            writer.writerows(key)
        print("HTML_REVIEW", folder, "pairs", len(pairs))
    (S / "review/README.md").write_text(
        "# 优先盲测\n\n先打开priority_01/index.html，每项填写B相对A的G/S/B。按顺序浏览，随时导出CSV；可导入同页导出的CSV恢复。priority_02是备用，等分离对照结论决定是否需要审查，不要求一次填完96对。密钥不在此目录。\n"
    )


if __name__ == "__main__":
    main()
